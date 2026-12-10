# VST3 ImGui/OpenGL editor + MinGW-w64 cross-compile — findings

Ground truth: `vst3/` = Steinberg VST3 SDK **3.8.1_build_84** (git 3cdf9ca5), `plugl/` = pugl (git a008cb5a), `imgui/` = Dear ImGui **1.93.2 WIP**.
Local toolchain verified present: `x86_64-w64-mingw32-g++` (GCC 16.2.1, Fedora MinGW), cmake 4.3.0, ninja, meson, `x11`, `opengl`.

## 0. TL;DR / recommendation

- Do **not** use pugl for the plugin editor. It *can* parent a child window into the host HWND (`puglSetParent`, `plugl/src/common.c:370`), but it is a self-contained window-owning runtime whose own WndProc/timers/focus management conflict with the VST3 host model, and it is built with meson only (`plugl/meson.build:197-276`), i.e. a second build system in a CMake project. pugl = standalone/test-host tool only.
- Do the classic, small thing: `IPlugView` → create **our own child HWND** under the host HWND with `CS_OWNDC`, `GetDC` → `ChoosePixelFormat`/`SetPixelFormat` (once!) → `wglCreateContext` → make current → ImGui (`imgui_impl_win32` + `imgui_impl_opengl3`) → render on `WM_PAINT` and on demand.
- Cross-compile: MinGW-w64, `-shared` MODULE, **static CRT+libstdc++** (`-static`), no GLAD (imgui's bundled `imgui_impl_opengl3_loader.h` is used automatically), bundle at `Foo.vst3/Contents/x86_64-win/Foo.vst3`.
- **Verified working** (see §7): full SDK module links with mingw and exports exactly `GetPluginFactory`, `InitDll`, `ExitDll`; imports only `KERNEL32, msvcrt, ole32, SHELL32, USER32`.

## 1. The exact `IPlugView` contract

Defined in `vst3/pluginterfaces/gui/iplugview.h` (vtable order matters, it is a COM-style binary interface).

| Method | Line | Contract (verbatim intent) |
|---|---|---|
| `isPlatformTypeSupported(FIDString type)` | :140 | Return `kResultTrue` only for types you handle. Windows: `kPlatformTypeHWND` (`"HWND"`, :62). Linux: `kPlatformTypeX11EmbedWindowID` (`"X11EmbedWindowID"`, :79) / `kPlatformTypeWaylandSurfaceID` (:86). Mac: `kPlatformTypeNSView` (:70). |
| `attached(void* parent, FIDString type)` | :149 | *"The parent window of the view has been created, the (platform) representation of the view should now be created as well. Note that the parent is owned by the caller and you are not allowed to alter it in any way other than adding your own views."* May call `IPlugFrame::resizeView()` from inside this call (:146). |
| `removed()` | :153 | *"The parent window of the view is about to be destroyed. You have to remove all your own views from the parent window or view."* Destroy child HWND + GL context here. |
| `getSize(ViewRect* size)` | :175 | *"Returns the size of the platform representation of the view."* Also used **before** `attached()` to size the host window. |
| `onSize(ViewRect* newSize)` | :179 | *"Resizes the platform representation of the view to the given rect."* Header warns (:123): **only resize the platform representation when `onSize()` is called.** |
| `canResize()` | :188 | *"Is view sizable by user."* Base `CPluginView` returns `kResultFalse` (`pluginview.h:76`). |
| `checkSizeConstraint(ViewRect* rect)` | :192 | Called during live resize; may *adjust* the rect to a valid size (aspect/snapping). Host then calls `onSize`. |
| `setFrame(IPlugFrame* frame)` | :185 | Host hands you the callback object used to request resizes. Base impl just stores it (`pluginview.h:70-74`). May be **nullptr** (host clears it on close; editorhost does this at `editorhost.cpp:327`). |
| `setContentScaleFactor(float)` | `iplugviewcontentscalesupport.h:68` | **Separate optional interface** (`IPlugViewContentScaleSupport`, IID 0x65ED9690…), queried via `queryInterface`, *not* part of `IPlugView`. Called *"directly before or after the plug-in view is attached and when the scale factor changes"* (:39-41). If you return `kResultTrue` you must scale your view size by the factor and `<->` `IPlugFrame::resizeView()` (:46-48). Header literally recommends implementing it on Windows (:54). |
| `onWheel/onKeyDown/onKeyUp/onFocus` | :156-182 | Keyboard is delivered by the **host**, not by a platform callback — do not rely on `WM_KEYDOWN` inside your child window (:126-130). Return `kResultTrue` **only** if actually handled, else you break host key handling (:162-164). |

### 1.1 What the parent pointer actually is
- Windows `attached()`: `parent` is the **host's `HWND`**, owned by the host. You must *not* call `SetPixelFormat` on it (it is single-shot per HWND and would poison the host's own GL usage), *not* subclass it permanently, and *not* destroy it. Create a `WS_CHILD` window with this HWND as parent.
- macOS `attached()`: `parent` is an `NSView*`; you add your own `NSOpenGLView`/`CAMetalLayer`-backed child view into it. (macOS path is out of scope for this milestone — TODO when we port.)
- Coordinates: comment at :96-100 — **logical units on macOS (NSView), physical pixels on Windows (HWND) and X11**.

### 1.2 Resizing negotiation (both directions) — :102-124

**Host-driven** (only if `canResize() == kResultTrue`): user drags → host calls `checkSizeConstraint(&rect)` repeatedly → host resizes its window → host calls `onSize(&rect)`.  
**Plugin-driven** (the exact call sequence is spelled out at :117-121):
```
plugin -> host : IPlugFrame::resizeView(view, newSize)
host -> plugin : (optional) getSize()  returns the *current* (old) size
host -> plugin : onSize(newSize)      if different
host -> plugin : (optional) getSize()  returns newSize
```
Gotcha (:115-116): if the host calls `getSize()` *before* `onSize()`, it gets the **old** size. So update your stored `rect` only inside `onSize()`. Reference host implementation guarding recursion: `vst3/public.sdk/samples/vst-hosting/editorhost/source/editorhost.cpp:395-420` (`resizeViewRecursionGard`).

Base class note: `CPluginView::getSize` returns the stored `rect` (`vst3/public.sdk/source/common/pluginview.cpp:69-77`), `CPluginView::attached` just stores `systemWindow` and calls `attachedToParent()` (:43-49) — **so if you only override `attachedToParent()` you get the parent in `systemWindow` but you never see `type`**; override `attached()` itself in our view.

## 2. Host-side reference flow (what a well-behaved host does)

`vst3/public.sdk/samples/vst-hosting/editorhost/source/editorhost.cpp`:
- `:206` `auto view = owned(controller->createView(ViewType::kEditor));` (name literal `"editor"`, `pluginterfaces/vst/ivsteditcontroller.h:111`).
- `:213` `view->getSize(&plugViewSize)` **before** attaching, to size the host window.
- `:223` `view->canResize() == kResultTrue` decides whether the host window is resizable.
- `:308` `isPlatformTypeSupported(platformWindow.type)` check → `:314` `view->setFrame(this)` → `:316` `view->attached(ptr, type)`.
- `:388` `U::cast<IPlugViewContentScaleSupport>(plugView)->setContentScaleFactor(f)` — the host does `queryInterface`, so returning `kResultTrue` from `queryExtension`-equivalent (our `queryInterface`) is required.
- Close path `:323-335`: `setFrame(nullptr)` → `removed()` → release.
- Win32 scale factor = `GetDpiForWindow(hwnd)/96` (`.../platform/win32/window.cpp:245-252`); DPI change handled via `WM_DPICHANGED`/`WM_GETDPISCALEDSIZE` (`:185-221`) → `controller->onContentScaleFactorChanged(...)` → `setContentScaleFactor`.

`createView` lifetime (explicit in the SDK): *"The life time of the editor view will never exceed the life time of this controller instance."* (`ivsteditcontroller.h:534-537`, `[UI-thread & Connected]`). So we can keep a raw back-pointer to the controller without owning it.

## 3. Recommended lifecycle (Windows)

```
createView("editor")            // new MyEditorView(controller) ; NO GL work yet  [UI thread]
setContentScaleFactor(s)        // optional, may arrive before or after attached()
getSize(&r)                     // return r = baseSize_px * scale
setFrame(frame)                 // store IPtr<IPlugFrame>
attached(hwndParent, "HWND")    // UI thread:
    CreateWindowExW(0, class, L"", WS_CHILD|WS_VISIBLE, 0,0,w,h, hwndParent, ...)
      -> register WNDCLASS with CS_OWNDC   (required for stable HDC with WGL)
    hdc  = GetDC(hwnd)
    SetPixelFormat(hdc, ChoosePixelFormat(hdc, &pfd))   // EXACTLY ONCE, ever
    hglrc = wglCreateContext(hdc); wglMakeCurrent(hdc, hglrc)
    ImGui::CreateContext(); io.IniFilename = nullptr   // no ini writes from a plugin
    ImGui_ImplWin32_InitForOpenGL(hwnd)                // (imgui_impl_win32.cpp:221-225)
    ImGui_ImplOpenGL3_Init(nullptr)                    // default "#version 130"
    ShowWindow(hwnd, SW_SHOW); paint()                 // first frame
render loop: see 3.1
removed():   ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplWin32_Shutdown();
             ImGui::DestroyContext(); wglMakeCurrent(0,0); wglDeleteContext(hglrc);
             ReleaseDC(hwnd,hdc); DestroyWindow(hwnd)
```

### 3.1 How the render loop is driven (there is no `onIdle` in VST3)
- **There is no idle callback in the plugin interface.** `grep Idle pluginterfaces/` returns nothing; the only `IPlugFrameIdle`/`idle` machinery is **(a)** commented out in the VSTGUI editor (`vst3/public.sdk/source/vst/vstguieditor.cpp:372-388`, `#if 0`) and **(b)** exists only for **Linux** as `Steinberg::Linux::ITimerHandler` / `IRunLoop` (`iplugview.h:250-290`) which the host registers for you (`registerTimer(handler, milliseconds)` → `handler->onTimer()`).
- **Windows/macOS: you own your `WndProc`.** Therefore drive rendering from window messages:
  - `WM_PAINT` → `BeginPaint`/`EndPaint` + render one frame (this is exactly what VSTGUI's `Win32OpenGLView` does: `vst3/vstgui4/vstgui/lib/platform/win32/win32openglview.cpp:87-98`),
  - `WM_ERASEBKGND` → `return 1` (avoid flicker; same file :83-86),
  - `WM_MOUSEMOVE/WM_LBUTTONDOWN/WM_LBUTTONUP/WM_MOUSEWHEEL/WM_CHAR/WM_KEYDOWN/WM_KEYUP` → `ImGui_ImplWin32_WndProcHandler(hwnd,msg,wParam,lParam)` first, then act only if it returns 0 (pattern in `imgui/examples/example_win32_opengl3/main.cpp:282-305`).
  - `WM_SIZE` → track client size; `glViewport(0,0,w,h)`; ImGui `io.DisplaySize = (w,h)`.
  - `wglMakeCurrent` + `SwapBuffers(hdc)` at the end of each frame (`imgui/examples/example_win32_opengl3/main.cpp:180`).
- **Request a redraw** by calling `InvalidateRect(myChildHwnd, nullptr, FALSE)` (+`UpdateWindow` if you need it synchronous) whenever UI is dirty — e.g. after `setParamNormalized` from the host, after a meter update, after a mouse event. Never spin a render thread.
- Redraw from the **audio thread** is forbidden: only post (e.g. `InterlockedExchange` on a dirty flag, or `PostMessage`) and let the UI thread do the `InvalidateRect`.
- Optional 30–60 Hz meter updates: a `SetTimer(hwnd, ID, 33, nullptr)` in the child window is acceptable and is what VSTGUI does via `CVSTGUITimer` (`vstguieditor.cpp:103-104, 176-177, 227-238`). Prefer `InvalidateRect` + timer only while a meter/oscilloscope is visible.

### 3.2 Thread model
- `IEditController::createView` and everything on `IPlugView` other than being called 'from the host' is `[UI-thread]`. `IPlugViewContentScaleSupport::setContentScaleFactor` is explicitly `[UI-thread]` (`iplugviewcontentscalesupport.h:67`).
- `setParamNormalized` / `getParamNormalized` are `[UI-thread & Connected]` (`ivsteditcontroller.h:519, 525`). Create/attached/removed are all UI thread.
- Audio thread = `IAudioProcessor::process`. It must **never** touch ImGui, GL, or the HWND. Communication pattern: audio thread writes atomics into a meter struct (e.g. `std::atomic<float> peak`), UI thread reads them when painting.
- `IComponentHandler::performEdit` **must** be called on the UI thread (it is the host's parameter-change entry). Do not call it from `process()`.

## 4. pugl: role assessment

Can pugl wrap a foreign window handle? **Yes, technically.**
- `puglSetParent(PuglView*, PuglNativeView)` — `plugl/include/pugl/pugl.h:1371-1377`, doc: *"Set the native view the view will be embedded in. This must be called before `puglRealize()`, reparenting isn't supported."*
- `plugl/src/common.c:369-374` is literally `view->parent = parent;`.
- Windows backend honours it: `WS_CHILD` style is added when `view->parent` is set (`plugl/src/win.c:165-167`), the HWND is created with the parent handle (`plugl/src/win.c:1786-1815`).
- pugl's GL backend creates its own WGL context incl. `wglChoosePixelFormatARB`/`wglCreateContextAttribsARB` (`plugl/src/win_gl.c:165-249`) and exposes `puglUpdate()` which the docs explicitly say plugins should call with **timeout 0** (`pugl.h:964-986`).

**Recommendation: do not use pugl in the plugin.**
Reasons:
1. It is a **window-management runtime** (world/view, its own WndProc, its own timers via `puglStartTimer`, its own focus/obscure model: `plugl/examples/pugl_embed_gl_demo.c:303-381`). That duplicates and can fight the host's window management and the VST3 `onFocus`/`onSize`/`setContentScaleFactor` contract (§1).
2. It is built with **meson** only (`plugl/meson.build`, windows branch `:197-276`), while the VST3 SDK and ggml are CMake. Adding meson+ninja to the plugin build for a 3-call window creation is disproportionate.
3. Its event loop model (`puglUpdate(world, 0)` from a host-driven idle) has no natural VST3 hook on Windows (§3.1) — we would be pumping events from inside `WM_PAINT`, which is fragile.
4. What we'd gain (cross-platform window + GL context creation) is ~120 lines of WGL code (`imgui/examples/example_win32_opengl3/main.cpp:196-272`).

Where pugl **is** useful for this project: a **standalone ImGui harness / UI preview app** (`tools/ui_preview`) that can render the exact same `renderUi()` function outside a DAW, with hot reload, on Linux and Windows. That keeps editor iteration fast without a host.

## 5. Cross-compile plan (Linux → Windows x86_64)

### 5.1 Toolchain file (`cmake/toolchains/mingw-w64.cmake`)
```cmake
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(TOOLCHAIN_PREFIX x86_64-w64-mingw32)
set(CMAKE_C_COMPILER   ${TOOLCHAIN_PREFIX}-gcc)
set(CMAKE_CXX_COMPILER ${TOOLCHAIN_PREFIX}-g++)
set(CMAKE_RC_COMPILER  ${TOOLCHAIN_PREFIX}-windres)   # needed for the .rc (version info/icon)
set(CMAKE_FIND_ROOT_PATH /usr/${TOOLCHAIN_PREFIX})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)   # run host tools (moduleinfotool etc.)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_CXX_STANDARD 17)
# static CRT: mingw links its own CRT/libgcc/libstdc++ statically with -static
set(CMAKE_EXE_LINKER_FLAGS_INIT    "-static")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-static")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-static")
```
Note the local Fedora mingw is a **sysroot** install: `x86_64-w64-mingw32-g++ -print-file-name=crt2.o` → `/usr/x86_64-w64-mingw32/sys-root/mingw/lib/crt2.o`, libs are `.../sys-root/mingw/lib/libopengl32.a`, headers `.../sys-root/mingw/include/GL/gl.h`. `CMAKE_FIND_ROOT_PATH` should be `/usr/x86_64-w64-mingw32/sys-root/mingw` if any `find_library` is used.

### 5.2 GL loader: use ImGui's built-in loader, **not GLAD**
- `imgui/backends/imgui_impl_opengl3.cpp:182-194`: when neither ES2/ES3 nor `IMGUI_IMPL_OPENGL_LOADER_CUSTOM` is defined, it `#define IMGL3W_IMPL` and includes `imgui_impl_opengl3_loader.h` — a stripped gl3w.
- That loader on Windows does `LoadLibraryA("opengl32.dll")` + `GetProcAddress(...,"wglGetProcAddress")` (`imgui_impl_opengl3_loader.h:644-670`) and lazy-inits via `ImGui_ImplOpenGL3_InitLoader()` (`imgui_impl_opengl3.cpp:317-331`). So: no GLAD/GLEW submodule, no extra configure step, and it coexists with a context created by raw WGL.
- We still link `-lopengl32` for `wgl*` / `SwapBuffers` / `glGetString`.
- GLSL version: pass `nullptr` → `"#version 130"` (`imgui_impl_opengl3.h:25-28`). On a legacy WGL context (see gotcha in §6.2) `glGetIntegerv(GL_MAJOR_VERSION)` may be 0 and ImGui falls back to `sscanf(GL_VERSION)` (`imgui_impl_opengl3.cpp:1073-1080`).
- **Do not** define `IMGUI_IMPL_OPENGL_ES*`.

### 5.3 SDL? No.
We are a child window inside the host; SDL would try to own the window/event loop. `imgui_impl_sdl3` is only relevant for the standalone preview app (where pugl also fits).

### 5.4 What the SDK's CMake does for us
`vst3/cmake/modules/SMTG_AddVST3Library.cmake` + `SMTG_AddSMTGLibrary.cmake` + `SMTG_VST3_SDK.cmake` + `SMTG_PlatformToolset.cmake`:
- `smtg_add_vst3plugin(<target> SOURCES_LIST ...)` → `add_library(${target} MODULE ...)` (`SMTG_AddVST3Library.cmake:170`), sets output dir `${CMAKE_BINARY_DIR}/VST3` (`SMTG_AddSMTGLibrary.cmake:278-288`).
- **MinGW is explicitly handled**: no `lib` prefix for MinGW (`SMTG_AddSMTGLibrary.cmake:363-368`); MinGW gets `-Wno-multichar` + `-Wl,--no-undefined` (`SMTG_PlatformToolset.cmake:70-74`).
- **`SMTG_USE_STATIC_CRT`** exists but is **MSVC-only** (`/MT`, `/MTd`) — `SMTG_PlatformToolset.cmake:3, 114-120`; the option is a no-op under MinGW, where `-static` (toolchain file) is the equivalent.
- Bundle layout on Windows requires `SMTG_CREATE_BUNDLE_FOR_WINDOWS=ON`; then the binary lands in `<target>.vst3/Contents/<arch>-win/<target>.vst3` (`SMTG_AddSMTGLibrary.cmake:385-405`) with arch name from `smtg_target_set_vst_win_architecture_name` (`:23-63`: falls back to `CMAKE_SIZEOF_VOID_P` → `x86_64` → `x86_64-win` when the generator has no platform — good for Ninja cross builds).
- `smtg_target_add_library_main` always adds `public.sdk/source/main/dllmain.cpp` on Windows (`SMTG_AddSMTGLibrary.cmake:195-199`); `moduleinit.cpp` (part of `sdk`) defines `InitModule`/`DeinitModule` — **do not define them yourself or you get duplicate symbols** (hit while verifying, see §7).
- Exports: `GetPluginFactory` via `BEGIN_FACTORY_DEF`/`END_FACTORY` (`public.sdk/source/main/pluginfactory_constexpr.h:176-198`) or `BEGIN_FACTORY` (`pluginfactory.h:143-170`); `InitDll`/`ExitDll` are `SMTG_EXPORT_SYMBOL` in `dllmain.cpp:48, 59` and `__declspec(dllexport)` on Windows (`fplatform.h:82`).
- `SMTG_RUN_VST_VALIDATOR` is ON by default (`SMTG_AddVST3Library.cmake:7-11`) and would run the **Windows** validator binary — for cross builds set `-DSMTG_RUN_VST_VALIDATOR=OFF` (it can't run on Linux). `SMTG_CREATE_MODULE_INFO` runs `moduleinfotool` → also a Windows binary; set OFF for cross builds (or run under wine).
- `SMTG_CREATE_PLUGIN_LINK` creates a symlink into the *build host's* `~/.vst3` — OFF for cross builds (`SMTG_AddVST3Library.cmake:202-205`).

### 5.5 VST3 Windows bundle layout (what the host actually loads)
`vst3/public.sdk/source/vst/hosting/module_win32.cpp:153-175` (`loadAsPackage`): given `<Foo>.vst3`, it loads `<Foo>.vst3/Contents/x86_64-win/<Foo>.vst3` via `LoadLibraryW`. Arch strings: `x86_64-win` (:99), `x86-win` (:107), `arm64-win` (:93), `arm64ec-win`/`x86_64-win` fallback (:89-91).
```
MyPlugin.vst3/
  Contents/x86_64-win/MyPlugin.vst3     <- PE DLL (this is the only binary needed)
  Contents/Resources/                   <- optional (Presets/, moduleinfo.json, png snapshots)
```
A **flat** `MyPlugin.vst3` DLL also works (host `loadAsDll`, :178-193) but is not standard; ship the bundle.
Also accepted: plugin installed to `%LOCALAPPDATA%\Programs\Common\VST3` (SDK default, `SMTG_SetupVST3LibraryDefaultPath.cmake`, `SMTG_PLUGIN_TARGET_USER_PROGRAM_FILES_COMMON=ON`) or `C:\Program Files\Common Files\VST3`.

## 6. Gotchas (all verified against source/compiler)

1. **`COMMON_COMPATIBLE` / COM ABI**: `fplatform.h:78` `COM_COMPATIBLE 1`, `:79 PLUGIN_API __stdcall` when `_WIN32`. MinGW's `_WIN32` is defined by the cross compiler, so the ABI is correct — verified with `static_assert(COM_COMPATIBLE==1)`. **There is no COM registration**: the plugin just exports `GetPluginFactory`; `CoCreateGuid` from `ole32` is used only by `FUID::generate()` (`pluginterfaces/base/funknown.cpp:150-161`) → **must link `-lole32`**.
2. **SetPixelFormat is one-shot per HWND.** Never call it on the host's HWND. (VSTGUI creates its own child window for exactly this reason: `win32openglview.cpp:150-174`.) Use a `CS_OWNDC` window class; ImGui's `ImGui_ImplWin32_InitForOpenGL` exists precisely because 'OpenGL needs CS_OWNDC' (`imgui_impl_win32.cpp:221-225`).
3. **Original OpenGL 1.1 context trap**: `wglCreateContext` may return a legacy 1.1 context. The official example checks `GL_MAJOR_VERSION` and upgrades via `wglCreateContextAttribsARB` to a 3.0 core context (`imgui/examples/example_win32_opengl3/main.cpp:217-263`). Do the same or accept `#version 130` = `ImGui_ImplOpenGL3_Init(nullptr)`.
4. **`-static` (MinGW) ≈ `/MT` (MSVC)**: without it you get a dependency on `libstdc++-6.dll`/`libwinpthread-1.dll` that most DAWs won't find. `-static` gives us exactly `KERNEL32.dll, msvcrt.dll` (+ what we use), verified in §7. SDK's `SMTG_USE_STATIC_CRT` does nothing for MinGW (§5.4).
5. **No MSVC `#pragma comment(lib,...)`** under MinGW — link explicitly: `opengl32 gdi32 user32 ole32 shell32`. (pugl's own windows deps for reference: `dwmapi gdi32 shell32 shlwapi user32`, `plugl/meson.build:265-274`.)
6. **wchar/UNICODE**: SDK `dllmain.cpp` uses `GetModuleFileName(ghInst, wscast(gPath), ...)` and `wcsrchr` (`dllmain.cpp:87-91`), i.e. it assumes `UNICODE`. Build with `-DUNICODE -D_UNICODE` and use `CreateWindowExW`/`LoadLibraryW`-style APIs consistently. (`pugl` makes the same choice optional via `-DUNICODE -D_UNICODE`, `plugl/meson.build:261-263`.) Do **not** pass `-municode`: it changes the entry point to `wmain` which a DLL does not have (`-shared` + `-municode` is meaningless at best).
7. **`DllMain` conflicts**: `dllmain.cpp` defines `DllMain`; If you link a static lib also defining it (or use a CRT variant that disagrees), link fails. Also `moduleinit.cpp` supplies `InitModule`/`DeinitModule` — do not redefine (duplicate-symbol error observed and fixed in §7).
8. **`DEVELOPMENT`/`RELEASE`/`NDEBUG` must be defined** — `base/source/fdebug.h:52` is `#error` otherwise. The SDK's `base` target propagates `-DRELEASE=1` PUBLIC for Release (`SMTG_VST3_SDK.cmake:55-60`); a hand-rolled build (ours) must add `-DRELEASE=1 -DNDEBUG` or `-DDEVELOPMENT=1`.
9. **Folder `vst3/` vs redeclaring `vstsdk_VERSION`**: `smtg_add_vst3plugin` requires `PROJECT_VERSION` set (`SMTG_AddSMTGLibrary.cmake:240-249`).
10. **DPI**: the host gives us `setContentScaleFactor` (§1). Do not call `SetProcessDpiAwareness` from inside a plugin — the *host* owns the process DPI awareness (`imgui_impl_win32.cpp` only exposes `ImGui_ImplWin32_EnableDpiAwareness()` as a helper for apps, :845).
11. **Keyboard**: host sends `onKeyDown/onKeyUp` (VK codes + modifiers, `pluginterfaces/base/keycodes.h`). ImGui's Win32 backend expects `WM_KEYDOWN`. Since our child window *does* receive raw input when focused, we handle both, but must return `kResultTrue` from `onKeyDown` only when ImGui consumed the key (header warning, `iplugview.h:162-164`). Mapping in VSTGUI: `vstguieditor.cpp:242-294`.
12. **`io.IniFilename`**: set to `nullptr` — a plugin must not write `imgui.ini` into the host's cwd.
13. **Font atlas**: default ProggyClean at 13px will look blurry at 150% DPI. TODO: load a real font (`AddFontFromFileTTF` from `Contents/Resources/`, or embed) and `io.FontGlobalScale = scale` / rebuild atlas on scale change.
14. **`GetPluginFactory` must be `extern "C"`/`__declspec(dllexport)` with C++ name unmangled** — handled by the macros; verified export names in §7.
15. **Callback from host before `attached()`**: `setContentScaleFactor` may arrive before `setFrame` (`iplugviewcontentscalesupport.h:50-52`). Store the value; do not touch GL/GL objects until `attached()`.

## 7. Build verification actually performed

Cross-compiled with `x86_64-w64-mingw32-g++` (GCC 16.2.1), `-std=c++17 -O2 -DRELEASE=1 -DNDEBUG -I vst3`, `-shared ... -o Plug.vst3 -static -lole32 -luuid`:
- Sources: `s.cpp` (a factory + `CPluginView` subclass + `EditControllerEx1` + `createView`), plus `base/source/{baseiids,fbuffer,fdebug,fdynlib,fobject,fstreamer,fstring,timer,updatehandler}.cpp`, `base/thread/source/{fcondition,flock}.cpp`, `pluginterfaces/base/{conststringtable,coreiids,funknown,ustring}.cpp`, `public.sdk/source/common/{commoniids,commonstringconvert,openurl,pluginview}.cpp`, `public.sdk/source/main/{dllmain,moduleinit,pluginfactory}.cpp`, `public.sdk/source/vst/{vstaudioeffect,vstbus,vstcomponent,vstcomponentbase,vsteditcontroller,vstinitiids,vstparameters,vstrepresentation}.cpp`, `public.sdk/source/vst/utility/{stringconvert,systemtime,testing}.cpp`.
- Result: **links clean** (after fixing two probe-only mistakes: `EditControllerEx1` needs `<public.sdk/source/vst/vsteditcontroller.h>` + `vsteventshelper.h`, and `InitModule/DeinitModule` must not be user-defined).
- PE imports: `KERNEL32.dll, msvcrt.dll, ole32.dll, SHELL32.dll, USER32.dll` — i.e. `-static` worked (no `libstdc++-6.dll`, no `libgcc_s_seh-1.dll`, no `libwinpthread-1.dll`).
- PE exports: exactly `ExitDll`, `GetPluginFactory`, `InitDll`.
- `imgui_impl_opengl3.cpp`, `imgui_impl_win32.cpp`, `imgui.cpp` all cross-compile clean with mingw (`-Iimgui -Iimgui/backends`).
- `static_assert(sizeof(Steinberg::ViewRect)==16)` and `SMTG_PLATFORM_64==1`, `COM_COMPATIBLE==1` pass under mingw → ABI matches MSVC 64-bit.
- Bundle path `PKG/Contents/x86_64-win/Plug.vst3` created and matches `module_win32.cpp:161-163` lookup.

## 8. Minimal file/class skeleton for our plugin

Proposal (names chosen to match the future DFN engine):

```
src/plugin/
  entry.cpp              // BEGIN_FACTORY_DEF ...; DEF_CLASS2 x2 (processor, controller); cids.h
  cids.h                 // DECLARE_UID(AudioFilterProcessorUID), DECLARE_UID(AudioFilterControllerUID)
  paramids.h             // enum class AFParamId : Vst::ParamID { kAttenLimDb=100, kDenoiseDb=101, kBypass=102, ... }
  processor.h/.cpp       // class AudioFilterProcessor : Vst::AudioEffect   (public.sdk/source/vst/vstaudioeffect.h)
  controller.h/.cpp      // class AudioFilterController : Vst::EditControllerEx1  -> createView()
  editor_view.h/.cpp     // class AudioFilterEditorView : Steinberg::CPluginView, public IPlugViewContentScaleSupport
  ui_overlay.h/.cpp      // class EditorOverlay  (ImGui-only, no GL): void draw(AudioFilterController&, EditorState&)
  gl_win32.h/.cpp        // class Win32GlSurface  (child HWND + WGL; isolate all <windows.h>)
  imgui_host.h/.cpp      // class ImGuiHost     (ImGui context + backends lifecycle, frame())

src/engine/              // host-agnostic DSP (no VST3, no Win32)
  engine.h/.cpp          // class AudioFilterEngine { prepare(sr,block); process(span in, span out); }
  engine_state.h         // std::atomic<float> denoise, atten; class MeterState { std::atomic<float> in/outPeak; }
```

Key classes:
- `AudioFilterProcessor : Vst::AudioEffect` — `process()` calls `AudioFilterEngine`; publishes meters into `MeterState` (atomics). Owns no UI.
- `AudioFilterController : Vst::EditControllerEx1` — `initialize()` adds `RangeParameter`s; `createView(const char* name)`: `if (strcmp(name, Vst::ViewType::kEditor)==0) return new AudioFilterEditorView(*this);` pattern from `vst3/public.sdk/samples/vst/again/source/againcontroller.cpp:201-211`; `setParamNormalized()` override → notify view (`InvalidateRect`) so host automation repaints the UI.
- `AudioFilterEditorView : Steinberg::CPluginView, Steinberg::IPlugViewContentScaleSupport` — overrides `isPlatformTypeSupported` (HWND true; X11/NSView false for now), `attached`, `removed`, `getSize`, `onSize`, `canResize` (start with `kResultFalse`; fixed 800x520), `onWheel/onKeyDown/onKeyUp` → ImGui IO, `queryExtension`-less but `DEFINE_INTERFACES`-with `IPlugViewContentScaleSupport` via `FObject`'s `queryInterface`.
- `EditorOverlay::draw(...)` — pure ImGui; the same function used by the standalone preview app (`tools/ui_preview`) so we never need a DAW to iterate.

## 9. Open TODOs / gaps

- [ ] macOS (`NSView`) and Linux (`X11EmbedWindowID`) view implementations — out of scope here; Linux needs `Steinberg::Linux::IRunLoop` for timers (`iplugview.h:278-290`) instead of `SetTimer`.
- [ ] Whether to declare `IPlugViewContentScaleSupport` immediately or after DPI testing in a real host (Reaper/Studio One/Cubase).
- [ ] `canResize() == kResultTrue` requires ImGui layout to adapt; start resizable=false, add later.
- [ ] Verify the actual GL version a legacy WGL context gives under Wine/real Windows for the `#version 130` default (not testable on Linux here).
- [ ] `moduleinfo.json` generation needs `moduleinfotool` under wine for cross builds (or generate with a scripted JSON) — not attempted.
- [ ] VST3 validator cannot run under Linux (Windows binary) — CI needs wine or a Windows runner.
- [ ] VSTGUI cross-comparison: the vendored VSTGUI 4 win32 backend has both Direct2D and OpenGL views (`vst3/vstgui4/vstgui/lib/platform/win32/win32openglview.cpp`, `win32directcomposition.cpp`); no need for us, but its `Win32OpenGLView` is the best in-tree reference for the child-window + WGL pattern.

