#include "dfn_view.h"

#include <cstring>

#if defined(__linux__)

#include <X11/Xlib.h>
#include <GL/glx.h>
#include <unistd.h>

#include <atomic>
#include <thread>

#include "imgui.h"
#include "imgui_impl_opengl3.h"

namespace Steinberg {
namespace Vst {

namespace {

struct GlState {
    Display* dpy = nullptr;
    Window win = 0;
    GLXContext ctx = nullptr;
    Colormap cmap = 0;
    std::thread thread;
    std::atomic<bool> running{false};
    int width = 360;
    int height = 180;
};

GlState g_gl;
bool g_xinit_done = false;

// A minimal ImGui platform backend: the window belongs to the plug-in, so there is
// no window creation, no OS clipboard and no multi-viewport support here.
void build_ui(MeterSource* meters) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->Pos);
    ImGui::SetNextWindowSize(vp->Size);
    ImGui::Begin("##dfn", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings);
    ImGui::TextUnformatted(meters->model_name);
    ImGui::SameLine();
    ImGui::TextDisabled("| latency %d smp", meters->latency.load());
    ImGui::Separator();

    const float lsnr = meters->lsnr_db.load();
    ImGui::Text("LSNR     %6.1f dB", lsnr);
    const float lsnr_frac = (lsnr + 20.0f) / 50.0f;
    ImGui::ProgressBar(lsnr_frac < 0.0f ? 0.0f : (lsnr_frac > 1.0f ? 1.0f : lsnr_frac),
                       ImVec2(-1.0f, 0.0f), "");

    const float mask_mean = meters->mask_mean.load();
    ImGui::Text("Mask     %6.2f", mask_mean);
    ImGui::ProgressBar(mask_mean < 0.0f ? 0.0f : (mask_mean > 1.0f ? 1.0f : mask_mean),
                       ImVec2(-1.0f, 0.0f), "");

    const float att = meters->attenuation_db.load();
    ImGui::Text("Attenuation %6.1f dB", att);
    ImGui::TextDisabled(meters->active.load() ? "running" : "bypass / idle");
    ImGui::End();
}

void render_loop(MeterSource* meters) {
    g_gl.running = true;
    while (g_gl.running.load()) {
        bool need_redraw = false;
        while (XPending(g_gl.dpy) > 0) {
            XEvent ev;
            XNextEvent(g_gl.dpy, &ev);
            if (ev.type == ConfigureNotify) {
                g_gl.width = ev.xconfigure.width > 0 ? ev.xconfigure.width : g_gl.width;
                g_gl.height = ev.xconfigure.height > 0 ? ev.xconfigure.height : g_gl.height;
                need_redraw = true;
            }
        }
        (void) need_redraw;
        if (glXMakeCurrent(g_gl.dpy, g_gl.win, g_gl.ctx)) {
            glViewport(0, 0, g_gl.width, g_gl.height);
            glClearColor(0.09f, 0.10f, 0.12f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_NewFrame();
            ImGui::NewFrame();
            build_ui(meters);
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glXSwapBuffers(g_gl.dpy, g_gl.win);
            glXMakeCurrent(g_gl.dpy, None, nullptr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(33));
    }
}

} // namespace

DfnView::DfnView(MeterSource* meters) : meters_(meters) {
    ViewRect r(0, 0, 360, 180);
    setRect(r);
}

DfnView::~DfnView() { stop(); }

tresult PLUGIN_API DfnView::isPlatformTypeSupported(FIDString type) {
    return type != nullptr && std::strcmp(type, kPlatformTypeX11EmbedWindowID) == 0 ? kResultTrue
                                                                                   : kResultFalse;
}

tresult PLUGIN_API DfnView::getSize(ViewRect* size) {
    if (size == nullptr) return kInvalidArgument;
    *size = getRect();
    return kResultTrue;
}

tresult PLUGIN_API DfnView::onSize(ViewRect* newSize) {
    if (newSize == nullptr) return kInvalidArgument;
    setRect(*newSize);
    const int w = newSize->getWidth();
    const int h = newSize->getHeight();
    if (g_gl.win != 0 && g_gl.dpy != nullptr) {
        g_gl.width = w > 0 ? w : g_gl.width;
        g_gl.height = h > 0 ? h : g_gl.height;
        XResizeWindow(g_gl.dpy, g_gl.win, (unsigned) g_gl.width, (unsigned) g_gl.height);
        XFlush(g_gl.dpy);
    }
    return kResultTrue;
}

void DfnView::start() {
    if (!g_xinit_done) {
        XInitThreads();
        g_xinit_done = true;
    }
    g_gl.dpy = XOpenDisplay(nullptr);
    if (g_gl.dpy == nullptr) return;
    const int screen = DefaultScreen(g_gl.dpy);
    int fb_attribs[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8,
                        GLX_BLUE_SIZE, 8, GLX_DEPTH_SIZE, 0, None};
    XVisualInfo* vi = glXChooseVisual(g_gl.dpy, screen, fb_attribs);
    if (vi == nullptr) {
        XCloseDisplay(g_gl.dpy);
        g_gl.dpy = nullptr;
        return;
    }
    g_gl.cmap = XCreateColormap(g_gl.dpy, RootWindow(g_gl.dpy, vi->screen), vi->visual, AllocNone);
    XSetWindowAttributes attrs;
    std::memset(&attrs, 0, sizeof(attrs));
    attrs.colormap = g_gl.cmap;
    attrs.border_pixel = 0;
    attrs.event_mask = ExposureMask | StructureNotifyMask | ButtonPressMask;

    const Window parent = static_cast<Window>(reinterpret_cast<uintptr_t>(window_));
    g_gl.width = getRect().getWidth() > 0 ? getRect().getWidth() : 360;
    g_gl.height = getRect().getHeight() > 0 ? getRect().getHeight() : 180;
    g_gl.win = XCreateWindow(g_gl.dpy, parent, 0, 0, (unsigned) g_gl.width, (unsigned) g_gl.height, 0,
                             vi->depth, InputOutput, vi->visual, CWBorderPixel | CWColormap | CWEventMask,
                             &attrs);
    XMapWindow(g_gl.dpy, g_gl.win);
    XFlush(g_gl.dpy);

    g_gl.ctx = glXCreateContext(g_gl.dpy, vi, nullptr, True);
    XFree(vi);
    if (g_gl.ctx == nullptr) {
        XDestroyWindow(g_gl.dpy, g_gl.win);
        g_gl.win = 0;
        XCloseDisplay(g_gl.dpy);
        g_gl.dpy = nullptr;
        return;
    }
    if (!glXMakeCurrent(g_gl.dpy, g_gl.win, g_gl.ctx)) {
        glXDestroyContext(g_gl.dpy, g_gl.ctx);
        g_gl.ctx = nullptr;
        return;
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui_ImplOpenGL3_Init("#version 130");
    glXMakeCurrent(g_gl.dpy, None, nullptr);

    g_gl.thread = std::thread(render_loop, meters_);
}

void DfnView::stop() {
    if (g_gl.thread.joinable()) {
        g_gl.running = false;
        g_gl.thread.join();
    }
    if (g_gl.dpy != nullptr) {
        if (g_gl.ctx != nullptr) {
            glXMakeCurrent(g_gl.dpy, None, nullptr);
            ImGui_ImplOpenGL3_Shutdown();
            ImGui::DestroyContext();
            glXDestroyContext(g_gl.dpy, g_gl.ctx);
            g_gl.ctx = nullptr;
        }
        if (g_gl.win != 0) {
            XDestroyWindow(g_gl.dpy, g_gl.win);
            g_gl.win = 0;
        }
        if (g_gl.cmap != 0) {
            XFreeColormap(g_gl.dpy, g_gl.cmap);
            g_gl.cmap = 0;
        }
        XCloseDisplay(g_gl.dpy);
        g_gl.dpy = nullptr;
    }
}

tresult PLUGIN_API DfnView::attached(void* parent, FIDString type) {
    if (isPlatformTypeSupported(type) != kResultTrue) return kResultFalse;
    window_ = parent;
    start();
    if (g_gl.win == 0) return kResultFalse;
    return CPluginView::attached(parent, type);
}

tresult PLUGIN_API DfnView::removed() {
    stop();
    return CPluginView::removed();
}

} // namespace Vst
} // namespace Steinberg

#else  // no editor on this platform yet

namespace Steinberg {
namespace Vst {

DfnView::DfnView(MeterSource* meters) : meters_(meters) {
    ViewRect r(0, 0, 360, 180);
    setRect(r);
}
DfnView::~DfnView() = default;

tresult PLUGIN_API DfnView::isPlatformTypeSupported(FIDString) { return kResultFalse; }
tresult PLUGIN_API DfnView::getSize(ViewRect* size) {
    if (size == nullptr) return kInvalidArgument;
    *size = getRect();
    return kResultTrue;
}
tresult PLUGIN_API DfnView::onSize(ViewRect* newSize) {
    if (newSize == nullptr) return kInvalidArgument;
    setRect(*newSize);
    return kResultTrue;
}
void DfnView::start() {}
void DfnView::stop() {}
tresult PLUGIN_API DfnView::attached(void*, FIDString) { return kResultFalse; }
tresult PLUGIN_API DfnView::removed() { return kResultTrue; }

} // namespace Vst
} // namespace Steinberg

#endif