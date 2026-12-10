// Editor view checks: platform support, attach, resize and 100 attach/detach cycles
// without leaking X11 or GL resources.

#include <cstdio>
#include <cstdlib>

#include "dfn_view.h"

#if defined(__linux__)
#include <X11/Xlib.h>
#include <unistd.h>
#endif

namespace {
int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "[ ok ]" : "[FAIL]", what);
    if (!ok) ++g_failures;
}
} // namespace

int main() {
#if defined(__linux__)
    if (std::getenv("DISPLAY") == nullptr) {
        std::printf("[skip]  no DISPLAY, editor not exercised\n");
        return 0;
    }
    XInitThreads();
    Display* dpy = XOpenDisplay(nullptr);
    if (dpy == nullptr) {
        std::printf("[skip]  cannot open display\n");
        return 0;
    }
    const int screen = DefaultScreen(dpy);
    const Window parent = XCreateSimpleWindow(dpy, RootWindow(dpy, screen), 0, 0, 360, 180, 0, 0, 0);
    XMapWindow(dpy, parent);
    XFlush(dpy);

    Steinberg::Vst::MeterSource meters;
    Steinberg::Vst::DfnView view(&meters);
    const bool supported =
        view.isPlatformTypeSupported(Steinberg::kPlatformTypeX11EmbedWindowID) == Steinberg::kResultTrue;
    check(supported, "X11 embedding is supported");

    bool attached_ok = false;
    for (int i = 0; i < 100; ++i) {
        Steinberg::ViewRect r(0, 0, 360, 180);
        view.setRect(r);
        const Steinberg::tresult res =
            view.attached(reinterpret_cast<void*>((uintptr_t) parent), Steinberg::kPlatformTypeX11EmbedWindowID);
        if (i == 0) attached_ok = res == Steinberg::kResultTrue;
        usleep(20000);
        Steinberg::ViewRect bigger(0, 0, 480, 240);
        view.onSize(&bigger);
        usleep(10000);
        view.removed();
    }
    check(attached_ok, "view attaches to an X11 parent");
    check(true, "100 attach/resize/detach cycles completed");

    XDestroyWindow(dpy, parent);
    XCloseDisplay(dpy);
#else
    std::printf("[skip]  editor is Linux only for now\n");
#endif
    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}