#pragma once

#include <atomic>

#include "public.sdk/source/common/pluginview.h"

namespace Steinberg {
namespace Vst {

// Values the editor displays; the processor writes them from the audio thread.
struct MeterSource {
    std::atomic<float> lsnr_db{-15.0f};
    std::atomic<float> mask_mean{0.0f};
    std::atomic<float> attenuation_db{0.0f};
    std::atomic<int> latency{0};
    std::atomic<bool> active{false};
    char model_name[64] = "DeepFilterNet";
};

// ImGui/OpenGL editor view. On Linux the plug-in creates its own X11 child window
// inside the host provided one and renders there; other platforms report no support
// yet (the DSP-only plug-in still validates).
class DfnView : public CPluginView {
public:
    explicit DfnView(MeterSource* meters);
    ~DfnView() override;

    tresult PLUGIN_API isPlatformTypeSupported(FIDString type) SMTG_OVERRIDE;
    tresult PLUGIN_API attached(void* parent, FIDString type) SMTG_OVERRIDE;
    tresult PLUGIN_API removed() SMTG_OVERRIDE;
    tresult PLUGIN_API getSize(ViewRect* size) SMTG_OVERRIDE;
    tresult PLUGIN_API onSize(ViewRect* newSize) SMTG_OVERRIDE;
    tresult PLUGIN_API canResize() SMTG_OVERRIDE { return kResultTrue; }

private:
    void start();
    void stop();

    MeterSource* meters_ = nullptr;
    void* window_ = nullptr;
};

} // namespace Vst
} // namespace Steinberg