#pragma once

#include <memory>
#include <string>
#include <vector>

#include "public.sdk/source/vst/vstsinglecomponenteffect.h"

#include "dfn_view.h"

namespace dfn {
class Model;
class StreamingEngine;
} // namespace dfn

namespace Steinberg {
namespace Vst {

// DeepFilterNet as a combined processor/controller (no editor in M5).
class DfnEffect : public SingleComponentEffect {
public:
    DfnEffect();
    ~DfnEffect() override;

    static FUnknown* createInstance(void*) { return (IAudioProcessor*)new DfnEffect(); }
    static const FUID cid;

    tresult PLUGIN_API initialize(FUnknown* context) SMTG_OVERRIDE;
    tresult PLUGIN_API terminate() SMTG_OVERRIDE;
    tresult PLUGIN_API setActive(TBool state) SMTG_OVERRIDE;
    tresult PLUGIN_API setupProcessing(ProcessSetup& setup) SMTG_OVERRIDE;
    tresult PLUGIN_API process(ProcessData& data) SMTG_OVERRIDE;
    tresult PLUGIN_API canProcessSampleSize(int32 symbolicSampleSize) SMTG_OVERRIDE;
    uint32 PLUGIN_API getLatencySamples() SMTG_OVERRIDE { return (uint32) latency_; }
    IPlugView* PLUGIN_API createView(FIDString name) SMTG_OVERRIDE;
    tresult PLUGIN_API setBusArrangements(SpeakerArrangement* inputs, int32 numIns,
                                         SpeakerArrangement* outputs, int32 numOuts) SMTG_OVERRIDE;

private:
    void reset_pipeline();
    void ensure_model();
    void build_engine();
    static void trace(const std::string& msg);
    void push_out(const float* hop);

    MeterSource meters_;
    std::unique_ptr<dfn::Model> model_;
    bool model_attempted_ = false;
    std::unique_ptr<dfn::StreamingEngine> engine_;
    double sample_rate_ = 0.0;

    int hop_ = 480;
    std::vector<float> in_buf_;
    int in_fill_ = 0;
    std::vector<float> hop_in_;
    std::vector<float> hop_out_;
    std::vector<float> out_ring_;
    int out_head_ = 0;
    int out_count_ = 0;
    int out_pos_ = 0;
    int latency_ = 0;
};

} // namespace Vst
} // namespace Steinberg