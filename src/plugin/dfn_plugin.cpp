#include "dfn_plugin.h"

#include <cstring>
#include <string>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "public.sdk/source/main/pluginfactory.h"
#include "pluginterfaces/vst/vstspeaker.h"

#include "dfn/model.h"
#include "dfn/streaming.h"

extern "C" {
extern const unsigned char dfn_model_blob[];
extern const unsigned long dfn_model_blob_size;
}

namespace Steinberg {
namespace Vst {

// Process and controller share one class (single-component effect).
const FUID DfnEffect::cid(0x4E6F6974, 0x63754664, 0x66000000, 0x00000001);

namespace {
constexpr int kRingCapacityHops = 8;
}

DfnEffect::DfnEffect() {
    // Mono in, mono out.
    addAudioInput(STR16("Input"), SpeakerArr::kMono);
    addAudioOutput(STR16("Output"), SpeakerArr::kMono);
}

DfnEffect::~DfnEffect() = default;

tresult PLUGIN_API DfnEffect::initialize(FUnknown* context) {
    tresult r = SingleComponentEffect::initialize(context);
    if (r != kResultOk) return r;

    // Deliberately light: module scanners (moduleinfotool, editors, the validator
    // scan phase) create instances and only inspect class info. Parsing a 4.7 MB
    // model and building the ggml graph there is slow and, on some platforms, fragile,
    // so the network is created on the first setupProcessing() at 48 kHz instead.
    hop_ = dfn::ModelConfig{}.hop_size;
    in_buf_.assign((size_t) hop_, 0.0f);
    hop_in_.assign((size_t) hop_, 0.0f);
    hop_out_.assign((size_t) hop_, 0.0f);
    out_ring_.assign((size_t) kRingCapacityHops * hop_, 0.0f);
    reset_pipeline();
    trace("initialize");
    return kResultOk;
}

void DfnEffect::ensure_model() {
    if (model_ != nullptr || model_attempted_) return;
    model_attempted_ = true;
    if (dfn_model_blob_size == 0) {
        trace("no model embedded, running as a pass-through");
        return;
    }
    std::string err;
    try {
        dfn::Model loaded = dfn::Model::load_memory(dfn_model_blob, (size_t) dfn_model_blob_size, &err);
        if (!loaded.valid()) {
            trace(std::string("model load failed: ") + err);
            return;
        }
        model_.reset(new dfn::Model(std::move(loaded)));
        std::snprintf(meters_.model_name, sizeof(meters_.model_name), "%s", model_->name().c_str());
        trace(std::string("model loaded: ") + model_->name());
    } catch (const std::exception& e) {
        trace(std::string("model load threw: ") + e.what());
        model_.reset();
    } catch (...) {
        trace("model load threw");
        model_.reset();
    }
}

void DfnEffect::build_engine() {
    engine_.reset();
    if (model_ == nullptr) return;
    try {
        engine_.reset(new dfn::StreamingEngine(*model_));
        latency_ = engine_->latency_samples() + hop_;
        trace("streaming engine ready, latency " + std::to_string(latency_));
    } catch (const std::exception& e) {
        trace(std::string("streaming engine failed: ") + e.what());
        engine_.reset();
        latency_ = 0;
    } catch (...) {
        trace("streaming engine failed");
        engine_.reset();
        latency_ = 0;
    }
}

void DfnEffect::trace(const std::string& msg) {
    if (std::getenv("DFN_PLUGIN_TRACE") == nullptr) return;
    std::fprintf(stderr, "dfn: %s\n", msg.c_str());
}
tresult PLUGIN_API DfnEffect::terminate() {
    engine_.reset();
    model_.reset();
    return SingleComponentEffect::terminate();
}

void DfnEffect::reset_pipeline() {
    std::fill(in_buf_.begin(), in_buf_.end(), 0.0f);
    std::fill(hop_out_.begin(), hop_out_.end(), 0.0f);
    std::fill(out_ring_.begin(), out_ring_.end(), 0.0f);
    in_fill_ = 0;
    out_head_ = 0;
    out_count_ = 0;
    out_pos_ = 0;
    if (engine_) {
        engine_->reset();
        // One hop of block buffering on top of the engine delay: the host-facing
        // latency is hop + (fft - hop) + lookahead * hop = 1920 samples.
        hop_out_.assign((size_t) hop_, 0.0f);
        push_out(hop_out_.data());
    }
}

void DfnEffect::push_out(const float* hop) {
    float* dst = out_ring_.data() + (size_t) ((out_head_ + out_count_) % kRingCapacityHops) * (size_t) hop_;
    std::memcpy(dst, hop, sizeof(float) * (size_t) hop_);
    if (out_count_ < kRingCapacityHops) {
        ++out_count_;
    } else {
        out_head_ = (out_head_ + 1) % kRingCapacityHops;
    }
}

tresult PLUGIN_API DfnEffect::setupProcessing(ProcessSetup& setup) {
    sample_rate_ = setup.sampleRate;
    engine_.reset();
    latency_ = 0;
    if (setup.symbolicSampleSize == kSample32 && setup.sampleRate == 48000.0) {
        ensure_model();
        if (model_ != nullptr) build_engine();
    } else {
        trace("unsupported rate / sample size, running as a pass-through");
    }
    meters_.latency.store(latency_);
    meters_.active.store(engine_ != nullptr);
    reset_pipeline();
    return SingleComponentEffect::setupProcessing(setup);
}
tresult PLUGIN_API DfnEffect::setActive(TBool state) {
    if (state) reset_pipeline();
    return SingleComponentEffect::setActive(state);
}

tresult PLUGIN_API DfnEffect::canProcessSampleSize(int32 symbolicSampleSize) {
    return symbolicSampleSize == kSample32 ? kResultTrue : kResultFalse;
}

tresult PLUGIN_API DfnEffect::setBusArrangements(SpeakerArrangement* inputs, int32 numIns,
                                                 SpeakerArrangement* outputs, int32 numOuts) {
    if (numIns != 1 || numOuts != 1) return kResultFalse;
    const bool mono = inputs[0] == SpeakerArr::kMono && outputs[0] == SpeakerArr::kMono;
    const bool stereo = inputs[0] == SpeakerArr::kStereo && outputs[0] == SpeakerArr::kStereo;
    if (!mono && !stereo) return kResultFalse;
    const tresult r = SingleComponentEffect::setBusArrangements(inputs, numIns, outputs, numOuts);
    if (r == kResultOk) reset_pipeline();
    return r;
}

tresult PLUGIN_API DfnEffect::process(ProcessData& data) {
    const int32 num = data.numSamples;
    if (num <= 0) return kResultOk;

    const int32 in_ch = (data.numInputs > 0) ? data.inputs[0].numChannels : 0;
    const int32 out_ch = (data.numOutputs > 0) ? data.outputs[0].numChannels : 0;
    if (out_ch <= 0 || data.outputs[0].channelBuffers32 == nullptr) return kResultOk;
    float** out_bufs = data.outputs[0].channelBuffers32;
    float** in_bufs = (in_ch > 0 && data.inputs[0].channelBuffers32 != nullptr)
                          ? data.inputs[0].channelBuffers32
                          : nullptr;
    const float in_scale = (in_bufs != nullptr) ? 1.0f / (float) in_ch : 0.0f;

    for (int32 i = 0; i < num; ++i) {
        float mono = 0.0f;
        if (in_bufs != nullptr) {
            for (int32 c = 0; c < in_ch; ++c) mono += in_bufs[c][i];
            mono *= in_scale;  // stereo (or more) is mixed down
        }
        in_buf_[(size_t) in_fill_++] = mono;
        if (in_fill_ >= hop_) {
            in_fill_ = 0;
            if (engine_) {
                engine_->process_hop(in_buf_.data(), hop_out_.data());
            } else {
                std::memcpy(hop_out_.data(), in_buf_.data(), sizeof(float) * (size_t) hop_);
            }
            push_out(hop_out_.data());
        }
        float v = 0.0f;
        if (out_count_ > 0) {
            v = out_ring_[(size_t) out_head_ * (size_t) hop_ + (size_t) out_pos_];
            if (++out_pos_ >= hop_) {
                out_pos_ = 0;
                out_head_ = (out_head_ + 1) % kRingCapacityHops;
                --out_count_;
            }
        }
        for (int32 c = 0; c < out_ch; ++c) out_bufs[c][i] = v;
        if (engine_ && out_count_ == 0) {
            // publish meters roughly once per hop
            meters_.lsnr_db.store(engine_->last_lsnr_db());
            meters_.mask_mean.store(engine_->last_mask_mean());
        }
    }
    return kResultOk;
}

IPlugView* PLUGIN_API DfnEffect::createView(FIDString name) {
    if (name != nullptr && std::strcmp(name, ViewType::kEditor) == 0) {
        return new DfnView(&meters_);
    }
    return nullptr;
}

//------------------------------------------------------------------------
} // namespace Vst
} // namespace Steinberg

//------------------------------------------------------------------------
static const Steinberg::FUID kDfnEffectUID(0x4E6F6974, 0x63754664, 0x66000000, 0x00000001);

BEGIN_FACTORY_DEF("DeepFilterNet", "https://github.com/Rikorose/DeepFilterNet", "mailto:none@example.com")

DEF_CLASS2(INLINE_UID_FROM_FUID(kDfnEffectUID), PClassInfo::kManyInstances, kVstAudioEffectClass,
           "DeepFilterNet", 0, "Fx", "1.0.0", kVstVersionString,
           Steinberg::Vst::DfnEffect::createInstance)

END_FACTORY