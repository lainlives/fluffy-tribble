#include "dfn_plugin.h"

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

    std::string err;
    model_.reset(new dfn::Model());
    *model_ = dfn::Model::load_memory(dfn_model_blob, static_cast<size_t>(dfn_model_blob_size), &err);
    if (!model_->valid()) {
        std::fprintf(stderr, "dfn: model load failed: %s\n", err.c_str());
        model_.reset();
    }
    hop_ = dfn::ModelConfig{}.hop_size;
    // Create the engine eagerly so a host that queries latency before setupProcessing
    // still sees the 48 kHz figure; setupProcessing rebuilds it for other rates.
    if (std::getenv("DFN_PLUGIN_TRACE") != nullptr) {
        std::fprintf(stderr, "dfn: initialize model=%d sr=%d\n", model_ && model_->valid() ? 1 : 0,
                     model_ && model_->valid() ? model_->config().sample_rate : 0);
    }
    if (model_ && model_->valid() && model_->config().sample_rate == 48000) {
        try {
            engine_.reset(new dfn::StreamingEngine(*model_));
            latency_ = engine_->latency_samples() + hop_;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "dfn: streaming engine failed: %s\n", e.what());
        }
    }
    in_buf_.assign((size_t) hop_, 0.0f);
    hop_in_.assign((size_t) hop_, 0.0f);
    hop_out_.assign((size_t) hop_, 0.0f);
    out_ring_.assign((size_t) kRingCapacityHops * hop_, 0.0f);
    reset_pipeline();
    return kResultOk;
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
    if (model_ && model_->valid() && setup.sampleRate == 48000.0 &&
        setup.symbolicSampleSize == kSample32) {
        try {
            engine_.reset(new dfn::StreamingEngine(*model_));
            latency_ = engine_->latency_samples() + hop_;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "dfn: streaming engine failed: %s\n", e.what());
            engine_.reset();
            latency_ = 0;
        }
    } else {
        latency_ = 0;
    }
    if (std::getenv("DFN_PLUGIN_TRACE") != nullptr) {
        std::fprintf(stderr, "dfn: setup sr=%.1f engine=%d latency=%d\n", setup.sampleRate, engine_ ? 1 : 0,
                     latency_);
    }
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
    if (numIns == 1 && numOuts == 1 && inputs[0] == SpeakerArr::kMono && outputs[0] == SpeakerArr::kMono) {
        return SingleComponentEffect::setBusArrangements(inputs, numIns, outputs, numOuts);
    }
    return kResultFalse;
}

tresult PLUGIN_API DfnEffect::process(ProcessData& data) {
    const int32 num = data.numSamples;
    if (num <= 0) return kResultOk;

    float* in = nullptr;
    float* out = nullptr;
    if (data.numInputs > 0 && data.inputs[0].numChannels > 0) in = data.inputs[0].channelBuffers32[0];
    if (data.numOutputs > 0 && data.outputs[0].numChannels > 0) out = data.outputs[0].channelBuffers32[0];
    if (out == nullptr) return kResultOk;

    for (int32 i = 0; i < num; ++i) {
        in_buf_[(size_t) in_fill_++] = (in != nullptr) ? in[i] : 0.0f;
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
        out[i] = v;
    }
    return kResultOk;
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