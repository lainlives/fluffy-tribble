#include "wav.h"

#include <cstdio>
#include <cstring>

namespace dfn {
namespace {

uint32_t rd32(const uint8_t* p) { return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24); }
uint16_t rd16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

void wr32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t) (x & 0xff));
    v.push_back((uint8_t) ((x >> 8) & 0xff));
    v.push_back((uint8_t) ((x >> 16) & 0xff));
    v.push_back((uint8_t) ((x >> 24) & 0xff));
}
void wr16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back((uint8_t) (x & 0xff));
    v.push_back((uint8_t) ((x >> 8) & 0xff));
}

float pcm_to_float(const uint8_t* p, int bits) {
    switch (bits) {
        case 8: return ((int) p[0] - 128) / 128.0f;
        case 16: return (int16_t) rd16(p) / 32768.0f;
        case 24: {
            int32_t v = (int32_t) ((uint32_t) p[0] << 8 | (uint32_t) p[1] << 16 | (uint32_t) p[2] << 24) >> 8;
            return v / 8388608.0f;
        }
        case 32: {
            int32_t v = (int32_t) rd32(p);
            return v / 2147483648.0f;
        }
        default: return 0.0f;
    }
}

} // namespace

bool read_wav(const std::string& path, AudioBuffer* out, std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    std::vector<uint8_t> data;
    uint8_t buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) data.insert(data.end(), buf, buf + n);
    std::fclose(f);
    if (data.size() < 44 || std::memcmp(data.data(), "RIFF", 4) != 0 || std::memcmp(data.data() + 8, "WAVE", 4) != 0) {
        if (err) *err = "not a RIFF/WAVE file";
        return false;
    }
    int channels = 1;
    int bits = 16;
    int rate = 48000;
    int format = 1;
    size_t pos = 12;
    const uint8_t* payload = nullptr;
    size_t payload_size = 0;
    while (pos + 8 <= data.size()) {
        const char* id = reinterpret_cast<const char*>(data.data() + pos);
        const uint32_t size = rd32(data.data() + pos + 4);
        const size_t body = pos + 8;
        if (body + size > data.size()) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            format = rd16(data.data() + body);
            channels = rd16(data.data() + body + 2);
            rate = (int) rd32(data.data() + body + 4);
            bits = rd16(data.data() + body + 14);
            if (format == 0xfffe && size >= 40) {
                format = rd16(data.data() + body + 24);  // WAVE_FORMAT_EXTENSIBLE sub-format
            }
        } else if (std::memcmp(id, "data", 4) == 0) {
            payload = data.data() + body;
            payload_size = size;
        }
        pos = body + size + (size & 1u);
    }
    if (payload == nullptr) {
        if (err) *err = "no data chunk";
        return false;
    }
    const bool is_float = format == 3;
    const int bytes = bits / 8;
    if (!is_float && !(bits == 8 || bits == 16 || bits == 24 || bits == 32)) {
        if (err) *err = "unsupported PCM bit depth";
        return false;
    }
    const size_t frames = payload_size / (bytes * channels);
    out->sample_rate = rate;
    out->samples.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < channels; ++c) {
            const uint8_t* p = payload + (i * channels + c) * bytes;
            if (is_float && bits == 32) {
                float v;
                std::memcpy(&v, p, 4);
                acc += v;
            } else {
                acc += pcm_to_float(p, bits);
            }
        }
        out->samples[i] = acc / (float) channels;
    }
    return true;
}

bool write_wav(const std::string& path, const AudioBuffer& in, int bits, std::string* err) {
    const int bytes = bits / 8;
    const uint32_t data_size = (uint32_t) (in.samples.size() * bytes);
    std::vector<uint8_t> out;
    out.reserve(data_size + 64);
    out.insert(out.end(), { 'R', 'I', 'F', 'F' });
    wr32(out, 36 + data_size);
    out.insert(out.end(), { 'W', 'A', 'V', 'E' });
    out.insert(out.end(), { 'f', 'm', 't', ' ' });
    wr32(out, 16);
    wr16(out, bits == 32 ? 3 : 1);
    wr16(out, 1);
    wr32(out, (uint32_t) in.sample_rate);
    wr32(out, (uint32_t) (in.sample_rate * bytes));
    wr16(out, (uint16_t) bytes);
    wr16(out, (uint16_t) bits);
    out.insert(out.end(), { 'd', 'a', 't', 'a' });
    wr32(out, data_size);
    if (bits == 32) {
        for (float s : in.samples) {
            float v = s;
            uint8_t b[4];
            std::memcpy(b, &v, 4);
            out.insert(out.end(), b, b + 4);
        }
    } else {
        for (float s : in.samples) {
            float v = s < -1.0f ? -1.0f : (s > 1.0f ? 1.0f : s);
            wr16(out, (uint16_t) (int16_t) (v * 32767.0f));
        }
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        if (err) *err = "cannot write " + path;
        return false;
    }
    const size_t written = std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
    return written == out.size();
}

} // namespace dfn