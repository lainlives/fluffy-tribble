#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dfn {

struct AudioBuffer {
    int sample_rate = 0;
    std::vector<float> samples;  // mono
};

// Reads a RIFF/WAVE file (PCM 8/16/24/32-bit or IEEE float) and downmixes to mono.
bool read_wav(const std::string& path, AudioBuffer* out, std::string* err);

// Writes a 16-bit PCM (bits == 16) or 32-bit float (bits == 32) mono WAV file.
bool write_wav(const std::string& path, const AudioBuffer& in, int bits, std::string* err);

} // namespace dfn