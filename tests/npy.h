#pragma once

// Minimal reader for the .npy files written by scripts/gen_golden_frontend.py
// (numpy v1/v2, C order, little-endian float32 only).

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

struct NpyArray {
    std::vector<int64_t> shape;
    std::vector<float> data;

    size_t count() const {
        size_t n = 1;
        for (int64_t s : shape) n *= static_cast<size_t>(s);
        return n;
    }
};

inline NpyArray load_npy_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (blob.size() < 12 || static_cast<unsigned char>(blob[0]) != 0x93 || blob.compare(1, 5, "NUMPY") != 0) {
        throw std::runtime_error("not a npy file: " + path);
    }
    const int major = static_cast<unsigned char>(blob[6]);
    size_t header_len = 0;
    size_t header_off = 0;
    if (major == 1) {
        header_len = static_cast<unsigned char>(blob[8]) |
                     (static_cast<size_t>(static_cast<unsigned char>(blob[9])) << 8);
        header_off = 10;
    } else if (major == 2 || major == 3) {
        uint32_t len = 0;
        std::memcpy(&len, blob.data() + 8, sizeof(len));
        header_len = len;
        header_off = 12;
    } else {
        throw std::runtime_error("unsupported npy version");
    }
    if (header_off + header_len > blob.size()) throw std::runtime_error("truncated npy header");
    const std::string header = blob.substr(header_off, header_len);
    if (header.find("<f4") == std::string::npos) {
        throw std::runtime_error("only <f4 arrays are supported: " + path);
    }
    if (header.find("True") != std::string::npos) {
        throw std::runtime_error("fortran order is not supported: " + path);
    }

    NpyArray out;
    const std::string key = "'shape': (";
    const size_t pos = header.find(key);
    if (pos == std::string::npos) throw std::runtime_error("no shape in npy header");
    size_t i = pos + key.size();
    while (i < header.size() && header[i] != ')') {
        while (i < header.size() && std::isspace(static_cast<unsigned char>(header[i]))) ++i;
        if (i < header.size() && (std::isdigit(static_cast<unsigned char>(header[i])) || header[i] == '-')) {
            const size_t start = i;
            while (i < header.size() && (std::isdigit(static_cast<unsigned char>(header[i])) || header[i] == '-')) ++i;
            out.shape.push_back(std::stoll(header.substr(start, i - start)));
        } else {
            ++i;
        }
    }

    const size_t data_off = header_off + header_len;
    const size_t n = out.count();
    if (data_off + n * sizeof(float) > blob.size()) throw std::runtime_error("truncated npy data");
    out.data.resize(n);
    std::memcpy(out.data.data(), blob.data() + data_off, n * sizeof(float));
    return out;
}