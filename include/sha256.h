#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace moe {

class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        h_[0] = 0x6a09e667; h_[1] = 0xbb67ae85; h_[2] = 0x3c6ef372; h_[3] = 0xa54ff53a;
        h_[4] = 0x510e527f; h_[5] = 0x9b05688c; h_[6] = 0x1f83d9ab; h_[7] = 0x5be0cd19;
        total_len_ = 0;
        buf_len_ = 0;
    }
    void update(const uint8_t* data, size_t len) {
        total_len_ += len;
        while (len > 0) {
            size_t take = (std::min)(len, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == sizeof(buf_)) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }
    void finish(uint8_t out[32]) {
        const uint64_t bits = total_len_ * 8;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_bytes[8];
        for (int index = 0; index < 8; ++index) {
            len_bytes[index] = static_cast<uint8_t>((bits >> (56 - 8 * index)) & 0xFF);
        }
        update(len_bytes, 8);
        for (int index = 0; index < 8; ++index) {
            out[4 * index] = static_cast<uint8_t>((h_[index] >> 24) & 0xFF);
            out[4 * index + 1] = static_cast<uint8_t>((h_[index] >> 16) & 0xFF);
            out[4 * index + 2] = static_cast<uint8_t>((h_[index] >> 8) & 0xFF);
            out[4 * index + 3] = static_cast<uint8_t>(h_[index] & 0xFF);
        }
    }

    std::string finish_hex() {
        uint8_t digest[32]; finish(digest);
        constexpr char hex[] = "0123456789abcdef";
        std::string result; result.reserve(64);
        for (auto byte : digest) { result.push_back(hex[byte >> 4]); result.push_back(hex[byte & 15]); }
        return result;
    }

private:
    static uint32_t rotr(uint32_t value, int shift) { return (value >> shift) | (value << (32 - shift)); }
    void compress(const uint8_t* block) {
        static const uint32_t constants[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        uint32_t schedule[64];
        for (int round = 0; round < 16; ++round) {
            schedule[round] = (static_cast<uint32_t>(block[4 * round]) << 24) |
                   (static_cast<uint32_t>(block[4 * round + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * round + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * round + 3]);
        }
        for (int round = 16; round < 64; ++round) {
            uint32_t s0 = rotr(schedule[round - 15], 7) ^ rotr(schedule[round - 15], 18) ^ (schedule[round - 15] >> 3);
            uint32_t s1 = rotr(schedule[round - 2], 17) ^ rotr(schedule[round - 2], 19) ^ (schedule[round - 2] >> 10);
            schedule[round] = schedule[round - 16] + s0 + schedule[round - 7] + s1;
        }
        uint32_t working0 = h_[0], working1 = h_[1], working2 = h_[2], working3 = h_[3];
        uint32_t working4 = h_[4], working5 = h_[5], working6 = h_[6], working7 = h_[7];
        for (int round = 0; round < 64; ++round) {
            uint32_t S1 = rotr(working4, 6) ^ rotr(working4, 11) ^ rotr(working4, 25);
            uint32_t ch = (working4 & working5) ^ (~working4 & working6);
            uint32_t t1 = working7 + S1 + ch + constants[round] + schedule[round];
            uint32_t S0 = rotr(working0, 2) ^ rotr(working0, 13) ^ rotr(working0, 22);
            uint32_t maj = (working0 & working1) ^ (working0 & working2) ^ (working1 & working2);
            uint32_t t2 = S0 + maj;
            working7 = working6; working6 = working5; working5 = working4; working4 = working3 + t1; working3 = working2; working2 = working1; working1 = working0; working0 = t1 + t2;
        }
        h_[0] += working0; h_[1] += working1; h_[2] += working2; h_[3] += working3;
        h_[4] += working4; h_[5] += working5; h_[6] += working6; h_[7] += working7;
    }
    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_ = 0;
    uint64_t total_len_ = 0;
};

}
