#pragma once

#include <cstdint>

namespace moe {

struct EngineIsaFeatures {
    bool avx = false;
    bool xsave = false;
    bool osxsave = false;
    bool fma = false;
    bool f16c = false;
    bool avx2 = false;
    uint64_t xcr0 = 0;
};

struct EngineIsaProbe {
    void* context = nullptr;
    void (*cpuid)(void*, int, int, int*) noexcept = nullptr;
    uint64_t (*xgetbv)(void*) noexcept = nullptr;
};

EngineIsaFeatures detect_engine_isa(const EngineIsaProbe& probe) noexcept;
bool engine_isa_supported(const EngineIsaFeatures& features) noexcept;

#ifdef _WIN32
EngineIsaFeatures windows_engine_isa() noexcept;
#endif

}
