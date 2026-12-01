#if defined(_MSC_VER)
#pragma runtime_checks("", off)
#endif

#include "isa_guard.h"

namespace moe {

EngineIsaFeatures detect_engine_isa(const EngineIsaProbe& probe) noexcept {
    if (!probe.cpuid || !probe.xgetbv) return {};
    int registers[4] = {};
    probe.cpuid(probe.context, 0, 0, registers);
    if (registers[0] < 7) return {};

    probe.cpuid(probe.context, 1, 0, registers);
    const auto basic_features = static_cast<unsigned int>(registers[2]);
    EngineIsaFeatures result;
    result.fma = (basic_features & (1u << 12)) != 0;
    result.xsave = (basic_features & (1u << 26)) != 0;
    result.osxsave = (basic_features & (1u << 27)) != 0;
    result.avx = (basic_features & (1u << 28)) != 0;
    result.f16c = (basic_features & (1u << 29)) != 0;
    probe.cpuid(probe.context, 7, 0, registers);
    result.avx2 = (static_cast<unsigned int>(registers[1]) & (1u << 5)) != 0;
    if (result.avx && result.xsave && result.osxsave && result.fma && result.f16c && result.avx2) {
        result.xcr0 = probe.xgetbv(probe.context);
    }
    return result;
}

bool engine_isa_supported(const EngineIsaFeatures& features) noexcept {
    constexpr uint64_t kXmmState = 1ull << 1;
    constexpr uint64_t kYmmState = 1ull << 2;
    constexpr uint64_t kRequiredState = kXmmState | kYmmState;
    return features.avx && features.xsave && features.osxsave && features.fma && features.f16c && features.avx2 &&
           (features.xcr0 & kRequiredState) == kRequiredState;
}

}
