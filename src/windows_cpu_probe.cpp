#if defined(_MSC_VER)
#pragma runtime_checks("", off)
#endif

#include "isa_guard.h"

#include <intrin.h>

namespace moe {
namespace {

void cpuid(void*, int leaf, int subleaf, int* registers) noexcept {
    __cpuidex(registers, leaf, subleaf);
}

uint64_t xgetbv(void*) noexcept {
    return _xgetbv(0);
}

}

EngineIsaFeatures windows_engine_isa() noexcept {
    return detect_engine_isa({nullptr, cpuid, xgetbv});
}

}
