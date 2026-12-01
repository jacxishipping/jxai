#if defined(_MSC_VER)
#pragma runtime_checks("", off)
#endif

#include "cli_entry.h"
#include "isa_guard.h"

#include <windows.h>
#include <cstring>

namespace {

bool initialized = false;

struct InitializationSentinel {
    InitializationSentinel() noexcept {
#if MOE_TEST_ISA_SUPPORTED
        initialized = true;
#else
        ExitProcess(92);
#endif
    }
};

InitializationSentinel sentinel;

}

namespace moe {

EngineIsaFeatures windows_engine_isa() noexcept {
#if MOE_TEST_ISA_SUPPORTED
    return {true, true, true, true, true, true, 6};
#else
    return {};
#endif
}

}

int moe_engine_entry(int argc, char** argv) {
    if (!initialized) return 93;
    if (argc != 2 || std::strcmp(argv[1], "forwarded-argument") != 0) return 94;
    return 43;
}
