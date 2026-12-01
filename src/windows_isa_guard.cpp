#if defined(_MSC_VER)
#pragma runtime_checks("", off)
#endif

#include "cli_entry.h"
#include "isa_guard.h"

#include <windows.h>

extern "C" int __cdecl mainCRTStartup();

extern "C" int __cdecl moe_windows_startup() {
    if (!moe::engine_isa_supported(moe::windows_engine_isa())) {
        static constexpr char message[] = "[ERROR] This JXAI engine build requires an x64 CPU with AVX2, FMA, F16C, and OS-enabled AVX state. The engine was not started.\r\n";
        DWORD written = 0;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), message, static_cast<DWORD>(sizeof(message) - 1), &written, nullptr);
        ExitProcess(1);
    }
    return mainCRTStartup();
}

int main(int argc, char** argv) {
    return moe_engine_entry(argc, argv);
}
