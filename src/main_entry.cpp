#include "cli_entry.h"
#include "file_utils.h"
#ifdef _WIN32
#include <shellapi.h>
#endif

#include <iostream>
#include <stdexcept>
#include <vector>

int moe_engine_entry(int argc, char** argv) {
    try {
#ifdef _WIN32
        int argument_count = 0;
        auto arguments = CommandLineToArgvW(GetCommandLineW(), &argument_count);
        if (!arguments) throw std::runtime_error("Cannot decode the Windows command line.");
        struct ArgumentGuard { LPWSTR* value; ~ArgumentGuard() { LocalFree(value); } } guard{arguments};
        std::vector<std::string> encoded;
        encoded.reserve(static_cast<size_t>(argument_count));
        for (int index = 0; index < argument_count; ++index) encoded.push_back(moe::wide_to_utf8(arguments[index]));
        std::vector<char*> pointers;
        pointers.reserve(encoded.size() + 1);
        for (auto& argument : encoded) pointers.push_back(argument.data());
        pointers.push_back(nullptr);
        return run_cli(argument_count, pointers.data());
#else
        return run_cli(argc, argv);
#endif
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << "\n";
        return 1;
    }
}

#ifndef MOE_WINDOWS_ISA_GUARD
int main(int argc, char** argv) {
    return moe_engine_entry(argc, argv);
}
#endif
