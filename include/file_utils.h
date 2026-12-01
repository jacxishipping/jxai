#pragma once

#include "common.h"
#include <filesystem>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace moe {

inline bool valid_utf8(std::string_view text) {
    for (size_t index = 0; index < text.size();) {
        const auto first = static_cast<uint8_t>(text[index++]);
        if (first < 0x80) continue;
        uint32_t point = 0, minimum = 0; size_t following = 0;
        if (first >= 0xc2 && first <= 0xdf) { point = first & 31; minimum = 0x80; following = 1; }
        else if (first >= 0xe0 && first <= 0xef) { point = first & 15; minimum = 0x800; following = 2; }
        else if (first >= 0xf0 && first <= 0xf4) { point = first & 7; minimum = 0x10000; following = 3; }
        else return false;
        if (following > text.size() - index) return false;
        for (size_t part = 0; part < following; ++part) {
            const auto next = static_cast<uint8_t>(text[index++]);
            if ((next & 0xc0) != 0x80) return false;
            point = (point << 6) | (next & 63);
        }
        if (point < minimum || point > 0x10ffff || (point >= 0xd800 && point <= 0xdfff)) return false;
    }
    return true;
}
inline std::filesystem::path utf8_path(const std::string& text) {
    if (text.find('\0') != std::string::npos || !valid_utf8(text))
        throw std::invalid_argument("Filesystem paths must be valid UTF-8 without NUL characters.");
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}
inline std::filesystem::path utf8_path(const char* text) { return utf8_path(std::string(text)); }
inline const std::filesystem::path& utf8_path(const std::filesystem::path& path) { return path; }
inline std::string path_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}
#ifdef _WIN32
inline std::wstring utf8_to_wide(const std::string& text) {
    if (text.size() > static_cast<size_t>(std::numeric_limits<int>::max()) || text.find('\0') != std::string::npos)
        throw std::invalid_argument("Invalid UTF-8 text length or embedded NUL.");
    if (text.empty()) return {};
    const auto count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (!count) throw std::invalid_argument("Invalid UTF-8 text.");
    std::wstring result(count, L'\0');
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), result.data(), count))
        throw std::invalid_argument("UTF-8 conversion failed.");
    return result;
}
inline std::string wide_to_utf8(std::wstring_view text) {
    if (text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::invalid_argument("UTF-16 text is too long.");
    if (text.empty()) return {};
    const auto count = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
    if (!count) throw std::invalid_argument("Invalid UTF-16 text.");
    std::string result(count, '\0');
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), result.data(), count, nullptr, nullptr))
        throw std::invalid_argument("UTF-16 conversion failed.");
    return result;
}
inline std::filesystem::path utf8_path(const wchar_t* text) { return std::filesystem::path(text); }
inline std::filesystem::path utf8_path(const std::wstring& text) { return std::filesystem::path(text); }
#endif
inline std::string get_env_utf8(const char* name) {
#ifdef _WIN32
    const auto key = utf8_to_wide(name);
    DWORD length = GetEnvironmentVariableW(key.c_str(), nullptr, 0);
    while (length) {
        std::wstring value(length, L'\0');
        const auto written = GetEnvironmentVariableW(key.c_str(), value.data(), length);
        if (!written) return {};
        if (written < length) { value.resize(written); return wide_to_utf8(value); }
        length = written + 1;
    }
    return {};
#else
    const auto* value = std::getenv(name);
    return value ? value : "";
#endif
}

}
