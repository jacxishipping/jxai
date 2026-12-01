#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace moe {

inline void verification_require(bool condition, std::string_view expectation) {
    if (!condition) throw std::runtime_error("Verification failed: " + std::string(expectation));
}

}
