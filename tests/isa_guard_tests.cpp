#include "isa_guard.h"

#include <cstdlib>
#include <iostream>

using moe::EngineIsaFeatures;
using moe::engine_isa_supported;

namespace {

unsigned checks = 0;

void require(bool condition, const char* message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

EngineIsaFeatures supported_features() {
    return {true, true, true, true, true, true, (1ull << 1) | (1ull << 2)};
}

struct FakeProbe {
    int max_leaf = 7;
    unsigned int basic = (1u << 12) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    unsigned int extended = 1u << 5;
    uint64_t xcr0 = 6;
    unsigned int visited_leaves = 0;
    unsigned int xgetbv_calls = 0;

    static void cpuid(void* context, int leaf, int subleaf, int* registers) noexcept {
        auto& fake = *static_cast<FakeProbe*>(context);
        require(leaf <= fake.max_leaf && subleaf == 0, "only available CPUID leaves are queried");
        fake.visited_leaves |= 1u << leaf;
        for (int index = 0; index < 4; ++index) registers[index] = 0;
        if (leaf == 0) registers[0] = fake.max_leaf;
        else if (leaf == 1) registers[2] = static_cast<int>(fake.basic);
        else if (leaf == 7) registers[1] = static_cast<int>(fake.extended);
        else require(false, "unexpected CPUID leaf");
    }

    static uint64_t xgetbv(void* context) noexcept {
        auto& fake = *static_cast<FakeProbe*>(context);
        ++fake.xgetbv_calls;
        return fake.xcr0;
    }

    EngineIsaFeatures detect() {
        return moe::detect_engine_isa({this, cpuid, xgetbv});
    }
};

}

int main() {
    require(engine_isa_supported(supported_features()), "supported CPU and OS state accepted");
    require(!engine_isa_supported({}), "empty feature set rejected");
    for (auto flag : {&EngineIsaFeatures::avx, &EngineIsaFeatures::xsave, &EngineIsaFeatures::osxsave,
                      &EngineIsaFeatures::fma, &EngineIsaFeatures::f16c, &EngineIsaFeatures::avx2}) {
        auto features = supported_features();
        features.*flag = false;
        require(!engine_isa_supported(features), "missing mandatory feature rejected");
    }
    for (const uint64_t state : {0ull, 2ull, 4ull}) {
        auto features = supported_features();
        features.xcr0 = state;
        require(!engine_isa_supported(features), "incomplete XMM/YMM OS state rejected");
    }
    auto features = supported_features();
    features.xcr0 |= 0xe0;
    require(engine_isa_supported(features), "unrelated enabled XCR0 state is accepted");
    require(!engine_isa_supported(moe::detect_engine_isa({})), "missing probe functions rejected");
    FakeProbe missing_callback;
    require(!engine_isa_supported(moe::detect_engine_isa({&missing_callback, FakeProbe::cpuid, nullptr})), "missing XGETBV callback rejected");
    require(missing_callback.visited_leaves == 0, "incomplete probe is not called");
    require(!engine_isa_supported(moe::detect_engine_isa({&missing_callback, nullptr, FakeProbe::xgetbv})), "missing CPUID callback rejected");
    require(missing_callback.xgetbv_calls == 0, "XGETBV never called without CPUID");

    for (const int max_leaf : {0, 1, 6}) {
        FakeProbe fake;
        fake.max_leaf = max_leaf;
        require(!engine_isa_supported(fake.detect()), "old CPUID leaf range rejected");
        require(fake.visited_leaves == 1, "old CPUs only query maximum leaf");
        require(fake.xgetbv_calls == 0, "XGETBV skipped on old CPUs");
    }
    for (const unsigned int bit : {12u, 26u, 27u, 28u, 29u}) {
        FakeProbe fake;
        fake.basic &= ~(1u << bit);
        require(!engine_isa_supported(fake.detect()), "missing CPUID basic feature rejected");
        require(fake.xgetbv_calls == 0, "XGETBV skipped without mandatory CPU and OS features");
    }
    FakeProbe no_avx2;
    no_avx2.extended = 0;
    require(!engine_isa_supported(no_avx2.detect()), "CPUID without AVX2 rejected");
    require(no_avx2.xgetbv_calls == 0, "XGETBV skipped without AVX2");
    for (const uint64_t state : {0ull, 2ull, 4ull, 6ull, 0xe6ull}) {
        FakeProbe fake;
        fake.max_leaf = 32;
        fake.basic |= 1u << 31;
        fake.extended |= 1u << 31;
        fake.xcr0 = state;
        const auto detected = fake.detect();
        require(engine_isa_supported(detected) == ((state & 6) == 6), "XGETBV state controls admission");
        require(detected.xcr0 == state, "XGETBV result preserved");
        require(fake.visited_leaves == ((1u << 0) | (1u << 1) | (1u << 7)), "expected CPUID leaves queried");
        require(fake.xgetbv_calls == 1, "XGETBV queried exactly once on supported hardware");
    }
    std::cout << checks << "/" << checks << " engine ISA guard checks passed.\n";
    return 0;
}
