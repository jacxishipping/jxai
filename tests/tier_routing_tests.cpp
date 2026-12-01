#include "tier.h"
#include "verification.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>

namespace {

unsigned checks = 0;

void require(bool condition, const char* message) {
    ++checks;
    moe::verification_require(condition, message);
}

template<class Action>
void expect_invalid(Action action, const char* message) {
    bool rejected = false;
    try { action(); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, message);
}

void admit(moe::LFRUTierManager& manager, uint32_t layer, uint32_t expert) {
    require(manager.admit_expert(layer, expert, {1}, {2}, {3}) != nullptr, "test expert enters the resident cache");
}

void test_exact_routing() {
    for (unsigned seed = 0; seed < 32; ++seed) {
        moe::LFRUTierManager cold, warm;
        cold.init(2, 8, 16, 0);
        warm.init(2, 8, 16, 0);
        require(cold.cache_route_epsilon() == 0.0 && warm.cache_route_epsilon() == 0.0, "routing defaults to exact top-k");
        for (uint32_t layer = 0; layer < 2; ++layer) {
            for (uint32_t expert = 0; expert < 8; ++expert) {
                if ((expert + seed + layer) % 2 == 0) admit(warm, layer, expert);
            }
            std::vector<float> logits(8);
            for (uint32_t expert = 0; expert < 8; ++expert)
                logits[expert] = seed % 4 == 0 ? 1.0f : std::sin(static_cast<float>((seed + 1) * (expert + 3))) * 0.02f;
            std::vector<uint32_t> expected(8);
            std::iota(expected.begin(), expected.end(), 0u);
            std::sort(expected.begin(), expected.end(), [&](uint32_t left, uint32_t right) {
                return logits[left] != logits[right] ? logits[left] > logits[right] : left < right;
            });
            for (uint32_t requested : {1u, 2u, 4u, 8u, 12u}) {
                const auto uncached = cold.select_experts_cache_aware(layer, logits.data(), 8, requested);
                const auto cached = warm.select_experts_cache_aware(layer, logits.data(), 8, requested);
                const size_t count = std::min<size_t>(requested, 8);
                require(uncached.size() == count && cached.size() == count, "top-k output count is bounded by expert count");
                double probability_sum = 0.0;
                for (size_t index = 0; index < count; ++index) {
                    require(uncached[index].expert_idx == expected[index] && cached[index].expert_idx == expected[index],
                        "cache residency cannot change exact expert identities or tie ordering");
                    require(uncached[index].raw_logit == logits[expected[index]] && cached[index].raw_logit == logits[expected[index]],
                        "selected raw logits match their original experts");
                    require(uncached[index].prob == cached[index].prob && std::isfinite(cached[index].prob) && cached[index].prob > 0.0f,
                        "cache residency cannot change finite normalized routing weights");
                    require(!uncached[index].was_cache_routed && !cached[index].was_cache_routed,
                        "exact mode never marks an expert substitution");
                    require(cached[index].was_cache_hit == warm.is_resident(layer, cached[index].expert_idx),
                        "cache-hit telemetry reflects actual residency");
                    probability_sum += cached[index].prob;
                }
                require(std::fabs(probability_sum - 1.0) < 1e-6, "routing probabilities sum to one");
            }
        }
        require(cold.total_cache_routed() == 0 && warm.total_cache_routed() == 0, "exact routing records no substitutions");
    }
}

void test_approximate_routing() {
    moe::LFRUTierManager manager;
    manager.init(1, 4, 4, 0);
    admit(manager, 0, 2);
    const float logits[] = {1.0f, 0.96f, 0.95f, -1.0f};
    auto result = manager.select_experts_cache_aware(0, logits, 4, 2);
    require(result[0].expert_idx == 0 && result[1].expert_idx == 1, "resident near-tie alternatives do not bias defaults");
    manager.set_cache_route_epsilon(0.005);
    result = manager.select_experts_cache_aware(0, logits, 4, 2);
    require(result[0].expert_idx == 0 && result[1].expert_idx == 1, "substitution respects its explicit logit-gap bound");
    manager.set_cache_route_epsilon(0.01);
    result = manager.select_experts_cache_aware(0, logits, 4, 2);
    require(result[0].expert_idx == 0 && result[1].expert_idx == 2 && !result[0].was_cache_routed && result[1].was_cache_routed,
        "epsilon applies independently to each candidate, not only the highest-ranked expert");
    manager.set_cache_route_epsilon(0.08);
    result = manager.select_experts_cache_aware(0, logits, 4, 2);
    require(result[0].expert_idx == 2 && result[1].expert_idx == 1, "explicit approximate mode can select a resident near-tie expert");
    require(result[0].was_cache_routed && result[0].was_cache_hit && !result[1].was_cache_routed,
        "approximation and hit flags identify the actual substituted expert");
    require(result[0].raw_logit == logits[2] && result[1].raw_logit == logits[1], "substitution retains the chosen expert logits");
    require(std::fabs(result[0].prob + result[1].prob - 1.0f) < 1e-6f && result[0].prob < result[1].prob,
        "approximate weights normalize over the substituted experts");
    require(manager.total_cache_routed() == 2, "substitution counter increments once for each routed selection");
    result = manager.select_experts_cache_aware(0, logits, 4, 4);
    require(result.size() == 4 && manager.total_cache_routed() == 2, "selecting every expert cannot introduce substitutions");
    manager.set_cache_route_epsilon(0.0);
    result = manager.select_experts_cache_aware(0, logits, 4, 2);
    require(result[0].expert_idx == 0 && result[1].expert_idx == 1, "zero epsilon restores exact identities immediately");
    require(!result[0].was_cache_routed && manager.total_cache_routed() == 2, "counter remains cumulative after approximation is disabled");
    manager.init(1, 4, 4, 0, 0.1);
    admit(manager, 0, 2);
    admit(manager, 0, 3);
    const float near_ties[] = {1.0f, 0.98f, 0.97f, 0.96f};
    result = manager.select_experts_cache_aware(0, near_ties, 4, 2);
    require(result[0].expert_idx == 2 && result[1].expert_idx == 3 && result[0].expert_idx != result[1].expert_idx,
        "multiple substitutions never select the same expert twice");
    require(manager.total_cache_routed() == 2, "each actual substitution is counted");
}

void test_input_guards() {
    moe::LFRUTierManager manager;
    manager.init(1, 2, 2, 0);
    const float logits[] = {1.0f, 0.5f};
    require(manager.select_experts_cache_aware(0, nullptr, 2, 0).empty(), "zero top-k is safe without a logits pointer");
    require(manager.select_experts_cache_aware(0, nullptr, 0, 1).empty(), "zero experts returns no selection");
    expect_invalid([&] { manager.select_experts_cache_aware(0, nullptr, 2, 1); }, "nonempty routing rejects a null pointer");
    expect_invalid([&] { manager.select_experts_cache_aware(1, logits, 2, 1); }, "routing rejects an invalid layer");
    expect_invalid([&] { manager.select_experts_cache_aware(0, logits, 1, 1); }, "routing rejects mismatched model dimensions");
    for (double invalid : {-0.1, std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        expect_invalid([&] { manager.set_cache_route_epsilon(invalid); }, "invalid epsilon updates are rejected");
        require(manager.cache_route_epsilon() == 0.0, "invalid epsilon updates preserve the current policy");
        expect_invalid([&] { manager.init(1, 2, 2, 0, invalid); }, "invalid initialization epsilon is rejected");
        require(manager.cache_route_epsilon() == 0.0 && manager.n_experts() == 2, "invalid initialization preserves the working manager");
    }
    for (float invalid : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        const float bad_logits[] = {1.0f, invalid};
        expect_invalid([&] { manager.select_experts_cache_aware(0, bad_logits, 2, 1); }, "nonfinite router logits are rejected before sorting");
    }
    const float extremes[] = {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
    auto result = manager.select_experts_cache_aware(0, extremes, 2, 2);
    require(result[0].prob == 1.0f && result[1].prob == 0.0f, "extreme finite logits produce finite normalized probabilities");
    manager.set_cache_route_epsilon(std::numeric_limits<double>::max());
    require(std::isfinite(manager.cache_route_epsilon()), "large finite explicit epsilon is supported");
}

}

int main() {
    try {
        test_exact_routing();
        test_approximate_routing();
        test_input_guards();
        std::cout << checks << "/" << checks << " MoE routing checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
