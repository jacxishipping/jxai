#include "transformer.h"
#include <algorithm>
#include <limits>

namespace moe {

uint64_t KVPageBudget::acquire(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (used_blocks_.load() >= max_blocks_ || bytes > max_bytes_ - std::min(max_bytes_, used_bytes_.load()))
        throw InferenceLimitError(503, "kv_cache_exhausted", "The shared KV page or memory budget is exhausted. Clear idle slots, reduce the request budget, or raise the configured limit.");
    ++used_blocks_;
    used_bytes_ += bytes;
    return next_id_++;
}

void KVPageBudget::release(size_t bytes) noexcept {
    used_bytes_ -= bytes;
    --used_blocks_;
}

void KVPageBudget::enter() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++active_leases_;
}

void KVPageBudget::leave() noexcept { --active_leases_; }

KVPageBudget::Snapshot KVPageBudget::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {max_bytes_, used_bytes_.load(), max_blocks_, used_blocks_.load(), active_leases_.load()};
}

void KVPageBudget::reconfigure(const RuntimeLimits& limits, size_t releasable_blocks, uint64_t releasable_bytes,
                              const std::function<void()>& persist, const std::function<void()>& clear) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_leases_.load() != 0)
        throw InferenceLimitError(409, "runtime_busy", "Runtime limits cannot change while inference is active, including retired model requests.");
    const auto other_blocks = used_blocks_.load() - std::min(used_blocks_.load(), releasable_blocks);
    const auto other_bytes = used_bytes_.load() - std::min(used_bytes_.load(), releasable_bytes);
    if (other_blocks > limits.paged_attention_blocks || other_bytes > limits.kv_cache_memory_bytes)
        throw InferenceLimitError(409, "retired_model_cache_busy", "Retired model snapshots still hold KV pages. Retry after those requests finish.");
    if (persist) persist();
    clear();
    max_blocks_ = limits.paged_attention_blocks;
    max_bytes_ = limits.kv_cache_memory_bytes;
}

KVCachePage::KVCachePage(std::shared_ptr<KVPageBudget> budget, size_t elements)
    : budget_(std::move(budget)), bytes_(elements * sizeof(uint16_t)), id_(budget_->acquire(bytes_)) {
    try { data_ = std::make_unique<uint16_t[]>(elements); }
    catch (...) { budget_->release(bytes_); throw; }
}
KVCachePage::~KVCachePage() { data_.reset(); budget_->release(bytes_); }

void KVCacheSlot::init(uint32_t id, const ModelHyperparams& hp, std::shared_ptr<KVPageBudget> budget) {
    pages_.clear();
    page_table.clear();
    token_history.clear();
    slot_id = id;
    seq_pos = compactions = reserved_tokens = reservations = 0;
    layers_ = hp.n_layers;
    kv_dim_ = hp.kv_dim;
    capacity_ = hp.kv_cache_capacity;
    if (!layers_ || !kv_dim_ || !capacity_ ||
        static_cast<uint64_t>(layers_) * kv_dim_ > SIZE_MAX / (KV_BLOCK_TOKENS * 4ull))
        throw std::runtime_error("Invalid KV page dimensions");
    page_elements_ = static_cast<size_t>(layers_) * kv_dim_ * KV_BLOCK_TOKENS * 2;
    budget_ = budget ? std::move(budget) : std::make_shared<KVPageBudget>(2048, 1024ull << 20);
}

void KVCacheSlot::ensure_tokens(uint32_t tokens) {
    if (tokens > capacity_) throw InferenceLimitError(400, "context_length_exceeded", "The requested KV context exceeds the model capacity.");
    const size_t needed = (static_cast<size_t>(tokens) + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS;
    const size_t original = pages_.size();
    try {
        pages_.reserve(needed);
        page_table.reserve(needed);
        while (pages_.size() < needed) {
            auto page = std::make_unique<KVCachePage>(budget_, page_elements_);
            page_table.push_back(page->id());
            pages_.push_back(std::move(page));
        }
    } catch (...) {
        pages_.resize(original);
        page_table.resize(original);
        throw;
    }
}

void KVCacheSlot::trim() {
    const size_t needed = (static_cast<size_t>(std::max(seq_pos, reserved_tokens)) + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS;
    if (pages_.size() > needed) { pages_.resize(needed); page_table.resize(needed); }
}

void KVCacheSlot::clear() {
    seq_pos = 0;
    token_history.clear();
    trim();
}

void KVCacheSlot::rollback(uint32_t position) {
    seq_pos = std::min(seq_pos, position);
    if (token_history.size() > position) token_history.resize(position);
    trim();
}

void KVCacheSlot::compact(const ModelHyperparams& hp, uint32_t keep_recent) {
    const uint32_t sink = 4;
    if (seq_pos <= sink) return;
    keep_recent = std::min(keep_recent, seq_pos - sink);
    if (seq_pos <= sink + keep_recent) return;
    const uint32_t source = seq_pos - keep_recent;
    for (uint32_t layer = 0; layer < hp.n_layers; ++layer) {
        for (uint32_t token = 0; token < keep_recent; ++token) {
            std::memmove(key(layer, sink + token), key(layer, source + token), kv_dim_ * sizeof(uint16_t));
            std::memmove(value(layer, sink + token), value(layer, source + token), kv_dim_ * sizeof(uint16_t));
        }
    }
    seq_pos = sink + keep_recent;
    if (token_history.size() > seq_pos)
        token_history.erase(token_history.begin() + sink, token_history.end() - keep_recent);
    ++compactions;
    trim();
}

KVCacheLease::KVCacheLease(KVCacheLease&& other) noexcept : engine_(other.engine_), slot_(other.slot_) { other.engine_ = nullptr; }
KVCacheLease& KVCacheLease::operator=(KVCacheLease&& other) noexcept {
    if (this != &other) {
        if (engine_) engine_->release_cache_lease(slot_);
        engine_ = other.engine_; slot_ = other.slot_; other.engine_ = nullptr;
    }
    return *this;
}
KVCacheLease::~KVCacheLease() { if (engine_) engine_->release_cache_lease(slot_); }


uint32_t MoETransformerEngine::context_limit_locked() const {
    return std::min(runtime_limits_.max_context, hp_.kv_cache_capacity);
}

RuntimeLimits MoETransformerEngine::runtime_limits(std::stop_token cancellation) const {
    auto lock = lock_for_inference(engine_mtx_, cancellation);
    auto result = runtime_limits_;
    result.inference_queue_capacity = static_cast<uint32_t>(inference_scheduler_->snapshot().queue_capacity);
    result.max_context = context_limit_locked();
    return result;
}

RuntimeLimits MoETransformerEngine::configured_runtime_limits() const {
    std::lock_guard<std::mutex> lock(engine_mtx_);
    auto result = runtime_limits_;
    result.inference_queue_capacity = static_cast<uint32_t>(inference_scheduler_->snapshot().queue_capacity);
    return result;
}

void MoETransformerEngine::configure_runtime(const RuntimeLimits& limits, const std::function<void()>& persist) {
    std::lock_guard<std::mutex> lock(engine_mtx_);
    if (!std::isfinite(limits.cache_route_epsilon) || limits.cache_route_epsilon < 0.0)
        throw InferenceLimitError(400, "invalid_parameter", "cache_route_epsilon must be finite and nonnegative; nonzero values enable approximate MoE routing.");
    const uint64_t safe_bytes = hw_.total_ram_bytes ? hw_.total_ram_bytes / 2 : 1024ull << 20;
    if (limits.active_slots < 1 || limits.active_slots > 64 || limits.paged_attention_blocks < 1 ||
        limits.paged_attention_blocks > 65536 || limits.max_context < 256 || limits.max_context > 262144 ||
        limits.kv_cache_memory_bytes < (1ull << 20) || limits.kv_cache_memory_bytes > safe_bytes)
        throw InferenceLimitError(400, "invalid_parameter", "Invalid runtime limits. KV memory must be at least 1 MiB and at most half physical RAM.");
    const bool cache_unchanged = limits.active_slots == runtime_limits_.active_slots && limits.max_context == runtime_limits_.max_context &&
        limits.paged_attention_blocks == runtime_limits_.paged_attention_blocks &&
        limits.kv_cache_memory_bytes == runtime_limits_.kv_cache_memory_bytes &&
        limits.cache_route_epsilon == runtime_limits_.cache_route_epsilon;
    if (cache_unchanged) {
        inference_scheduler_->reconfigure(limits.inference_queue_capacity, persist);
        runtime_limits_ = limits;
        return;
    }
    size_t blocks = 0;
    uint64_t bytes = 0;
    for (const auto& entry : kv_slots_) { blocks += entry.second.pages_allocated(); bytes += entry.second.memory_bytes(); }
    const bool routing_changed = limits.cache_route_epsilon != runtime_limits_.cache_route_epsilon;
    inference_scheduler_->reconfigure(limits.inference_queue_capacity, [&] {
        kv_budget_->reconfigure(limits, blocks, bytes, persist, [&] {
            kv_slots_.clear();
            tier_mgr_.set_cache_route_epsilon(limits.cache_route_epsilon);
        });
    });
    runtime_limits_ = limits;
    if (routing_changed && limits.cache_route_epsilon > 0.0)
        std::cerr << "[ROUTING] Approximate cache-aware MoE routing enabled (epsilon=" << limits.cache_route_epsilon
                  << "). Expert identities and outputs may differ from exact top-k.\n";
}

void MoETransformerEngine::inherit_runtime(MoETransformerEngine& previous) {
    std::scoped_lock lock(engine_mtx_, previous.engine_mtx_);
    kv_slots_.clear();
    runtime_limits_ = previous.runtime_limits_;
    tier_mgr_.set_cache_route_epsilon(runtime_limits_.cache_route_epsilon);
    kv_budget_ = previous.kv_budget_;
    inference_scheduler_ = previous.inference_scheduler_;
    get_or_create_slot(0);
}

std::vector<uint32_t> MoETransformerEngine::encode_generation_prompt(const std::string& prompt) const {
    const auto formatted = wrap_raw_prompt_for_chat(prompt, hp_.arch, tokenizer_.chat_template(), tokenizer_);
    bool add_bos = should_add_bos(hp_.arch, tokenizer_);
    if (add_bos && tokenizer_.bos_id() < tokenizer_.vocab_size()) {
        const auto& bos = tokenizer_.vocab()[tokenizer_.bos_id()];
        if (!bos.empty() && formatted.rfind(bos, 0) == 0) add_bos = false;
    }
    auto tokens = tokenizer_.encode(formatted, add_bos);
    if (tokens.empty()) tokens.push_back(tokenizer_.bos_id());
    return tokens;
}

KVCacheLease MoETransformerEngine::reserve_generation(const std::string& prompt, uint32_t tokens, uint32_t slot,
                                                      bool compaction, bool continuation, std::stop_token cancellation) {
    throw_if_cancelled(cancellation);
    const auto encoded = encode_generation_prompt(prompt);
    uint64_t needed = encoded.size() + static_cast<uint64_t>(tokens);
    uint32_t limit;
    {
        auto lock = lock_for_inference(engine_mtx_, cancellation);
        limit = context_limit_locked();
        const auto existing = kv_slots_.find(slot);
        if (continuation && existing != kv_slots_.end() && existing->second.seq_pos != 0)
            needed = static_cast<uint64_t>(existing->second.seq_pos) + tokens;
        else if (encoded.size() > limit)
            throw InferenceLimitError(400, "context_length_exceeded", "The prompt exceeds the effective context limit.");
    }
    if (needed > limit && !compaction)
        throw InferenceLimitError(400, "context_length_exceeded", "Prompt plus output budget exceeds the effective context limit; reduce the request or enable context compaction.");
    return reserve_cache(slot, static_cast<uint32_t>(std::min<uint64_t>(needed, limit)), cancellation);
}

KVCacheLease MoETransformerEngine::reserve_cache(uint32_t slot_id, uint32_t tokens, std::stop_token cancellation) {
    auto lock = lock_for_inference(engine_mtx_, cancellation);
    if (!loaded_) throw InferenceLimitError(503, "model_not_loaded", "No native model is loaded.");
    if (slot_id < 64 && slot_id >= runtime_limits_.active_slots)
        throw InferenceLimitError(400, "slot_limit_exceeded", "cache_slot must be below the configured active_slots limit.");
    if (slot_id >= 64 && slot_id != 8888 && slot_id != 9998 && slot_id != 9999)
        throw InferenceLimitError(400, "invalid_parameter", "Invalid KV cache slot.");
    if (tokens > context_limit_locked())
        throw InferenceLimitError(400, "context_length_exceeded", "The input exceeds the effective context limit.");
    auto& slot = get_or_create_slot(slot_id);
    kv_budget_->enter();
    try { slot.ensure_tokens(std::max(tokens, slot.seq_pos)); }
    catch (...) { kv_budget_->leave(); throw; }
    ++slot.reservations;
    slot.reserved_tokens = std::max(slot.reserved_tokens, tokens);
    return KVCacheLease(this, slot_id);
}

void MoETransformerEngine::release_cache_lease(uint32_t slot_id) noexcept {
    std::lock_guard<std::mutex> lock(engine_mtx_);
    auto found = kv_slots_.find(slot_id);
    if (found != kv_slots_.end() && found->second.reservations != 0) {
        if (--found->second.reservations == 0) {
            found->second.reserved_tokens = 0;
            if (slot_id >= 64) found->second.clear();
            found->second.trim();
        }
        kv_budget_->leave();
    }
}

}
