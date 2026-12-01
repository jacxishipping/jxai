#pragma once

#include "common.h"
#include <functional>
#include <memory>
#include <stdexcept>

namespace moe {

struct ModelHyperparams;
constexpr uint32_t KV_BLOCK_TOKENS = 16;

class InferenceLimitError : public std::runtime_error {
public:
    InferenceLimitError(int status, const std::string& code, const std::string& message)
        : std::runtime_error(message), status(status), code(code) {}
    int status;
    std::string code;
};

struct RuntimeLimits {
    uint32_t inference_queue_capacity = 64;
    uint32_t paged_attention_blocks = 2048;
    uint32_t active_slots = 64;
    uint32_t max_context = 32768;
    uint64_t kv_cache_memory_bytes = 1024ull << 20;
    double cache_route_epsilon = 0.0;
};

class KVPageBudget {
public:
    struct Snapshot {
        uint64_t max_bytes, used_bytes;
        size_t max_blocks, used_blocks, active_leases;
    };
    KVPageBudget(size_t blocks, uint64_t bytes) : max_blocks_(blocks), max_bytes_(bytes) {}
    uint64_t acquire(size_t bytes);
    void release(size_t bytes) noexcept;
    void enter();
    void leave() noexcept;
    Snapshot snapshot() const;
    void reconfigure(const RuntimeLimits& limits, size_t releasable_blocks, uint64_t releasable_bytes,
                     const std::function<void()>& persist, const std::function<void()>& clear);
private:
    mutable std::mutex mutex_;
    size_t max_blocks_;
    uint64_t max_bytes_;
    uint64_t next_id_ = 0;
    std::atomic<size_t> used_blocks_{0}, active_leases_{0};
    std::atomic<uint64_t> used_bytes_{0};
};

struct PagedBlockStats {
    size_t total_blocks = 0, used_blocks = 0, free_blocks = 0;
    size_t block_size_tokens = KV_BLOCK_TOKENS;
    uint64_t memory_bytes = 0, block_bytes = 0, memory_budget_bytes = 0;
    uint64_t global_memory_bytes = 0;
    size_t global_used_blocks = 0, global_block_limit = 0, active_leases = 0;
};

struct KVSlotSummary {
    uint32_t slot_id = 0, seq_pos = 0, pages_allocated = 0, compactions = 0;
    size_t token_count = 0, memory_bytes = 0;
};

class KVCachePage {
public:
    KVCachePage(std::shared_ptr<KVPageBudget> budget, size_t elements);
    ~KVCachePage();
    uint16_t* data() const { return data_.get(); }
    uint64_t id() const { return id_; }
private:
    std::shared_ptr<KVPageBudget> budget_;
    size_t bytes_;
    uint64_t id_;
    std::unique_ptr<uint16_t[]> data_;
};

struct KVCacheSlot {
    uint32_t slot_id = 0, seq_pos = 0, compactions = 0;
    uint32_t reserved_tokens = 0, reservations = 0;
    std::vector<uint32_t> token_history;
    std::vector<uint64_t> page_table;
    void init(uint32_t id, const ModelHyperparams& hp, std::shared_ptr<KVPageBudget> budget = {});
    void clear();
    void compact(const ModelHyperparams& hp, uint32_t keep_recent = 128);
    void rollback(uint32_t new_seq_pos);
    void ensure_tokens(uint32_t tokens);
    void trim();
    uint32_t pages_allocated() const { return static_cast<uint32_t>(pages_.size()); }
    size_t memory_bytes() const { return pages_.size() * page_elements_ * sizeof(uint16_t); }
    uint16_t* key(uint32_t layer, uint32_t position) const {
        return pages_[position / KV_BLOCK_TOKENS]->data() +
            static_cast<size_t>(layer) * KV_BLOCK_TOKENS * kv_dim_ + (position % KV_BLOCK_TOKENS) * kv_dim_;
    }
    uint16_t* value(uint32_t layer, uint32_t position) const {
        return key(layer, position) + static_cast<size_t>(layers_) * KV_BLOCK_TOKENS * kv_dim_;
    }
private:
    uint32_t layers_ = 0, kv_dim_ = 0, capacity_ = 0;
    size_t page_elements_ = 0;
    std::shared_ptr<KVPageBudget> budget_;
    std::vector<std::unique_ptr<KVCachePage>> pages_;
};

class MoETransformerEngine;
class KVCacheLease {
public:
    KVCacheLease() = default;
    KVCacheLease(const KVCacheLease&) = delete;
    KVCacheLease& operator=(const KVCacheLease&) = delete;
    KVCacheLease(KVCacheLease&& other) noexcept;
    KVCacheLease& operator=(KVCacheLease&& other) noexcept;
    ~KVCacheLease();
private:
    friend class MoETransformerEngine;
    KVCacheLease(MoETransformerEngine* engine, uint32_t slot) : engine_(engine), slot_(slot) {}
    MoETransformerEngine* engine_ = nullptr;
    uint32_t slot_ = 0;
};

}
