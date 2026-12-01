#pragma once

#include "common.h"
#include "tier.h"
#include <future>
#include <memory>
#include <stop_token>
#ifdef MOE_IO_TESTING
#include <functional>
#endif

namespace moe {

struct ExpertDiskSlice {
    uint64_t gate_offset = 0, gate_bytes = 0;
    uint64_t up_offset = 0, up_bytes = 0;
    uint64_t down_offset = 0, down_bytes = 0;
    const void* gate_mapped_ptr = nullptr;
    const void* up_mapped_ptr = nullptr;
    const void* down_mapped_ptr = nullptr;
};

enum class IOReadStatus { Success, NotInitialized, InvalidRange, Cancelled, Timeout, QueueFull, ReadError };

struct StreamedExpertWeights {
    uint32_t layer = 0, expert = 0;
    std::vector<uint8_t> gate, up, down;
    double io_ms = 0.0;
    bool ok = false;
    IOReadStatus status = IOReadStatus::NotInitialized;
};

struct DriveStripeInfo {
    std::string path;
    uint64_t size_bytes = 0;
    double bandwidth_mb_s = 0.0;
    uint32_t weight_ratio = 1;
    std::string sha256;
    bool content_verified = false;
#ifdef _WIN32
    HANDLE overlapped_handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

struct MirrorRejection { std::string path, reason; };

struct PilotIOOptions {
    uint32_t read_timeout_ms = 10000;
    uint32_t prefetch_workers = 2;
    size_t prefetch_queue_depth = 32;
};

struct PilotIOStats {
    uint64_t bytes_streamed = 0, successful_reads = 0, failed_reads = 0;
    uint64_t timed_out_reads = 0, cancelled_reads = 0, prefetch_rejected = 0;
    size_t active_reads = 0, pending_reads = 0, queued_prefetch = 0, active_prefetch = 0;
    size_t prefetch_workers = 0, prefetch_queue_capacity = 0;
    size_t verified_mirrors = 0, rejected_mirrors = 0;
};

#ifdef MOE_IO_TESTING
struct PilotIOTestHooks {
    std::function<void()> before_completion;
    std::function<void()> on_cancel;
};
#endif

class PilotIOEngine {
public:
    PilotIOEngine() = default;
    ~PilotIOEngine();
    PilotIOEngine(const PilotIOEngine&) = delete;
    PilotIOEngine& operator=(const PilotIOEngine&) = delete;

    bool init(const std::vector<std::string>& model_paths, std::string& err_msg,
              const PilotIOOptions& options = {});
    void shutdown();
    bool read_at_offset(uint64_t offset, uint8_t* dst, size_t size, uint32_t stripe_hint = 0,
                        std::stop_token cancellation = {});
    StreamedExpertWeights read_expert_sync(uint32_t layer, uint32_t expert,
                                          const ExpertDiskSlice& slice, std::stop_token cancellation = {});
    std::future<StreamedExpertWeights> prefetch_expert_async(uint32_t layer, uint32_t expert,
                                                          const ExpertDiskSlice& slice, std::stop_token cancellation = {});
    std::vector<DriveStripeInfo> drives() const;
    PilotIOStats stats() const;
    std::vector<MirrorRejection> mirror_rejections() const;
    std::string primary_sha256() const;
    uint64_t total_bytes_streamed() const { return stats().bytes_streamed; }
    uint64_t total_io_ops() const { return stats().successful_reads; }
    bool bypass_io_supported() const { return false; }
    bool direct_dma_active() const { return false; }
#ifdef MOE_IO_TESTING
    void set_test_hooks(std::shared_ptr<PilotIOTestHooks> hooks);
#endif
private:
    struct State;
    std::atomic<std::shared_ptr<State>> state_;
    std::mutex lifecycle_mutex_;
};

}
