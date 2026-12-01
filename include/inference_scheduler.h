#pragma once

#include "inference_cancellation.h"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <utility>

namespace moe {

class InferenceScheduler {
public:
    struct Snapshot {
        size_t queue_capacity = 0, queued = 0, max_queued = 0;
        bool active = false;
        uint64_t admitted = 0, cancelled_waiters = 0, rejected = 0;
        double total_wait_ms = 0.0, max_wait_ms = 0.0;
    };

    class Permit {
    public:
        Permit() = default;
        Permit(const Permit&) = delete;
        Permit& operator=(const Permit&) = delete;
        Permit(Permit&& other) noexcept : scheduler_(std::exchange(other.scheduler_, nullptr)) {}
        Permit& operator=(Permit&& other) noexcept {
            if (this != &other) {
                release();
                scheduler_ = std::exchange(other.scheduler_, nullptr);
            }
            return *this;
        }
        ~Permit() { release(); }
    private:
        friend class InferenceScheduler;
        explicit Permit(InferenceScheduler* scheduler) : scheduler_(scheduler) {}
        void release() noexcept {
            if (scheduler_) std::exchange(scheduler_, nullptr)->release();
        }
        InferenceScheduler* scheduler_ = nullptr;
    };

    explicit InferenceScheduler(size_t capacity = 64) { validate_capacity(capacity); stats_.queue_capacity = capacity; }
    InferenceScheduler(const InferenceScheduler&) = delete;
    InferenceScheduler& operator=(const InferenceScheduler&) = delete;

    Permit acquire(std::stop_token cancellation = {}) {
        throw_if_cancelled(cancellation);
        std::unique_lock<std::mutex> lock(mutex_);
        throw_if_cancelled(cancellation);
        if (!stats_.active && waiters_.empty()) {
            stats_.active = true;
            ++stats_.admitted;
            return Permit(this);
        }
        if (waiters_.size() >= stats_.queue_capacity) {
            ++stats_.rejected;
            throw InferenceLimitError(503, "inference_queue_full", "The native forward queue is full. Retry after active inference makes progress.");
        }
        const auto started = std::chrono::steady_clock::now();
        const int waiter = 0;
        waiters_.push_back(&waiter);
        stats_.max_queued = std::max(stats_.max_queued, waiters_.size());
        auto remove = [&] {
            waiters_.erase(std::find(waiters_.begin(), waiters_.end(), &waiter));
            changed_.notify_all();
        };
        try {
            changed_.wait(lock, cancellation, [&] { return !stats_.active && waiters_.front() == &waiter; });
        } catch (...) {
            remove();
            throw;
        }
        if (cancellation.stop_requested()) {
            remove();
            ++stats_.cancelled_waiters;
            throw InferenceCancelled();
        }
        waiters_.pop_front();
        const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        stats_.total_wait_ms += waited;
        stats_.max_wait_ms = std::max(stats_.max_wait_ms, waited);
        stats_.active = true;
        ++stats_.admitted;
        return Permit(this);
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto result = stats_;
        result.queued = waiters_.size();
        return result;
    }

    void reconfigure(size_t capacity, const std::function<void()>& persist = {}) {
        validate_capacity(capacity);
        std::lock_guard<std::mutex> lock(mutex_);
        if (waiters_.size() > capacity)
            throw InferenceLimitError(409, "inference_queue_busy", "The queue cannot be reduced below the number of waiting native forward steps.");
        if (persist) persist();
        stats_.queue_capacity = capacity;
    }

private:
    static void validate_capacity(size_t capacity) {
        if (!capacity || capacity > 4096)
            throw InferenceLimitError(400, "invalid_parameter", "inference_queue_capacity must be an integer in [1, 4096].");
    }
    void release() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.active = false;
        changed_.notify_all();
    }
    mutable std::mutex mutex_;
    std::condition_variable_any changed_;
    std::deque<const int*> waiters_;
    Snapshot stats_;
};

}
