#pragma once

#include "kv_cache.h"
#include <chrono>
#include <mutex>
#include <stop_token>
#include <thread>

namespace moe {

class InferenceCancelled final : public InferenceLimitError {
public:
    InferenceCancelled()
        : InferenceLimitError(409, "request_cancelled", "The inference request was cancelled.") {}
};

inline void throw_if_cancelled(std::stop_token cancellation) {
    if (cancellation.stop_requested()) throw InferenceCancelled();
}

inline std::unique_lock<std::mutex> lock_for_inference(std::mutex& mutex, std::stop_token cancellation) {
    throw_if_cancelled(cancellation);
    std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
    if (!cancellation.stop_possible()) {
        lock.lock();
    } else {
        while (!lock.try_lock()) {
            throw_if_cancelled(cancellation);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    throw_if_cancelled(cancellation);
    return lock;
}

}
