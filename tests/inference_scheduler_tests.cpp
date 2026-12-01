#include "inference_scheduler.h"
#include <future>
#include <iostream>
#include <numeric>
#include <thread>

namespace {
using namespace moe;
using namespace std::chrono_literals;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Action> void expect_error(int status, const std::string& code, Action action) {
    bool caught = false;
    try { action(); }
    catch (const InferenceLimitError& error) { caught = error.status == status && error.code == code; }
    require(caught, "Missing expected error: " + code);
}

template<class Predicate> void await(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!predicate()) {
        require(std::chrono::steady_clock::now() < deadline, "Scheduler condition timed out");
        std::this_thread::sleep_for(1ms);
    }
}

struct Worker {
    std::future<void> result;
    std::jthread thread;
    template<class Action> explicit Worker(Action action) {
        std::promise<void> promise;
        result = promise.get_future();
        thread = std::jthread([action = std::move(action), promise = std::move(promise)](std::stop_token token) mutable {
            try { action(token); promise.set_value(); }
            catch (...) { promise.set_exception(std::current_exception()); }
        });
    }
    void get() {
        require(result.wait_for(10s) == std::future_status::ready, "Scheduler worker timed out");
        thread.join();
        result.get();
    }
};

void require_idle(const InferenceScheduler& scheduler) {
    const auto stats = scheduler.snapshot();
    require(!stats.active && !stats.queued, "Scheduler permit or waiter leaked");
}
}

int main() {
    size_t passed = 0;
    try {
        auto test = [&](const std::string& name, auto action) { action(); ++passed; std::cout << "PASS " << name << '\n'; };
        test("permit ownership survives move and self-move", [] {
            InferenceScheduler scheduler;
            {
                auto first = scheduler.acquire();
                auto moved = std::move(first);
                moved = std::move(moved);
                InferenceScheduler::Permit last;
                last = std::move(moved);
                require(scheduler.snapshot().active && scheduler.snapshot().admitted == 1, "Move released an active permit");
            }
            require_idle(scheduler);
        });
        test("queued forward steps are served in FIFO order", [] {
            InferenceScheduler scheduler;
            auto held = scheduler.acquire();
            std::vector<int> order;
            std::vector<std::unique_ptr<Worker>> workers;
            for (int index = 0; index < 16; ++index) {
                workers.push_back(std::make_unique<Worker>([&, index](std::stop_token token) {
                    auto permit = scheduler.acquire(token);
                    order.push_back(index);
                }));
                await([&] { return scheduler.snapshot().queued == workers.size(); });
            }
            held = {};
            for (auto& worker : workers) worker->get();
            std::vector<int> expected(16);
            std::iota(expected.begin(), expected.end(), 0);
            require(order == expected, "A new forward step bypassed an older queued step");
            const auto stats = scheduler.snapshot();
            require(stats.admitted == 17 && stats.max_queued == 16 && stats.total_wait_ms >= stats.max_wait_ms && stats.max_wait_ms > 0, "FIFO accounting is inconsistent");
            require_idle(scheduler);
        });
        for (int cancelled = 0; cancelled < 3; ++cancelled) {
            test("independent cancellation removes waiter " + std::to_string(cancelled), [=] {
                InferenceScheduler scheduler;
                auto held = scheduler.acquire();
                std::vector<int> order;
                std::vector<std::unique_ptr<Worker>> workers;
                for (int index = 0; index < 3; ++index) {
                    workers.push_back(std::make_unique<Worker>([&, index](std::stop_token token) {
                        auto permit = scheduler.acquire(token);
                        order.push_back(index);
                    }));
                    await([&] { return scheduler.snapshot().queued == workers.size(); });
                }
                workers[cancelled]->thread.request_stop();
                expect_error(409, "request_cancelled", [&] { workers[cancelled]->get(); });
                require(scheduler.snapshot().active && scheduler.snapshot().queued == 2, "Waiter cancellation disturbed active work");
                held = {};
                for (int index = 0; index < 3; ++index) if (index != cancelled) workers[index]->get();
                std::vector<int> expected;
                for (int index = 0; index < 3; ++index) if (index != cancelled) expected.push_back(index);
                require(order == expected && scheduler.snapshot().cancelled_waiters == 1, "Cancellation corrupted queue order or accounting");
                require_idle(scheduler);
            });
        }
        test("queue saturation is typed backpressure with cancellation priority", [] {
            InferenceScheduler scheduler(1);
            auto held = scheduler.acquire();
            Worker waiting([&](std::stop_token token) { auto permit = scheduler.acquire(token); });
            await([&] { return scheduler.snapshot().queued == 1; });
            expect_error(503, "inference_queue_full", [&] { scheduler.acquire(); });
            std::stop_source cancelled;
            cancelled.request_stop();
            expect_error(409, "request_cancelled", [&] { scheduler.acquire(cancelled.get_token()); });
            require(scheduler.snapshot().rejected == 1, "Cancellation counted as saturation");
            held = {};
            waiting.get();
            require_idle(scheduler);
        });
        test("invalid capacity and failed persistence are transactional", [] {
            expect_error(400, "invalid_parameter", [] { InferenceScheduler invalid(0); });
            expect_error(400, "invalid_parameter", [] { InferenceScheduler invalid(4097); });
            InferenceScheduler scheduler(4);
            bool persisted = false;
            expect_error(400, "invalid_parameter", [&] { scheduler.reconfigure(0, [&] { persisted = true; }); });
            expect_error(400, "invalid_parameter", [&] { scheduler.reconfigure(4097, [&] { persisted = true; }); });
            bool failed = false;
            try { scheduler.reconfigure(2, [] { throw std::runtime_error("write failed"); }); }
            catch (const std::runtime_error&) { failed = true; }
            require(failed && !persisted && scheduler.snapshot().queue_capacity == 4, "Failed update changed the queue");
            scheduler.reconfigure(2, [&] { persisted = true; });
            require(persisted && scheduler.snapshot().queue_capacity == 2, "Successful persistence was not applied");
        });
        test("shrinking below live waiters fails without persisting", [] {
            InferenceScheduler scheduler(4);
            auto held = scheduler.acquire();
            Worker first([&](std::stop_token token) { auto permit = scheduler.acquire(token); });
            Worker second([&](std::stop_token token) { auto permit = scheduler.acquire(token); });
            await([&] { return scheduler.snapshot().queued == 2; });
            bool persisted = false;
            expect_error(409, "inference_queue_busy", [&] { scheduler.reconfigure(1, [&] { persisted = true; }); });
            require(!persisted && scheduler.snapshot().queue_capacity == 4, "Busy update was not transactional");
            scheduler.reconfigure(2);
            held = {};
            first.get(); second.get();
            require_idle(scheduler);
        });
        test("exception unwinding returns the permit", [] {
            InferenceScheduler scheduler;
            try { auto permit = scheduler.acquire(); throw std::runtime_error("forward failed"); }
            catch (const std::runtime_error&) {}
            require_idle(scheduler);
            { auto recovered = scheduler.acquire(); }
            require(scheduler.snapshot().admitted == 2, "Forward failure poisoned subsequent admission");
        });
        test("parallel contention never admits concurrent forwards", [] {
            InferenceScheduler scheduler(16);
            std::atomic<int> active{0};
            size_t completed = 0;
            std::vector<std::unique_ptr<Worker>> workers;
            for (int index = 0; index < 8; ++index) workers.push_back(std::make_unique<Worker>([&](std::stop_token token) {
                for (int iteration = 0; iteration < 250; ++iteration) {
                    auto permit = scheduler.acquire(token);
                    require(active.fetch_add(1) == 0, "Concurrent native forwards were admitted");
                    ++completed;
                    require(active.fetch_sub(1) == 1, "Active admission accounting was corrupted");
                }
            }));
            for (auto& worker : workers) worker->get();
            require(completed == 2000 && scheduler.snapshot().admitted == 2000, "Contention lost or duplicated a forward");
            require_idle(scheduler);
        });
        test("cancellation racing permit release cannot strand a waiter", [] {
            for (int iteration = 0; iteration < 200; ++iteration) {
                InferenceScheduler scheduler;
                auto held = scheduler.acquire();
                Worker waiting([&](std::stop_token token) { auto permit = scheduler.acquire(token); });
                await([&] { return scheduler.snapshot().queued == 1; });
                if (iteration % 2) { held = {}; waiting.thread.request_stop(); }
                else { waiting.thread.request_stop(); held = {}; }
                try { waiting.get(); }
                catch (const InferenceCancelled&) {}
                require_idle(scheduler);
                const auto stats = scheduler.snapshot();
                require(stats.admitted + stats.cancelled_waiters == 2, "Cancellation race lost its terminal outcome");
            }
        });
        std::cout << "All " << passed << " inference scheduler cases passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
