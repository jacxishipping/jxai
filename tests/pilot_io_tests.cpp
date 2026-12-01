#include "pilot_io.h"
#include "file_utils.h"
#include "sha256.h"
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <winioctl.h>
#endif

using namespace moe;
using namespace std::chrono_literals;

void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

struct Fixture {
    std::filesystem::path directory, primary, mirror;
    std::vector<uint8_t> contents;
    Fixture() {
        directory = std::filesystem::temp_directory_path() / ("jxai-pilot-" + std::to_string(now_us()));
        std::filesystem::create_directory(directory);
        primary = directory / "primary.bin"; mirror = directory / "mirror.bin";
        contents.resize(2 * 1024 * 1024);
        for (size_t index = 0; index < contents.size(); ++index)
            contents[index] = static_cast<uint8_t>(index * 17 + (index >> 8));
        std::ofstream output(primary, std::ios::binary);
        output.write(reinterpret_cast<const char*>(contents.data()), contents.size()); output.close();
        require(static_cast<bool>(output), "Could not create test fixture");
        std::filesystem::copy_file(primary, mirror);
    }
    ~Fixture() {
        std::error_code ignored;
        if (directory.parent_path() == std::filesystem::temp_directory_path() &&
            directory.filename().string().starts_with("jxai-pilot-")) std::filesystem::remove_all(directory, ignored);
    }
    ExpertDiskSlice slice() const {
        ExpertDiskSlice value;
        value.gate_offset = 137; value.gate_bytes = 4096;
        value.up_offset = 8193; value.up_bytes = 2048;
        value.down_offset = 14000; value.down_bytes = 3072;
        return value;
    }
    bool matches(const std::vector<uint8_t>& value, size_t offset) const {
        return offset <= contents.size() && value.size() <= contents.size() - offset &&
            std::equal(value.begin(), value.end(), contents.begin() + offset);
    }
};

void initialize(PilotIOEngine& engine, const Fixture& fixture, const PilotIOOptions& options = {}) {
    std::string error;
    require(engine.init({path_utf8(fixture.primary)}, error, options), "I/O init failed: " + error);
}

#ifdef _WIN32
struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    size_t entries = 0, cancellations = 0;
    bool released = false;
    void enter() {
        std::unique_lock<std::mutex> lock(mutex);
        ++entries; changed.notify_all();
        changed.wait(lock, [&] { return released; });
    }
    void cancelled() { std::lock_guard<std::mutex> lock(mutex); ++cancellations; changed.notify_all(); }
    void await(bool cancellation = false) {
        std::unique_lock<std::mutex> lock(mutex);
        require(changed.wait_for(lock, 3s, [&] { return cancellation ? cancellations > 0 : entries > 0; }),
                cancellation ? "No cancellation request observed" : "No completion reached the gate");
    }
    void release() { std::lock_guard<std::mutex> lock(mutex); released = true; changed.notify_all(); }
};

template<class Value> struct Task {
    std::future<Value> result;
    std::thread worker;
    std::shared_ptr<Gate> gate;
    template<class Action> Task(std::shared_ptr<Gate> selected, Action action) : gate(std::move(selected)) {
        std::packaged_task<Value()> job(std::move(action)); result = job.get_future(); worker = std::thread(std::move(job));
    }
    ~Task() { gate->release(); if (worker.joinable()) worker.join(); }
};

std::shared_ptr<Gate> gate_completions(PilotIOEngine& engine) {
    auto gate = std::make_shared<Gate>();
    auto hooks = std::make_shared<PilotIOTestHooks>();
    hooks->before_completion = [gate] { gate->enter(); };
    hooks->on_cancel = [gate] { gate->cancelled(); };
    engine.set_test_hooks(hooks);
    return gate;
}
#endif

int main() {
#ifdef _WIN32
    SetEnvironmentVariableA("MODEL_MIRROR", nullptr);
#else
    unsetenv("MODEL_MIRROR");
#endif
    Fixture fixture;
    size_t passed = 0;
    auto test = [&](const std::string& name, const std::function<void()>& action) {
        action(); ++passed; std::cout << "PASS " << name << "\n";
    };
    try {
        test("uninitialized, zero-length, range and cancellation guards", [&] {
            PilotIOEngine engine;
            std::vector<uint8_t> buffer(256);
            require(!engine.read_at_offset(0, buffer.data(), buffer.size()), "Uninitialized read succeeded");
            require(engine.read_at_offset(0, nullptr, 0), "Zero-length read failed");
            initialize(engine, fixture);
            require(!engine.read_at_offset(0, nullptr, 1), "Null destination succeeded");
            require(!engine.read_at_offset(std::numeric_limits<uint64_t>::max(), buffer.data(), 16), "Overflowing offset succeeded");
            require(!engine.read_at_offset(fixture.contents.size() - 1, buffer.data(), 2), "EOF range succeeded");
            std::stop_source cancellation; cancellation.request_stop();
            require(!engine.read_at_offset(0, buffer.data(), buffer.size(), 0, cancellation.get_token()), "Pre-cancelled read succeeded");
            auto invalid = fixture.slice(); invalid.gate_bytes = std::numeric_limits<uint64_t>::max();
            auto result = engine.read_expert_sync(1, 2, invalid);
            require(!result.ok && result.status == IOReadStatus::InvalidRange && result.gate.empty(), "Invalid slice allocated weights");
        });
        test("concurrent exact-offset IOCP/pread completions stay isolated", [&] {
            PilotIOEngine engine; initialize(engine, fixture);
            std::atomic<bool> correct{true}; std::vector<std::thread> callers;
            for (size_t caller = 0; caller < 8; ++caller) callers.emplace_back([&, caller] {
                std::vector<uint8_t> buffer(1024);
                for (size_t iteration = 0; iteration < 100; ++iteration) {
                    const auto offset = (caller * 4099 + iteration * 127) % (fixture.contents.size() - buffer.size());
                    if (!engine.read_at_offset(offset, buffer.data(), buffer.size()) || !fixture.matches(buffer, offset)) correct = false;
                }
            });
            for (auto& caller : callers) caller.join();
            require(correct.load(), "Concurrent completions returned wrong bytes");
            const auto stats = engine.stats();
            require(stats.successful_reads == 800 && stats.bytes_streamed == 800 * 1024 && !stats.active_reads && !stats.pending_reads,
                    "Concurrent I/O accounting or pending ownership is incorrect");
        });
        test("64-bit offsets read a sparse file beyond four GiB", [&] {
            const auto path = fixture.directory / "large-offset.bin";
#ifdef _WIN32
            HANDLE file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                      nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            require(file != INVALID_HANDLE_VALUE, "Cannot create sparse large-offset fixture");
            DWORD returned = 0;
            const bool sparse = DeviceIoControl(file, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr) != FALSE;
            CloseHandle(file);
            require(sparse, "Temporary filesystem does not support sparse-file verification");
#else
            std::ofstream create(path, std::ios::binary); create.close();
#endif
            constexpr uint64_t offset = (1ull << 32) + 137;
            std::vector<uint8_t> expected(1536);
            for (size_t index = 0; index < expected.size(); ++index) expected[index] = static_cast<uint8_t>(index * 37 + 11);
            std::fstream output(path, std::ios::binary | std::ios::in | std::ios::out);
            output.seekp(static_cast<std::streamoff>(offset));
            output.write(reinterpret_cast<const char*>(expected.data()), expected.size()); output.close();
            require(static_cast<bool>(output), "Could not populate the sparse-file offset");
            PilotIOEngine engine; std::string error;
            require(engine.init({path_utf8(path)}, error), error);
            std::vector<uint8_t> actual(expected.size());
            require(engine.read_at_offset(offset, actual.data(), actual.size()) && actual == expected,
                    "Read lost the high 32 bits of the file offset");
            require(engine.drives()[0].size_bytes == offset + expected.size(), "Large file size was narrowed");
        });
        test("shared SHA-256 and strict UTF-8 path contracts", [&] {
            Sha256 empty;
            require(empty.finish_hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "Empty SHA-256 mismatch");
            Sha256 split;
            const uint8_t input[] = {'a', 'b', 'c'};
            split.update(input, 1); split.update(input + 1, 2);
            require(split.finish_hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "Incremental SHA-256 mismatch");
            bool rejected = false;
            try { (void)utf8_path(std::string("\xc0\xaf", 2)); } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "Overlong UTF-8 path accepted");
            rejected = false;
            try { (void)utf8_path(std::string("safe\0hidden", 11)); } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "Embedded NUL path accepted");
        });
        test("mirrors require full-file equality, including middle bytes", [&] {
            Fixture modified;
            auto bad = modified.directory / "corrupt.bin";
            auto short_file = modified.directory / "short.bin";
            std::filesystem::copy_file(modified.primary, bad);
            std::filesystem::copy_file(modified.primary, short_file);
            std::fstream output(bad, std::ios::binary | std::ios::in | std::ios::out);
            output.seekp(modified.contents.size() / 2);
            const char changed = static_cast<char>(modified.contents[modified.contents.size() / 2] ^ 0xff);
            output.write(&changed, 1); output.close();
            std::filesystem::resize_file(short_file, 100);
            PilotIOEngine engine; std::string error;
            require(engine.init({path_utf8(modified.primary), path_utf8(bad), path_utf8(short_file), path_utf8(modified.mirror)}, error), error);
            auto drives = engine.drives(); auto rejects = engine.mirror_rejections();
            require(drives.size() == 2 && rejects.size() == 2, "Corrupt mirrors entered the stripe schedule");
            require(rejects[0].reason == "sha256_mismatch" && rejects[1].reason == "size_mismatch", "Mirror rejection reasons are incorrect");
            require(drives[1].content_verified && drives[0].sha256.size() == 64 && drives[0].sha256 == drives[1].sha256,
                    "Accepted mirror lacks same-handle identity proof");
            require(engine.stats().verified_mirrors == 1 && engine.stats().rejected_mirrors == 2, "Mirror accounting mismatch");
            std::vector<uint8_t> actual(512);
            for (uint32_t hint = 0; hint < 64; ++hint)
                require(engine.read_at_offset(700, actual.data(), actual.size(), hint) && modified.matches(actual, 700), "Rejected mirror poisoned a stripe");
        });
        test("Unicode mirrors from the wide environment preserve exact paths", [&] {
            auto directory = fixture.directory / utf8_path(std::string("\xe6\xa8\xa1\xe5\x9e\x8b-\xf0\x9f\x9a\x80"));
            std::filesystem::create_directory(directory);
            auto primary = directory / utf8_path(std::string("\xe6\x9d\x83\xe9\x87\x8d.bin"));
            auto mirror = directory / utf8_path(std::string("copie-\xc3\xa9.bin"));
            std::filesystem::copy_file(fixture.primary, primary); std::filesystem::copy_file(fixture.primary, mirror);
            const auto encoded = path_utf8(mirror);
#ifdef _WIN32
            require(SetEnvironmentVariableW(L"MODEL_MIRROR", utf8_to_wide(encoded).c_str()), "Cannot set wide mirror environment");
#else
            setenv("MODEL_MIRROR", encoded.c_str(), 1);
#endif
            PilotIOEngine engine; std::string error;
            const bool initialized = engine.init({path_utf8(primary)}, error);
#ifdef _WIN32
            SetEnvironmentVariableW(L"MODEL_MIRROR", nullptr);
#else
            unsetenv("MODEL_MIRROR");
#endif
            require(initialized, error);
            require(engine.drives().size() == 2 && engine.drives()[1].path == encoded && engine.drives()[1].content_verified,
                    "Unicode primary/mirror path was narrowed");
        });
        test("mirror count is bounded before opening handles", [&] {
            PilotIOEngine engine; std::string error; std::vector<std::string> paths(18, path_utf8(fixture.primary));
            require(!engine.init(paths, error) && !error.empty(), "Unbounded mirror count accepted");
        });
        test("sync and bounded-prefetch expert payloads match", [&] {
            PilotIOEngine engine; initialize(engine, fixture);
            auto result = engine.prefetch_expert_async(7, 3, fixture.slice()).get();
            require(result.ok && result.status == IOReadStatus::Success && result.layer == 7 && result.expert == 3,
                    "Prefetch metadata/status mismatch");
            require(fixture.matches(result.gate, 137) && fixture.matches(result.up, 8193) && fixture.matches(result.down, 14000),
                    "Prefetched matrix payload mismatch");
        });
        test("Windows write locking and POSIX short-read rejection preserve weights", [&] {
            Fixture shortened;
            PilotIOEngine engine; initialize(engine, shortened);
            std::error_code change_error;
            std::filesystem::resize_file(shortened.primary, 64, change_error);
            auto result = engine.read_expert_sync(0, 0, shortened.slice());
#ifdef _WIN32
            require(static_cast<bool>(change_error), "Active model file unexpectedly allowed truncation");
            require(result.ok && shortened.matches(result.gate, 137), "Write protection did not preserve weights");
#else
            require(!change_error && !result.ok && result.status == IOReadStatus::ReadError, "Truncated file yielded successful weights");
#endif
            std::vector<uint8_t> buffer(32);
            require(engine.read_at_offset(0, buffer.data(), buffer.size()) && shortened.matches(buffer, 0), "Failed read poisoned later completion");
        });
        test("mirror association handles missing entries and independent probes", [&] {
            PilotIOEngine engine; std::string error;
            require(engine.init({path_utf8(fixture.primary), path_utf8(fixture.directory / "missing.bin"), path_utf8(fixture.mirror)}, error), error);
            const auto drives = engine.drives(); require(drives.size() == 2, "Missing mirror changed drive association");
            for (const auto& drive : drives) require(drive.size_bytes == fixture.contents.size() && drive.bandwidth_mb_s > 0, "Drive probe did not read that drive");
            std::vector<uint8_t> buffer(1000);
            for (uint32_t hint = 0; hint < 64; ++hint)
                require(engine.read_at_offset(hint * 37, buffer.data(), buffer.size(), hint) && fixture.matches(buffer, hint * 37), "Mirror completion identity mismatch");
        });
        test("pending futures survive owner destruction without broken promises", [&] {
            std::vector<std::future<StreamedExpertWeights>> pending;
            {
                PilotIOEngine engine; PilotIOOptions options; options.prefetch_workers = 1; options.prefetch_queue_depth = 4;
                initialize(engine, fixture, options);
                for (uint32_t expert = 0; expert < 64; ++expert) pending.push_back(engine.prefetch_expert_async(1, expert, fixture.slice()));
            }
            for (auto& future : pending) {
                require(future.wait_for(1s) == std::future_status::ready, "Owner destruction left a pending future");
                const auto result = future.get();
                require(result.ok || result.status == IOReadStatus::Cancelled || result.status == IOReadStatus::QueueFull,
                        "Prefetch future has an invalid terminal status");
            }
        });
        test("read callers stay safe across concurrent lifecycle changes", [&] {
            PilotIOEngine engine; initialize(engine, fixture);
            std::atomic<bool> correct{true}; std::atomic<size_t> successes{0};
            std::vector<std::jthread> callers;
            for (size_t caller = 0; caller < 4; ++caller) callers.emplace_back([&, caller](std::stop_token stop) {
                std::vector<uint8_t> buffer(512);
                while (!stop.stop_requested()) {
                    const auto offset = caller * 919;
                    if (engine.read_at_offset(offset, buffer.data(), buffer.size())) {
                        ++successes;
                        if (!fixture.matches(buffer, offset)) correct = false;
                    }
                    std::this_thread::yield();
                }
            });
            const auto deadline = std::chrono::steady_clock::now() + 2s;
            while (successes.load() < 10 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
            for (int iteration = 0; iteration < 20; ++iteration) {
                engine.shutdown(); initialize(engine, fixture);
            }
            for (auto& caller : callers) caller.request_stop();
            for (auto& caller : callers) caller.join();
            require(correct.load() && successes.load() > 0, "Concurrent reinitialization corrupted reads");
        });
        test("reinitialization, repeated shutdown, and invalid options", [&] {
            PilotIOEngine engine; std::string error;
            for (int iteration = 0; iteration < 20; ++iteration) {
                initialize(engine, fixture);
                auto future = engine.prefetch_expert_async(1, 1, fixture.slice());
                engine.shutdown(); engine.shutdown(); future.get();
                require(engine.drives().empty(), "Shutdown retained published drives");
                std::vector<uint8_t> buffer(10);
                require(!engine.read_at_offset(0, buffer.data(), buffer.size()), "Read used a closed handle");
            }
            PilotIOOptions invalid; invalid.prefetch_workers = 0;
            require(!engine.init({path_utf8(fixture.primary)}, error, invalid), "Invalid worker count accepted");
        });
#ifdef _WIN32
        test("reinitialization drains the previous I/O generation", [&] {
            PilotIOEngine engine; initialize(engine, fixture); auto gate = gate_completions(engine);
            std::vector<uint8_t> buffer(1024);
            Task<bool> read(gate, [&] { return engine.read_at_offset(100, buffer.data(), buffer.size()); }); gate->await();
            Task<bool> replace(gate, [&] { std::string error; return engine.init({path_utf8(fixture.primary)}, error); });
            require(replace.result.wait_for(20ms) == std::future_status::timeout, "Reinit discarded a live I/O generation");
            gate->release(); require(replace.result.get(), "Replacement I/O state failed to initialize");
            require(!read.result.get(), "Retired read incorrectly succeeded");
            require(engine.read_at_offset(700, buffer.data(), buffer.size()) && fixture.matches(buffer, 700), "New generation read failed");
        });
        test("repeated initialization does not leak Win32 handles", [&] {
            DWORD before = 0, after = 0;
            require(GetProcessHandleCount(GetCurrentProcess(), &before), "Cannot inspect handle baseline");
            {
                PilotIOEngine engine;
                for (int iteration = 0; iteration < 30; ++iteration) {
                    initialize(engine, fixture); engine.shutdown();
                }
                std::string error;
                require(!engine.init({path_utf8(fixture.directory / "missing-primary.bin")}, error), "Missing primary unexpectedly opened");
            }
            require(GetProcessHandleCount(GetCurrentProcess(), &after), "Cannot inspect handle result");
            require(after <= before + 2, "I/O initialization or failure leaked Win32 handles");
        });
        test("timeout cancels then drains delayed completion before returning", [&] {
            PilotIOEngine engine; PilotIOOptions options; options.read_timeout_ms = 30;
            initialize(engine, fixture, options); auto gate = gate_completions(engine); std::vector<uint8_t> buffer(1024);
            Task<bool> read(gate, [&] { return engine.read_at_offset(100, buffer.data(), buffer.size()); });
            gate->await(); gate->await(true);
            require(read.result.wait_for(10ms) == std::future_status::timeout, "Timeout returned before late completion drained");
            require(engine.stats().pending_reads == 1, "Timeout freed the pending OVERLAPPED too early");
            gate->release(); require(!read.result.get(), "Timed-out read reported success");
            require(engine.stats().timed_out_reads == 1 && !engine.stats().pending_reads, "Timeout not accounted/drained");
            require(engine.read_at_offset(200, buffer.data(), buffer.size()) && fixture.matches(buffer, 200), "Late completion poisoned next read");
        });
        test("stop token waits for terminal completion and preserves buffer lifetime", [&] {
            PilotIOEngine engine; initialize(engine, fixture); auto gate = gate_completions(engine);
            std::vector<uint8_t> buffer(1024); std::stop_source cancellation;
            Task<bool> read(gate, [&] { return engine.read_at_offset(100, buffer.data(), buffer.size(), 0, cancellation.get_token()); });
            gate->await(); cancellation.request_stop(); gate->await(true);
            require(read.result.wait_for(10ms) == std::future_status::timeout, "Cancellation returned before terminal completion");
            gate->release(); require(!read.result.get(), "Cancelled read reported success");
            require(engine.stats().cancelled_reads == 1 && !engine.stats().pending_reads, "Cancellation not accounted/drained");
        });
        test("shutdown cancels active reads without closing their buffers early", [&] {
            PilotIOEngine engine; initialize(engine, fixture); auto gate = gate_completions(engine); std::vector<uint8_t> buffer(1024);
            Task<bool> read(gate, [&] { return engine.read_at_offset(100, buffer.data(), buffer.size()); }); gate->await();
            Task<void> stop(gate, [&] { engine.shutdown(); });
            require(stop.result.wait_for(20ms) == std::future_status::timeout, "Shutdown returned before active I/O drained");
            gate->release(); stop.result.get(); require(!read.result.get(), "Shutdown-cancelled read reported success");
        });
        test("prefetch queue backpressure and shutdown resolve every future", [&] {
            PilotIOEngine engine; PilotIOOptions options; options.prefetch_workers = 1; options.prefetch_queue_depth = 1;
            initialize(engine, fixture, options); auto gate = gate_completions(engine);
            auto active = engine.prefetch_expert_async(0, 1, fixture.slice());
            try {
                gate->await();
                auto queued = engine.prefetch_expert_async(0, 2, fixture.slice());
                auto rejected = engine.prefetch_expert_async(0, 3, fixture.slice());
                require(rejected.wait_for(0ms) == std::future_status::ready && rejected.get().status == IOReadStatus::QueueFull,
                        "Saturated prefetch did not apply backpressure");
                require(engine.stats().queued_prefetch == 1 && engine.stats().active_prefetch == 1 && engine.stats().prefetch_rejected == 1,
                        "Prefetch limits/accounting mismatch");
                Task<void> stop(gate, [&] { engine.shutdown(); });
                require(queued.wait_for(1s) == std::future_status::ready && queued.get().status == IOReadStatus::Cancelled,
                        "Shutdown did not cancel queued prefetch");
                require(stop.result.wait_for(10ms) == std::future_status::timeout, "Shutdown did not retain active prefetch");
                gate->release(); stop.result.get(); require(active.get().status == IOReadStatus::Cancelled, "Active prefetch was not cancelled");
            } catch (...) { gate->release(); throw; }
        });
#endif
        std::cout << passed << "/" << passed << " Pilot I/O tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL after " << passed << " tests: " << error.what() << "\n"; return 1;
    }
}
