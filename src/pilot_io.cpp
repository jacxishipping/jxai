#include "pilot_io.h"
#include "file_utils.h"
#include "sha256.h"
#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <queue>
#include <thread>
#include <unordered_map>

namespace moe {

struct PilotIOEngine::State {
    explicit State(PilotIOOptions value) : options(value) {}
    ~State() { stop(); }
    struct Job {
        uint32_t layer, expert;
        ExpertDiskSlice slice;
        std::stop_token cancellation;
        std::promise<StreamedExpertWeights> promise;
    };
#ifdef _WIN32
    struct Operation {
        OVERLAPPED overlapped{};
        HANDLE handle = INVALID_HANDLE_VALUE;
        ULONG_PTR key = 0;
        std::mutex mutex;
        std::condition_variable ready;
        bool completed = false;
        DWORD bytes = 0, error = ERROR_SUCCESS;
    };
    HANDLE port = nullptr;
    std::atomic<bool> completion_exit{false};
    std::thread completion_worker;
    std::unordered_map<OVERLAPPED*, std::shared_ptr<Operation>> pending;
#endif
    PilotIOOptions options;
    std::vector<DriveStripeInfo> drives;
    std::vector<MirrorRejection> rejected;
    std::vector<size_t> weighted;
    mutable std::mutex mutex;
    std::mutex stop_mutex;
    std::condition_variable work_ready, idle;
    std::queue<std::unique_ptr<Job>> jobs;
    std::vector<std::thread> workers;
    std::atomic<bool> stopping{false};
    bool stopped = false;
    size_t active_reads = 0, active_prefetch = 0;
    std::atomic<uint64_t> bytes_streamed{0}, successful_reads{0}, failed_reads{0};
    std::atomic<uint64_t> timed_out_reads{0}, cancelled_reads{0}, prefetch_rejected{0};
#ifdef MOE_IO_TESTING
    std::shared_ptr<PilotIOTestHooks> hooks;
#endif

    static StreamedExpertWeights failure(uint32_t layer, uint32_t expert, IOReadStatus status) {
        StreamedExpertWeights result;
        result.layer = layer; result.expert = expert; result.status = status;
        return result;
    }
    size_t select(uint32_t hint) const { return weighted.empty() ? 0 : weighted[hint % weighted.size()]; }
    bool range_valid(size_t drive, uint64_t offset, uint64_t size) const {
        return drive < drives.size() && offset <= drives[drive].size_bytes && size <= drives[drive].size_bytes - offset &&
            size <= SIZE_MAX;
    }
    PilotIOStats snapshot() const {
        std::lock_guard<std::mutex> lock(mutex);
        PilotIOStats value;
        value.bytes_streamed = bytes_streamed.load(); value.successful_reads = successful_reads.load();
        value.failed_reads = failed_reads.load(); value.timed_out_reads = timed_out_reads.load();
        value.cancelled_reads = cancelled_reads.load(); value.prefetch_rejected = prefetch_rejected.load();
        value.active_reads = active_reads; value.queued_prefetch = jobs.size(); value.active_prefetch = active_prefetch;
        value.prefetch_workers = options.prefetch_workers; value.prefetch_queue_capacity = options.prefetch_queue_depth;
        value.verified_mirrors = drives.empty() ? 0 : drives.size() - 1; value.rejected_mirrors = rejected.size();
#ifdef _WIN32
        value.pending_reads = pending.size();
#else
        value.pending_reads = active_reads;
#endif
        return value;
    }
#ifdef _WIN32
    void cancel(const std::shared_ptr<Operation>& operation) {
#ifdef MOE_IO_TESTING
        std::shared_ptr<PilotIOTestHooks> selected;
#endif
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (pending.find(&operation->overlapped) != pending.end())
                CancelIoEx(operation->handle, &operation->overlapped);
#ifdef MOE_IO_TESTING
            selected = hooks;
#endif
        }
#ifdef MOE_IO_TESTING
        if (selected && selected->on_cancel) selected->on_cancel();
#endif
    }
    void complete() {
        for (;;) {
            DWORD bytes = 0; ULONG_PTR key = 0; OVERLAPPED* overlapped = nullptr;
            const BOOL success = GetQueuedCompletionStatus(port, &bytes, &key, &overlapped, 250);
            const DWORD error = success ? ERROR_SUCCESS : GetLastError();
            if (!overlapped) {
                if (completion_exit.load()) return;
                if (!success && error == WAIT_TIMEOUT) continue;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
#ifdef MOE_IO_TESTING
            std::shared_ptr<PilotIOTestHooks> selected;
            { std::lock_guard<std::mutex> lock(mutex); selected = hooks; }
            if (selected && selected->before_completion) selected->before_completion();
#endif
            std::shared_ptr<Operation> operation;
            {
                std::lock_guard<std::mutex> lock(mutex);
                auto found = pending.find(overlapped);
                if (found == pending.end()) continue;
                operation = found->second;
                pending.erase(found);
            }
            {
                std::lock_guard<std::mutex> lock(operation->mutex);
                operation->bytes = bytes;
                operation->error = key == operation->key ? error : ERROR_INVALID_DATA;
                operation->completed = true;
            }
            operation->ready.notify_all();
        }
    }
    IOReadStatus read_chunk(size_t drive, uint64_t offset, uint8_t* destination, DWORD size,
                            std::chrono::steady_clock::time_point deadline, std::stop_token cancellation) {
        auto operation = std::make_shared<Operation>();
        operation->overlapped.Offset = static_cast<DWORD>(offset);
        operation->overlapped.OffsetHigh = static_cast<DWORD>(offset >> 32);
        operation->key = static_cast<ULONG_PTR>(drive);
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopping.load() || cancellation.stop_requested()) return IOReadStatus::Cancelled;
            operation->handle = drives[drive].overlapped_handle;
            pending.emplace(&operation->overlapped, operation);
            if (!ReadFile(operation->handle, destination, size, nullptr, &operation->overlapped)) {
                const auto error = GetLastError();
                if (error != ERROR_IO_PENDING) {
                    pending.erase(&operation->overlapped);
                    return error == ERROR_OPERATION_ABORTED ? IOReadStatus::Cancelled : IOReadStatus::ReadError;
                }
            }
        }
        std::stop_callback callback(cancellation, [this, operation] { cancel(operation); });
        std::unique_lock<std::mutex> lock(operation->mutex);
        bool timed_out = !operation->ready.wait_until(lock, deadline, [&] { return operation->completed; });
        if (timed_out) {
            lock.unlock(); cancel(operation); lock.lock();
            operation->ready.wait(lock, [&] { return operation->completed; });
        }
        bytes_streamed += operation->bytes;
        if (stopping.load() || cancellation.stop_requested()) return IOReadStatus::Cancelled;
        if (timed_out) return IOReadStatus::Timeout;
        if (operation->error == ERROR_OPERATION_ABORTED) return IOReadStatus::Cancelled;
        return operation->error == ERROR_SUCCESS && operation->bytes == size ? IOReadStatus::Success : IOReadStatus::ReadError;
    }
#endif
    IOReadStatus read(size_t drive, uint64_t offset, uint8_t* destination, size_t size, std::stop_token cancellation) {
        if (!size) return IOReadStatus::Success;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopping.load() || cancellation.stop_requested()) return IOReadStatus::Cancelled;
            if (!destination || !range_valid(drive, offset, size)) return IOReadStatus::InvalidRange;
#ifndef _WIN32
            if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
                size > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - offset) return IOReadStatus::InvalidRange;
#endif
            ++active_reads;
        }
        struct Guard {
            State& owner;
            ~Guard() {
                std::lock_guard<std::mutex> lock(owner.mutex);
                --owner.active_reads; owner.idle.notify_all();
            }
        } guard{*this};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(options.read_timeout_ms);
        IOReadStatus status = IOReadStatus::Success;
        size_t done = 0;
        while (done < size) {
            if (stopping.load() || cancellation.stop_requested()) { status = IOReadStatus::Cancelled; break; }
            if (std::chrono::steady_clock::now() >= deadline) { status = IOReadStatus::Timeout; break; }
            const auto chunk = std::min<size_t>(size - done, 64ull << 20);
#ifdef _WIN32
            status = read_chunk(drive, offset + done, destination + done, static_cast<DWORD>(chunk), deadline, cancellation);
            if (status != IOReadStatus::Success) break;
            done += chunk;
#else
            const auto count = ::pread(drives[drive].fd, destination + done, chunk, static_cast<off_t>(offset + done));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) { status = IOReadStatus::ReadError; break; }
            bytes_streamed += static_cast<uint64_t>(count);
            done += static_cast<size_t>(count);
#endif
        }
        if (status == IOReadStatus::Success) ++successful_reads;
        else {
            ++failed_reads;
            if (status == IOReadStatus::Timeout) ++timed_out_reads;
            if (status == IOReadStatus::Cancelled) ++cancelled_reads;
        }
        return status;
    }
    bool hash_drive(size_t drive, std::string& result) {
        Sha256 hasher; std::vector<uint8_t> buffer(4 * 1024 * 1024);
        uint64_t offset = 0;
        while (offset < drives[drive].size_bytes) {
            const auto count = static_cast<size_t>(std::min<uint64_t>(buffer.size(), drives[drive].size_bytes - offset));
            if (read(drive, offset, buffer.data(), count, {}) != IOReadStatus::Success) return false;
            hasher.update(buffer.data(), count); offset += count;
        }
        result = hasher.finish_hex(); return true;
    }
    void discard_last() {
#ifdef _WIN32
        CloseHandle(drives.back().overlapped_handle);
#else
        ::close(drives.back().fd);
#endif
        drives.pop_back();
    }
    StreamedExpertWeights expert(uint32_t layer, uint32_t expert_id, const ExpertDiskSlice& slice, std::stop_token cancellation) {
        auto result = failure(layer, expert_id, IOReadStatus::Cancelled);
        const auto start = now_ms();
        if (stopping.load() || cancellation.stop_requested()) return result;
        const uint32_t hint = layer * 257u + expert_id;
        if (!range_valid(select(hint), slice.gate_offset, slice.gate_bytes) ||
            !range_valid(select(hint + 1), slice.up_offset, slice.up_bytes) ||
            !range_valid(select(hint + 2), slice.down_offset, slice.down_bytes)) {
            result.status = IOReadStatus::InvalidRange; return result;
        }
        result.gate.resize(static_cast<size_t>(slice.gate_bytes));
        result.up.resize(static_cast<size_t>(slice.up_bytes));
        result.down.resize(static_cast<size_t>(slice.down_bytes));
        result.status = read(select(hint), slice.gate_offset, result.gate.data(), result.gate.size(), cancellation);
        if (result.status == IOReadStatus::Success)
            result.status = read(select(hint + 1), slice.up_offset, result.up.data(), result.up.size(), cancellation);
        if (result.status == IOReadStatus::Success)
            result.status = read(select(hint + 2), slice.down_offset, result.down.data(), result.down.size(), cancellation);
        result.ok = result.status == IOReadStatus::Success;
        result.io_ms = now_ms() - start;
        return result;
    }
    void work() {
        for (;;) {
            std::unique_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_ready.wait(lock, [&] { return stopping.load() || !jobs.empty(); });
                if (jobs.empty()) return;
                job = std::move(jobs.front()); jobs.pop(); ++active_prefetch;
            }
            try { job->promise.set_value(expert(job->layer, job->expert, job->slice, job->cancellation)); }
            catch (...) { job->promise.set_exception(std::current_exception()); }
            {
                std::lock_guard<std::mutex> lock(mutex); --active_prefetch;
            }
        }
    }
    void stop() {
        std::lock_guard<std::mutex> stop_lock(stop_mutex);
        if (stopped) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            while (!jobs.empty()) {
                auto job = std::move(jobs.front()); jobs.pop();
                job->promise.set_value(failure(job->layer, job->expert, IOReadStatus::Cancelled));
            }
#ifdef _WIN32
            for (auto& entry : pending) CancelIoEx(entry.second->handle, &entry.second->overlapped);
#endif
        }
        work_ready.notify_all();
        for (auto& worker : workers) if (worker.joinable()) worker.join();
        workers.clear();
        {
            std::unique_lock<std::mutex> lock(mutex);
            idle.wait(lock, [&] { return active_reads == 0; });
        }
#ifdef _WIN32
        if (completion_worker.joinable()) {
            completion_exit = true;
            PostQueuedCompletionStatus(port, 0, std::numeric_limits<ULONG_PTR>::max(), nullptr);
            completion_worker.join();
        }
        for (const auto& drive : drives)
            if (drive.overlapped_handle != INVALID_HANDLE_VALUE) CloseHandle(drive.overlapped_handle);
        if (port) { CloseHandle(port); port = nullptr; }
#else
        for (const auto& drive : drives) if (drive.fd >= 0) ::close(drive.fd);
#endif
        stopped = true;
    }
};

PilotIOEngine::~PilotIOEngine() { shutdown(); }

void PilotIOEngine::shutdown() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    auto previous = state_.exchange(nullptr);
    if (previous) previous->stop();
}

bool PilotIOEngine::init(const std::vector<std::string>& paths, std::string& error, const PilotIOOptions& options) {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    auto previous = state_.exchange(nullptr);
    if (previous) previous->stop();
    error.clear();
    if (paths.empty() || options.read_timeout_ms < 1 || options.read_timeout_ms > 300000 ||
        options.prefetch_workers < 1 || options.prefetch_workers > 8 ||
        options.prefetch_queue_depth < 1 || options.prefetch_queue_depth > 256) {
        error = "Invalid Pilot I/O paths, timeout (1..300000 ms), worker count (1..8), or queue depth (1..256).";
        return false;
    }
    auto current = std::make_shared<State>(options);
    try {
        std::vector<std::string> all_paths = paths;
        const auto mirrors = get_env_utf8("MODEL_MIRROR");
        if (!mirrors.empty()) {
            std::string entries(mirrors); std::replace(entries.begin(), entries.end(), ';', ',');
            std::stringstream source(entries); std::string path;
            while (std::getline(source, path, ','))
                if (!path.empty() && std::find(all_paths.begin(), all_paths.end(), path) == all_paths.end()) all_paths.push_back(path);
        }
        if (all_paths.size() > 17) { error = "At most 16 model mirrors may be requested."; return false; }
        current->drives.reserve(all_paths.size());
#ifdef _WIN32
        current->port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (!current->port) { error = "Failed to create Win32 I/O completion port."; return false; }
#endif
        for (size_t index = 0; index < all_paths.size(); ++index) {
            DriveStripeInfo drive; drive.path = all_paths[index];
#ifdef _WIN32
            drive.overlapped_handle = CreateFileW(utf8_path(drive.path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (drive.overlapped_handle == INVALID_HANDLE_VALUE) {
                if (index == 0) { error = "Failed to open primary model file for IOCP: " + drive.path; return false; }
                current->rejected.push_back({drive.path, "open_failed"}); continue;
            }
            LARGE_INTEGER size{};
            if (!GetFileSizeEx(drive.overlapped_handle, &size) || size.QuadPart < 0) {
                CloseHandle(drive.overlapped_handle); error = "Failed to inspect I/O model size: " + drive.path; return false;
            }
            drive.size_bytes = static_cast<uint64_t>(size.QuadPart);
            current->drives.push_back(std::move(drive));
            if (!CreateIoCompletionPort(drive.overlapped_handle, current->port, current->drives.size() - 1, 0)) {
                error = "Failed to associate model with IOCP: " + all_paths[index]; return false;
            }
#else
            drive.fd = ::open(drive.path.c_str(), O_RDONLY);
            if (drive.fd < 0) {
                if (index == 0) { error = "Failed to open primary model file for async I/O: " + drive.path; return false; }
                current->rejected.push_back({drive.path, "open_failed"}); continue;
            }
            struct stat info{};
            if (::fstat(drive.fd, &info) != 0 || info.st_size < 0) {
                ::close(drive.fd); error = "Failed to inspect I/O model size: " + drive.path; return false;
            }
            drive.size_bytes = static_cast<uint64_t>(info.st_size);
            current->drives.push_back(std::move(drive));
#endif
#ifdef _WIN32
            if (!current->completion_worker.joinable())
                current->completion_worker = std::thread([state = current.get()] { state->complete(); });
#endif
            if (current->drives.size() > 1) {
                const auto candidate = current->drives.size() - 1;
                std::string reason;
                if (current->drives[candidate].size_bytes != current->drives[0].size_bytes) reason = "size_mismatch";
                else {
                    if (current->drives[0].sha256.empty() && !current->hash_drive(0, current->drives[0].sha256)) {
                        error = "Could not verify the primary model on its open I/O handle."; return false;
                    }
                    if (!current->hash_drive(candidate, current->drives[candidate].sha256)) reason = "read_failed";
                    else if (current->drives[candidate].sha256 != current->drives[0].sha256) reason = "sha256_mismatch";
                }
                if (!reason.empty()) {
                    current->rejected.push_back({all_paths[index], reason}); current->discard_last();
                } else current->drives[candidate].content_verified = true;
            }
        }
        std::vector<uint8_t> probe(4096);
        double minimum = std::numeric_limits<double>::max();
        for (size_t drive = 0; drive < current->drives.size(); ++drive) {
            const auto count = static_cast<size_t>(std::min<uint64_t>(probe.size(), current->drives[drive].size_bytes));
            const auto start = now_ms(); size_t completed = 0;
            for (int attempt = 0; attempt < 4 && count; ++attempt)
                if (current->read(drive, 0, probe.data(), count, {}) == IOReadStatus::Success) completed += count;
            auto& info = current->drives[drive];
            info.bandwidth_mb_s = completed / (1024.0 * 1024.0) / (std::max(.005, now_ms() - start) / 1000.0);
            if (info.bandwidth_mb_s > 0) minimum = std::min(minimum, info.bandwidth_mb_s);
        }
        for (size_t drive = 0; drive < current->drives.size(); ++drive) {
            auto& info = current->drives[drive];
            info.weight_ratio = static_cast<uint32_t>(std::clamp(std::round(info.bandwidth_mb_s / std::max(1.0, minimum)), 1.0, 8.0));
            for (uint32_t weight = 0; weight < info.weight_ratio; ++weight) current->weighted.push_back(drive);
        }
        current->bytes_streamed = 0; current->successful_reads = 0; current->failed_reads = 0;
        current->timed_out_reads = 0; current->cancelled_reads = 0;
        for (uint32_t worker = 0; worker < options.prefetch_workers; ++worker)
            current->workers.emplace_back([state = current.get()] { state->work(); });
        state_.store(current);
        return true;
    } catch (const std::exception& failure) {
        error = std::string("Failed to initialize Pilot I/O: ") + failure.what();
        return false;
    }
}

bool PilotIOEngine::read_at_offset(uint64_t offset, uint8_t* destination, size_t size, uint32_t hint, std::stop_token cancellation) {
    if (!size) return true;
    auto current = state_.load();
    return current && current->read(current->select(hint), offset, destination, size, cancellation) == IOReadStatus::Success;
}

StreamedExpertWeights PilotIOEngine::read_expert_sync(uint32_t layer, uint32_t expert, const ExpertDiskSlice& slice,
                                                     std::stop_token cancellation) {
    auto current = state_.load();
    return current ? current->expert(layer, expert, slice, cancellation) : State::failure(layer, expert, IOReadStatus::NotInitialized);
}

std::future<StreamedExpertWeights> PilotIOEngine::prefetch_expert_async(uint32_t layer, uint32_t expert,
                                                                     const ExpertDiskSlice& slice, std::stop_token cancellation) {
    auto job = std::make_unique<State::Job>(); job->layer = layer; job->expert = expert;
    job->slice = slice; job->cancellation = cancellation;
    auto result = job->promise.get_future(); auto current = state_.load();
    if (current) {
        std::lock_guard<std::mutex> lock(current->mutex);
        if (!current->stopping.load() && !cancellation.stop_requested()) {
            if (current->jobs.size() < current->options.prefetch_queue_depth) {
                current->jobs.push(std::move(job)); current->work_ready.notify_one(); return result;
            }
            ++current->prefetch_rejected;
            job->promise.set_value(State::failure(layer, expert, IOReadStatus::QueueFull));
            return result;
        }
    }
    job->promise.set_value(State::failure(layer, expert, current ? IOReadStatus::Cancelled : IOReadStatus::NotInitialized));
    return result;
}

std::vector<DriveStripeInfo> PilotIOEngine::drives() const {
    auto current = state_.load(); return current ? current->drives : std::vector<DriveStripeInfo>{};
}
std::vector<MirrorRejection> PilotIOEngine::mirror_rejections() const {
    auto current = state_.load(); return current ? current->rejected : std::vector<MirrorRejection>{};
}
std::string PilotIOEngine::primary_sha256() const {
    auto current = state_.load(); return current && !current->drives.empty() ? current->drives[0].sha256 : std::string{};
}
PilotIOStats PilotIOEngine::stats() const {
    auto current = state_.load(); return current ? current->snapshot() : PilotIOStats{};
}
#ifdef MOE_IO_TESTING
void PilotIOEngine::set_test_hooks(std::shared_ptr<PilotIOTestHooks> hooks) {
    auto current = state_.load();
    if (current) { std::lock_guard<std::mutex> lock(current->mutex); current->hooks = std::move(hooks); }
}
#endif

}
