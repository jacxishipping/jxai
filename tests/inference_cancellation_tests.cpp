#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include "cli_entry.h"
#include "file_utils.h"
#include "model_forge.h"
#include "server.h"
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace moe;
using namespace std::chrono_literals;
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
struct SocketRuntime {
    SocketRuntime() {
#ifdef _WIN32
        WSADATA data{};
        require(WSAStartup(MAKEWORD(2, 2), &data) == 0, "WSAStartup failed");
#endif
    }
    ~SocketRuntime() {
#ifdef _WIN32
        WSACleanup();
#endif
    }
};
struct Socket {
    uintptr_t value = static_cast<uintptr_t>(-1);
    Socket() = default;
    explicit Socket(uintptr_t handle) : value(handle) {}
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    Socket(Socket&& other) noexcept : value(other.value) { other.value = static_cast<uintptr_t>(-1); }
    ~Socket() { close(); }
    void close() {
        if (value == static_cast<uintptr_t>(-1)) return;
#ifdef _WIN32
        closesocket(static_cast<SOCKET>(value));
#else
        ::close(static_cast<int>(value));
#endif
        value = static_cast<uintptr_t>(-1);
    }
};
Socket open_socket() {
    Socket socket(static_cast<uintptr_t>(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)));
    require(socket.value != static_cast<uintptr_t>(-1), "Socket allocation failed");
#ifdef _WIN32
    DWORD timeout = 8000;
    setsockopt(static_cast<SOCKET>(socket.value), SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    setsockopt(static_cast<SOCKET>(socket.value), SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
    timeval timeout{8, 0};
    setsockopt(static_cast<int>(socket.value), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(static_cast<int>(socket.value), SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#endif
    return socket;
}
uint16_t choose_port() {
    auto socket = open_socket();
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
#ifdef _WIN32
    auto handle = static_cast<SOCKET>(socket.value);
    int size = sizeof(address);
#else
    auto handle = static_cast<int>(socket.value);
    socklen_t size = sizeof(address);
#endif
    require(::bind(handle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "Port bind failed");
    require(getsockname(handle, reinterpret_cast<sockaddr*>(&address), &size) == 0, "Port lookup failed");
    return ntohs(address.sin_port);
}
Socket begin_request(uint16_t port, const std::string& method, const std::string& path,
                     const std::string& body = {}, const std::string& id = {}) {
    auto socket = open_socket();
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
#ifdef _WIN32
    auto handle = static_cast<SOCKET>(socket.value);
#else
    auto handle = static_cast<int>(socket.value);
#endif
    require(::connect(handle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "HTTP connect failed");
    const auto request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
        "\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
        (id.empty() ? std::string{} : "\r\nX-Request-ID: " + id) + "\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < request.size()) {
        const auto count = ::send(handle, request.data() + sent, static_cast<int>(request.size() - sent), 0);
        require(count > 0, "HTTP send failed");
        sent += static_cast<size_t>(count);
    }
    return socket;
}
struct Response { int status; std::string body; };
Response read_response(Socket& socket) {
    std::string message;
    char buffer[8192];
    for (;;) {
#ifdef _WIN32
        const auto count = ::recv(static_cast<SOCKET>(socket.value), buffer, sizeof(buffer), 0);
#else
        const auto count = ::recv(static_cast<int>(socket.value), buffer, sizeof(buffer), 0);
#endif
        if (count == 0) break;
        require(count > 0, "HTTP response failed or timed out");
        message.append(buffer, static_cast<size_t>(count));
    }
    const auto header_end = message.find("\r\n\r\n");
    require(header_end != std::string::npos && message.starts_with("HTTP/1.1 "), "Missing HTTP response");
    return {std::stoi(message.substr(9, 3)), message.substr(header_end + 4)};
}
Response request(uint16_t port, const std::string& method, const std::string& path,
                 const std::string& body = {}, const std::string& id = {}) {
    auto socket = begin_request(port, method, path, body, id);
    return read_response(socket);
}
struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    size_t entries = 0, cancellations = 0;
    bool released = false, timed_out = false;
    void enter() {
        std::unique_lock<std::mutex> lock(mutex);
        ++entries;
        changed.notify_all();
        if (!changed.wait_for(lock, 10s, [&] { return released; })) timed_out = true;
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex);
        ++cancellations;
        released = true;
        changed.notify_all();
    }
    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        changed.notify_all();
    }
    void await_read() {
        std::unique_lock<std::mutex> lock(mutex);
        require(changed.wait_for(lock, 5s, [&] { return entries != 0; }), "Native I/O did not reach the controlled completion gate");
    }
    void check_cancelled() {
        std::lock_guard<std::mutex> lock(mutex);
        require(cancellations > 0 && !timed_out, "Cancellation did not reach native pending I/O");
    }
    std::shared_ptr<PilotIOTestHooks> hooks() {
        auto result = std::make_shared<PilotIOTestHooks>();
        result->before_completion = [this] { enter(); };
        result->on_cancel = [this] { cancel(); };
        return result;
    }
};
template<class Value> struct ControlledTask {
    std::shared_ptr<Gate> gate;
    std::future<Value> result;
    template<class Action> ControlledTask(std::shared_ptr<Gate> selected, Action action)
        : gate(std::move(selected)), result(std::async(std::launch::async, std::move(action))) {}
    ~ControlledTask() { gate->release(); }
    Value get() {
        require(result.wait_for(6s) == std::future_status::ready, "Cancelled task did not finish");
        return result.get();
    }
};
std::shared_ptr<MoETransformerEngine> load_engine() {
    auto engine = std::make_shared<MoETransformerEngine>();
    std::string error;
    require(engine->load_model("model.gguf", error), "Fixture model load failed: " + error);
    return engine;
}
void require_clean(MoETransformerEngine& engine, bool cancelled_read = true) {
    const auto io = engine.io_engine().stats();
    require(!io.active_reads && !io.pending_reads && !io.active_prefetch && !io.queued_prefetch, "Pending native I/O or prefetch survived the request");
    if (cancelled_read) require(io.cancelled_reads > 0, "No cancelled I/O was accounted");
    const auto pages = engine.paged_block_stats();
    require(!pages.active_leases && !pages.global_used_blocks && !pages.global_memory_bytes, "KV pages or reservations survived cancellation");
    for (const auto& slot : engine.list_slots())
        require(!slot.seq_pos && !slot.token_count && !slot.pages_allocated, "Incomplete token mutated persistent slot state");
}
template<class Action> void expect_cancel(Action action) {
    bool cancelled = false;
    try { action(); } catch (const InferenceCancelled& error) { cancelled = error.status == 409 && error.code == "request_cancelled"; }
    require(cancelled, "Expected a typed native cancellation result");
}
struct Session {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::shared_ptr<MoETransformerEngine> engine = load_engine();
    HttpServer server{engine, "public"};
    uint16_t port = choose_port();
    std::atomic<int> result{0};
    std::string error;
    std::thread worker;
    Session() {
        engine->configure_inference_io_for_tests(gate->hooks(), true);
        worker = std::thread([this] { result = server.start(port, error) ? 1 : -1; });
        try {
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            bool ready = false;
            while (std::chrono::steady_clock::now() < deadline) {
                require(result.load() >= 0, "HTTP startup failed: " + error);
                try { if (request(port, "GET", "/health").status == 200) { ready = true; break; } }
                catch (const std::exception&) {}
                std::this_thread::sleep_for(10ms);
            }
            require(ready, "HTTP startup timed out");
        } catch (...) { server.stop(); if (worker.joinable()) worker.join(); throw; }
    }
    void stop() { server.stop(); if (worker.joinable()) worker.join(); require(result == 1, "HTTP server failed: " + error); }
    ~Session() { gate->release(); server.stop(); if (worker.joinable()) worker.join(); }
    Response terminal(const std::string& id) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (std::chrono::steady_clock::now() < deadline) {
            auto response = request(port, "GET", "/v1/requests/" + id);
            if (response.status == 200 && extract_json_string(response.body, "status", "running") != "running") return response;
            std::this_thread::sleep_for(10ms);
        }
        throw std::runtime_error("Request did not reach a terminal state");
    }
};
const std::string chat_body = R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0,"speculative":false,"stream":false})";
void cancelled_http(const std::string& path, const std::string& body, bool streaming) {
    Session session;
    ControlledTask<Response> active(session.gate, [&] { return request(session.port, "POST", path, body, "cancel-http"); });
    session.gate->await_read();
    const auto cancelled = request(session.port, "DELETE", "/v1/requests/cancel-http");
    require(cancelled.status == 202, "HTTP cancellation was not accepted");
    const auto response = active.get();
    require(response.status == (streaming ? 200 : 409), "Wrong cancelled HTTP status");
    require(response.body.find("request_cancelled") != std::string::npos, "Cancellation was omitted from the response");
    require(response.body.find("\"finish_reason\":\"stop\"") == std::string::npos, "Cancellation was reported as a normal stop");
    if (streaming) require(response.body.find("data: [DONE]") != std::string::npos, "Cancelled SSE did not terminate");
    const auto state = session.terminal("cancel-http");
    require(extract_json_string(state.body, "status", "") == "cancelled", "Tracking omitted cancellation");
    require(extract_json_string(state.body, "error", "") == "request_cancelled", "Tracking omitted cancellation error");
    session.gate->check_cancelled();
    require_clean(*session.engine);
}
}

int run_cli(int, char**) {
    SocketRuntime sockets;
    const auto previous = std::filesystem::current_path();
    const auto work = previous / "inference-cancellation-fixtures" / std::to_string(moe::now_us());
    std::filesystem::create_directories(work / "public");
    std::filesystem::current_path(work);
    struct RestorePath { std::filesystem::path path; ~RestorePath() { std::filesystem::current_path(path); } } restore{previous};
    std::ofstream("moe_config.json") << R"({"api_key":"","cors_origins":""})";
    std::ofstream("public/index.html") << "cancellation fixture";
    std::string error;
    require(moe::forge_moe_gguf_model("model.gguf", error), "Model forge failed: " + error);
    size_t passed = 0;
    auto test = [&](const std::string& name, auto action) { action(); ++passed; std::cout << "PASS " << name << "\n"; };
    test("pre-cancelled native APIs reject without KV or I/O", [&] {
        auto engine = load_engine();
        std::stop_source stop;
        stop.request_stop();
        const auto token = stop.get_token();
        expect_cancel([&] { engine->forward_token(0, 0, nullptr, true, nullptr, token); });
        expect_cancel([&] { engine->generate_stream("hello", 4, 0, true, {}, [](const auto&, bool, uint32_t, const auto&) { return true; }, false, false, 2, nullptr, nullptr, token); });
        expect_cancel([&] { engine->verify_speculative_batch(0, {0}, {}, nullptr, token); });
        expect_cancel([&] { engine->compute_embeddings("hello", token); });
        expect_cancel([&] { engine->evaluate_system_one("hello", "choose", {"yes", "no"}, nullptr, token); });
        expect_cancel([&] { NeuralLatentSynthesizer::generate(*engine, "hello", 128, 128, 2, 1, 42, token); });
        expect_cancel([&] { engine->reserve_cache(0, 10, token); });
        expect_cancel([&] { engine->reserve_generation("hello", 4, 0, true, false, token); });
        expect_cancel([&] { engine->runtime_limits(token); });
        expect_cancel([&] { engine->reset_slot(0, token); });
        require_clean(*engine, false);
    });
    test("queue policy updates preserve leased KV and fail transactionally", [&] {
        auto engine = load_engine();
        auto limits = engine->configured_runtime_limits();
        {
            auto lease = engine->reserve_cache(0, 16);
            const auto before = engine->paged_block_stats();
            size_t persisted = 0;
            limits.inference_queue_capacity = 2;
            engine->configure_runtime(limits, [&] { ++persisted; });
            const auto after = engine->paged_block_stats();
            require(after.global_memory_bytes == before.global_memory_bytes && after.global_used_blocks == before.global_used_blocks && after.active_leases == 1, "Queue-only update changed leased KV pages");
            auto blocked = limits;
            ++blocked.paged_attention_blocks;
            blocked.inference_queue_capacity = 3;
            bool busy = false;
            try { engine->configure_runtime(blocked, [&] { ++persisted; }); }
            catch (const InferenceLimitError& error) { busy = error.status == 409 && error.code == "runtime_busy"; }
            require(busy && persisted == 1 && engine->scheduler_stats().queue_capacity == 2, "KV admission failure partially changed queue configuration");
            auto failed = limits;
            failed.inference_queue_capacity = 4;
            bool persistence_failed = false;
            try { engine->configure_runtime(failed, [] { throw std::runtime_error("injected configuration write failure"); }); }
            catch (const std::runtime_error& error) { persistence_failed = std::string(error.what()) == "injected configuration write failure"; }
            require(persistence_failed && engine->scheduler_stats().queue_capacity == 2 && engine->configured_runtime_limits().inference_queue_capacity == 2, "Failed persistence partially changed queue configuration");
            blocked.inference_queue_capacity = 0;
            bool invalid = false;
            try { engine->configure_runtime(blocked, [&] { ++persisted; }); }
            catch (const InferenceLimitError& error) { invalid = error.status == 400 && error.code == "invalid_parameter"; }
            require(invalid && persisted == 1 && engine->paged_block_stats().global_memory_bytes == before.global_memory_bytes, "Invalid queue capacity changed runtime or persisted state");
        }
        engine->reset_slot(0);
        require_clean(*engine, false);
    });
    test("unavailable required expert weights fail closed", [&] {
        auto engine = load_engine();
        engine->configure_inference_io_for_tests(nullptr, true, true);
        bool failed = false;
        try { engine->forward_token(0, 0); }
        catch (const InferenceLimitError& failure) { failed = failure.status == 503 && failure.code == "expert_read_failed"; }
        require(failed, "Missing weights produced an apparently successful token");
        require_clean(*engine, false);
    });
    test("HTTP failure tracking includes error and status", [&] {
        Session session;
        const auto response = request(session.port, "POST", "/v1/embeddings", R"({"input":[]})", "invalid-input");
        require(response.status == 400, "Invalid embedding input was accepted");
        const auto state = session.terminal("invalid-input");
        require(extract_json_string(state.body, "status", "") == "failed", "Rejected request was marked completed");
        require(extract_json_number(state.body, "http_status", 0) == 400, "Tracking lost the HTTP status");
        require(extract_json_string(state.body, "error", "") == "invalid_input", "Tracking lost the failure code");
        require_clean(*session.engine, false);
    });
    test("successful native completion closes cancellation acceptance", [&] {
        Session session;
        session.gate->release();
        const auto response = request(session.port, "POST", "/v1/embeddings", R"({"input":"hello"})", "completed-work");
        require(response.status == 200, "Healthy embedding failed");
        const auto state = session.terminal("completed-work");
        require(extract_json_string(state.body, "status", "") == "completed", "Successful work was not completed");
        require(state.body.find("\"cancellable\":false") != std::string::npos, "Completed work remained cancellable");
        const auto late = request(session.port, "DELETE", "/v1/requests/completed-work");
        require(late.status == 200 && late.body.find("\"cancel_requested\":false") != std::string::npos, "Late cancellation changed completed work");
        require_clean(*session.engine, false);
    });
#ifdef _WIN32
    auto native_cancel = [&](const std::string& name, auto action) {
        test(name, [&] {
            auto engine = load_engine();
            auto gate = std::make_shared<Gate>();
            engine->configure_inference_io_for_tests(gate->hooks(), true);
            std::stop_source stop;
            ControlledTask<bool> active(gate, [&] { expect_cancel([&] { action(*engine, stop.get_token()); }); return true; });
            gate->await_read();
            stop.request_stop();
            require(active.get(), "Cancelled operation failed");
            gate->check_cancelled();
            require_clean(*engine);
        });
    };
    native_cancel("forward cancellation drains prefetch and rolls back incomplete KV", [](auto& engine, auto token) { engine.forward_token(0, 0, nullptr, true, nullptr, token); });
    native_cancel("generation cancellation reaches pending I/O", [](auto& engine, auto token) { engine.generate_stream("hello", 4, 0, true, {}, [](const auto&, bool, uint32_t, const auto&) { return true; }, false, false, 2, nullptr, nullptr, token); });
    native_cancel("embedding cancellation releases scratch reservations", [](auto& engine, auto token) { engine.compute_embeddings("hello", token); });
    native_cancel("classifier cancellation releases scratch reservations", [](auto& engine, auto token) { engine.evaluate_system_one("hello", "choose", {"yes", "no"}, nullptr, token); });
    native_cancel("procedural image cancellation releases scratch reservations", [](auto& engine, auto token) { NeuralLatentSynthesizer::generate(engine, "hello", 128, 128, 2, 1, 42, token); });
    test("cancelled token preserves an already committed prefix", [&] {
        auto engine = load_engine();
        engine->forward_token(0, 0);
        auto gate = std::make_shared<Gate>();
        engine->configure_inference_io_for_tests(gate->hooks(), true);
        std::stop_source stop;
        ControlledTask<bool> active(gate, [&] { expect_cancel([&] { engine->forward_token(0, 0, nullptr, true, nullptr, stop.get_token()); }); return true; });
        gate->await_read(); stop.request_stop(); require(active.get(), "Cancellation failed"); gate->check_cancelled();
        const auto slots = engine->list_slots();
        require(slots.size() == 1 && slots[0].seq_pos == 1 && slots[0].token_count == 1 && slots[0].pages_allocated == 1, "Cancellation corrupted the committed prefix");
        require(engine->clear_slot(0), "Prefix slot cleanup failed"); require_clean(*engine);
    });
    test("non-streaming chat cancellation returns a typed HTTP error", [&] { cancelled_http("/v1/chat/completions", chat_body, false); });
    test("streaming chat cancellation emits an explicit terminal SSE error", [&] { cancelled_http("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":4,"speculative":false})", true); });
    test("HTTP embedding cancellation stops pending I/O", [&] { cancelled_http("/v1/embeddings", R"({"input":["hello","world"]})", false); });
    test("HTTP classifier cancellation stops pending I/O", [&] { cancelled_http("/v1/systemone", R"({"document":"hello","query":"choose","options":["yes","no"]})", false); });
    test("HTTP procedural image cancellation stops pending I/O", [&] { cancelled_http("/v1/images/generations", R"({"prompt":"hello","width":128,"height":128,"steps":2})", false); });
    for (const auto& path : {std::string("/v1/chat/completions"), std::string("/v1/embeddings")}) {
        test("disconnect cancellation reaches native I/O: " + path, [&] {
            Session session;
            auto socket = begin_request(session.port, "POST", path, path == "/v1/embeddings" ? R"({"input":"hello"})" : chat_body, "disconnect-http");
            session.gate->await_read(); socket.close();
            const auto state = session.terminal("disconnect-http");
            require(extract_json_string(state.body, "status", "") == "cancelled", "Disconnected request was not cancelled");
            session.gate->check_cancelled(); require_clean(*session.engine);
        });
    }
    test("cancelling a lock waiter does not cancel independent active work", [&] {
        Session session;
        ControlledTask<Response> first(session.gate, [&] { return request(session.port, "POST", "/v1/embeddings", R"({"input":"hello"})", "first-work"); });
        session.gate->await_read();
        ControlledTask<Response> second(session.gate, [&] { return request(session.port, "POST", "/v1/embeddings", R"({"input":"world"})", "second-work"); });
        bool registered = false;
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (std::chrono::steady_clock::now() < deadline) {
            if (request(session.port, "GET", "/v1/requests/second-work").status == 200) { registered = true; break; }
            std::this_thread::sleep_for(10ms);
        }
        require(registered, "Queued request was not registered");
        require(request(session.port, "DELETE", "/v1/requests/second-work").status == 202, "Queued cancellation was not accepted");
        require(second.get().status == 409, "Cancelled lock waiter did not finish independently");
        require(first.result.wait_for(0ms) != std::future_status::ready, "Independent active work was cancelled");
        { std::lock_guard<std::mutex> lock(session.gate->mutex); require(session.gate->cancellations == 0, "One request cancelled another request's I/O"); }
        require(request(session.port, "DELETE", "/v1/requests/first-work").status == 202, "Active cancellation failed");
        require(first.get().status == 409, "Active request did not cancel");
        session.terminal("first-work"); session.terminal("second-work"); require_clean(*session.engine);
        require(request(session.port, "POST", "/v1/embeddings", R"({"input":"hello"})").status == 200, "Engine did not recover after cancellation");
    });
    test("shared admission bounds and cancels retired-generation waiters", [&] {
        auto previous_engine = load_engine();
        auto replacement_engine = load_engine();
        auto limits = previous_engine->configured_runtime_limits();
        limits.inference_queue_capacity = 1;
        previous_engine->configure_runtime(limits);
        replacement_engine->inherit_runtime(*previous_engine);
        auto gate = std::make_shared<Gate>();
        previous_engine->configure_inference_io_for_tests(gate->hooks(), true);
        std::stop_source active_stop, waiting_stop;
        ControlledTask<bool> active(gate, [&] {
            expect_cancel([&] { previous_engine->forward_token(0, 0, nullptr, true, nullptr, active_stop.get_token()); });
            return true;
        });
        gate->await_read();
        ControlledTask<bool> waiting(gate, [&] {
            expect_cancel([&] { replacement_engine->forward_token(0, 0, nullptr, true, nullptr, waiting_stop.get_token()); });
            return true;
        });
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (replacement_engine->scheduler_stats().queued != 1) {
            require(std::chrono::steady_clock::now() < deadline, "Replacement forward bypassed shared admission");
            std::this_thread::sleep_for(1ms);
        }
        bool saturated = false;
        try { replacement_engine->forward_token(0, 1); }
        catch (const InferenceLimitError& failure) { saturated = failure.status == 503 && failure.code == "inference_queue_full"; }
        require(saturated, "Shared queue did not fail closed at capacity");
        waiting_stop.request_stop();
        require(waiting.get(), "Waiting generation did not cancel");
        require(active.result.wait_for(0ms) != std::future_status::ready, "Waiter cancellation stopped retired-generation inference");
        { std::lock_guard<std::mutex> lock(gate->mutex); require(gate->cancellations == 0, "Waiter cancellation reached independent active I/O"); }
        active_stop.request_stop();
        require(active.get(), "Active generation did not cancel");
        gate->check_cancelled();
        require_clean(*previous_engine);
        require_clean(*replacement_engine, false);
        const auto stats = replacement_engine->scheduler_stats();
        require(!stats.active && !stats.queued && stats.admitted == 1 && stats.cancelled_waiters == 1 && stats.rejected == 1, "Shared scheduler lost terminal admission outcomes");
        limits.inference_queue_capacity = 3;
        replacement_engine->configure_runtime(limits);
        require(previous_engine->scheduler_stats().queue_capacity == 3 && previous_engine->runtime_limits().inference_queue_capacity == 3, "Retired generation retained a stale queue policy");
        require(!replacement_engine->forward_token(0, 0).empty(), "Replacement inference did not recover after saturation and cancellation");
    });
    test("scheduler status stays readable during pending native I/O", [&] {
        Session session;
        ControlledTask<Response> active(session.gate, [&] { return request(session.port, "POST", "/v1/embeddings", R"({"input":"hello"})", "scheduler-observation"); });
        session.gate->await_read();
        for (const auto& path : {"/v1/scheduler", "/api/scheduler"}) {
            const auto response = request(session.port, "GET", path);
            require(response.status == 200, "Scheduler status failed while inference held the engine mutex");
            require(extract_json_string(response.body, "policy", "") == "fifo_forward_steps", "Scheduler policy was omitted");
            require(response.body.find("\"active\":true") != std::string::npos, "Scheduler hid active inference");
            require(active.result.wait_for(0ms) != std::future_status::ready, "Status waited for active inference to complete");
        }
        require(request(session.port, "DELETE", "/v1/requests/scheduler-observation").status == 202, "Observed work could not be cancelled");
        require(active.get().status == 409, "Observed work did not cancel");
        session.gate->check_cancelled();
        const auto stats = session.engine->scheduler_stats();
        require(!stats.active && !stats.queued, "Cancelled HTTP work leaked scheduler admission");
        require_clean(*session.engine);
    });
    test("server stop cancels pending native I/O and joins owned work", [&] {
        Session session;
        ControlledTask<Response> active(session.gate, [&] { return request(session.port, "POST", "/v1/embeddings", R"({"input":"hello"})", "shutdown-work"); });
        session.gate->await_read(); session.stop();
        require(active.get().status == 409, "Shutdown did not produce cancellation");
        session.gate->check_cancelled(); require_clean(*session.engine);
    });
#else
    std::cout << "SKIP controlled IOCP completion cases: Windows-only test hooks\n";
#endif
    std::cout << "All " << passed << " inference cancellation cases passed\n";
    return 0;
}
