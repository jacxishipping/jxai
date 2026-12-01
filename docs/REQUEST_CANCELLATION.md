# Native request cancellation and terminal outcomes

Implemented and verified locally on Windows on December 1, 2026.
This is a backend reliability milestone, not completion of the full roadmap.

## Scope and triggers

The native CPU backend propagates a per-request `std::stop_token` through
admission, cancellable mutex waits, generation, forward passes, embeddings,
SystemOne classification, procedural image conditioning, and explicit expert
I/O. The optional external llama-server proxy is not covered by this contract.
The image endpoint remains a procedural SVG demo, not trained diffusion.
Model downloads/replacements and configuration are separate management
operations; this milestone does not make those operations interruptible.

Cancellation can originate from authenticated `DELETE /v1/requests/{id}`,
client disconnect during native work, a failed streaming send, or server stop.
The server uses one owned disconnect-monitor thread, not one thread per
request. It polls at a nominal 20 ms interval; scheduling and work boundaries
mean that this is not a cancellation-latency guarantee. Request socket access
is synchronized with terminal-state cleanup so a finished/reused descriptor
is not probed as if it were the old running request.

Existing request authentication, request IDs, per-slot serialization, worker
limits, and model-snapshot isolation are preserved. Clients can supply an
`X-Request-ID`; the server returns the effective ID in `X-JXAI-Request-ID`.
The registry retains at most 512 records and prunes old terminal records;
records may expire or be evicted before five minutes under load.

## HTTP and SSE outcomes

- A cancellation before response headers produces HTTP **409** with
  `{"error":"request_cancelled","message":"The inference request was cancelled."}`.
- If an SSE response has already started, HTTP remains 200, but the server
  sends an explicit `request_cancelled` error event followed by `data: [DONE]`.
  It does not synthesize an ordinary successful `finish_reason: "stop"`.
- Native completion closes cancellation acceptance before success-response
  serialization. A later DELETE returns 200 without changing completed work
  into a cancelled computation. An accepted active cancellation returns 202.
- GET request status preserves phase/progress and adds `http_status`, `error`,
  and `cancellable`. Terminal states are `completed`, `failed`, or `cancelled`.
  Validation/admission/execution failures are not recorded as successful work.
  For SSE failures `http_status` can remain 200; inspect `status` and `error`.
- Progress counts are cooperative checkpoints, not proof that every operation
  of the next token has completed. A cancelled response is not a full result.

`GET /health` reports the implemented native token/disconnect/I/O capabilities
in its `cancellation` object. It does not claim a hard deadline or GPU kernels.

## Native lifetime and correctness rules

`InferenceCancelled` is a typed `InferenceLimitError` with status 409 and code
`request_cancelled`. Native callers can pass a token as the trailing optional
argument without breaking existing call sites. Existing callback-only stopping
with an empty token remains supported for embedded/CLI callers.

Stop checks occur at admission, lock acquisition, token/layer/expert boundaries,
after disk reads, and before publishing a completed forward token. They do not
preempt a CPU matrix kernel already executing. Tokenization and individual
allocation/serialization operations are not arbitrarily interruptible.

Each lookahead-prefetch group owns a linked stop source and all its submitted
futures. Discarding a group requests cancellation and waits for outstanding
futures. Exception unwinding also drains groups before caller-owned state can
be released. A queue-full selected read still falls back synchronously with
the request token. Cancelled reads never fall back to weights or enter cache.

The Windows I/O layer cancels and drains an admitted OVERLAPPED operation
before releasing its buffer/context. An uncooperative physical driver can delay
terminal completion. POSIX checks cancellation around `pread` calls but cannot
promise to interrupt a kernel read already blocked. A queued cancelled job is
resolved when its worker processes or drains it; this is not immediate queue
removal or a deadline scheduler.

An incomplete forward step rolls its KV sequence/history/pages back to its
starting position on cancellation or failure. Completed prefixes remain valid.
Scratch leases release their reservations/pages on unwind. Reservation cleanup
can wait for another thread holding the engine mutex; no fixed release deadline
is advertised. Required expert weights with neither a valid read nor a mapped
fallback cause `expert_read_failed` rather than silently omitting an expert.

## Verification and evidence

`inference_cancellation_tests` compiles a test-only copy of the real native
backend with controlled IOCP completion hooks. Production builds have no hook
switch or test HTTP endpoint. The forced-streaming fixture is synthetic and
is not numerical validation of a trained sparse-MoE model.

All **19 Windows integration cases** pass in Release and Debug. Coverage includes
pre-cancelled native APIs; real pending I/O; discarded prefetch; incomplete-token
rollback and committed-prefix retention; embedding/classifier/image scratch
cleanup; HTTP 409 and terminal SSE errors; disconnects; independent lock waiters;
normal completion and late DELETE; error tracking; missing expert weights; and
server stop/join. The suite passed five additional Release repetitions and
three additional Debug repetitions. Windows-only controlled-completion cases
are explicitly skipped on other platforms, not misrepresented as Linux coverage.

Both configurations also pass all **7 CTest suites**, the **11 native verification
groups**, and **52 Python tests**. CI definitions and the Windows build script
include the new target, but remote CI was not executed locally. This milestone
does not claim fresh HTTP-path sanitizer or physical-driver fault qualification.

Real Qwen2.5-0.5B Q4_K_M now returns typed cancellation instead of the full
embedding after DELETE. The measured post-cancellation completion time was
0.017 s in this one run, versus 38.537 s in the preceding audit; these are
individual observations, not a benchmark or service-level guarantee. Disconnect
cancellation was observed at 0.023 s, and scratch KV pages/leases returned to
zero. Prefill cancellation returned HTTP 409. Real Qwen2.5-1.5B Q4_K_M still
returned `Paris` through native HTTP and the extracted Windows app.

The full Windows SDK build/package gate passed 25 Studio core tests and 10
fixture UI checks. The freshly extracted ZIP passed 11 real-model UI checks.
Its native engine hash and all 531 published Studio file hashes match the
current build; no legacy app, test executable, reference runtime, or model
weights are bundled.

Detailed logs, runtime JSON, package hashes, and the milestone manifest are in
`build/backend-investigation/request-cancellation/`. Re-run the native suite:

```
cmake --build build --config Release --target moe_engine inference_cancellation_tests
ctest --test-dir build -C Release -R "^inference_cancellation$" --verbose --output-on-failure
```

Whole-process memory admission, trained sparse-MoE parity, native GPU compute,
real diffusion, longer lifecycle/pressure stress, signing, and clean-machine
qualification remain open. See [Backend hardening](BACKEND_HARDENING.md).
