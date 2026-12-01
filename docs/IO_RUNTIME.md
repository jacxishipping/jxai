# Native I/O ownership, cancellation, and bounded prefetch

Verified November 29, 2026, on the native Windows x64 build. This milestone
replaces the unsafe asynchronous-file ownership path; it does not complete the
whole engine roadmap or certify arbitrary storage drivers.

## Implemented behavior

`PilotIOEngine` publishes a shared I/O state. Each read takes a stable state
snapshot; initialization and shutdown serialize lifecycle changes. Shutdown
unpublishes the old state, rejects new work, cancels queued prefetches and
in-flight Windows reads, joins owned workers, drains admitted reads, and only
then closes file/completion-port handles. Reinitialization follows the same
order before publishing new handles.

Windows reads use heap-owned operation contexts, not stack `OVERLAPPED`
objects. A dedicated completion thread routes packets to the exact registered
operation and checks the completion key. Submission/registration and shutdown
cancellation share a lock, so cancellation cannot miss a read issued after the
stop transition. Multiple callers can have genuine concurrent file requests;
there is no global mutex held while waiting for a completion.

A read deadline or `std::stop_token` requests `CancelIoEx`, then waits until the
operation's terminal completion has been delivered before returning. This also
handles the race where the kernel finished but its completion packet is still
waiting to be dispatched. Neither the caller's destination nor its operation
context may disappear early. Cancellation requests do not guarantee that a
storage driver stops immediately: a read or shutdown can exceed its configured
timeout while safely draining a slow/stalled driver. This is not a hard
wall-clock service deadline.

The implementation follows the lifetime/completion contracts of Microsoft's
`CancelIoEx`, `GetQueuedCompletionStatus`, and overlapped `ReadFile` APIs. The
port's periodic wakeup also permits orderly completion-worker exit if its
shutdown wake packet cannot be posted; it does not release unfinished reads.

## Bounded prefetch

The previous per-prefetch `std::async` launch/capture of the engine object has
been replaced by owned workers and a bounded FIFO queue. Queued work contains
slice metadata, a cancellation token, and its promise. Futures can outlive the
engine: every queued job receives a terminal value on shutdown, and executing
jobs are joined before state destruction. Worker allocation/read exceptions
are delivered through the future instead of terminating a worker thread.

`PilotIOOptions`, passed to native `init`, controls:

| Option | Default | Accepted values |
| --- | --- | --- |
| `read_timeout_ms` | 10000 | 1-300000 milliseconds per logical read |
| `prefetch_workers` | 2 | 1-8 owned workers |
| `prefetch_queue_depth` | 32 | 1-256 queued jobs, in addition to active workers |

These are native initialization options, not newly invented live JSON-config
fields. Saturation returns a ready future with `IOReadStatus::QueueFull`; the
transformer retries a selected rejected prefetch synchronously, rather than
treating queue pressure as valid/missing weights. Other statuses distinguish
success, uninitialized state, invalid range, cancellation, timeout, and real
read failure. Existing callers must still check `StreamedExpertWeights.ok`.

Queue limits bound job/thread counts, not total process RSS or all returned
weight buffers. Completed results held by callers, large expert matrices,
model weights, KV pages, and activations need their own memory accounting.

## Correctness and diagnostics

- Nonempty reads on an uninitialized/closed engine fail; null destinations,
  offset overflow, and out-of-file slices fail before allocating expert data.
- File sizes and offsets remain 64-bit. Windows transfers are chunked to avoid
  narrowing an arbitrary `size_t` request to a single `DWORD` length.
- Actual short/truncated reads never become successful expert weights. A
  following read cannot consume an earlier request's completion accidentally.
- Each mirror is benchmarked through its own handle instead of repeatedly
  probing drive zero. Both comma/semicolon `MODEL_MIRROR` separators work.
  Startup probes can hit the OS file cache; their throughput is not a sustained
  physical-disk or NVMe benchmark. Content identity of mirrors is **not** yet
  verified; use only trusted byte-identical mirrors.
- The `io` object in `GET /health` exposes successful/failed/timed-out/cancelled admitted reads,
  active/pending reads, queued/active/rejected prefetches, and worker/queue limits.
  Rejected pre-admission guard calls need not increment admitted-read counters.
  `bytes_streamed` counts delivered bytes, including partial/ultimately discarded
  reads. Startup probe counters are reset. Legacy `tiers.io_ops` counts completed
  successful logical read requests, not physical device IOPS.
- Shutdown unpublishes diagnostics along with the old state; counters are per
  initialized state, not persistent totals across reloads. GPU compute,
  DirectStorage DMA, and BypassIO remain unimplemented native capabilities.

POSIX uses the same owned state/worker lifecycle and loops `pread` for short
reads/EINTR. Its cancellation/deadline checks are between kernel reads; it does
not claim to interrupt an already blocking `pread`. The current local runtime
verification is Windows, not a Linux execution result.

## Verification

`tests/pilot_io_tests.cpp` is a separate CTest target with no model download:

```
cmake --build build --config Release --target moe_engine pilot_io_tests
ctest --test-dir build -C Release -R "^pilot_io_lifecycle$" --verbose --output-on-failure
```

At the initial I/O ownership milestone, all **15 Windows I/O cases** passed
in Release and in a separately built MSVC AddressSanitizer profile. Coverage includes 800 concurrent exact-byte reads per
suite run, valid offsets beyond 4 GiB using a genuinely sparse file (not a 4 GiB
RAM buffer), mirror association, short reads, prefetch payloads, futures surviving
owner destruction, concurrent read/reinit races, old-generation drain, and
repeated Win32-handle accounting. Windows-only gates delay delivery of real
regular-file completions to verify timeout/stop/shutdown retention and deterministic
queue saturation. Test hooks are compiled only into the test target.

Before the large-offset case was added, the 14-case lifecycle suite also passed
50 Release repetitions and 10 AddressSanitizer repetitions. The final 15-case
suite then passed both profiles. ASan validates instrumented user-space code;
these gates do not simulate a physically stalled kernel storage driver or
constitute a long-duration disk/driver stress qualification.

The final engine also passed all 11 built-in native checks, 42 Python
regressions, and 11 real-model WinUI smoke checks (`Paris`). The downloaded
Qwen2.5-1.5B Q4_K_M still matches the previously recorded independent reference
answer/usage for the ten-fruit prompt at penalties 1.0/1.1 (**28/43/71** tokens).
Concurrent 1536-dimensional embeddings and replacement with the 896-dimensional
Qwen2.5-0.5B model passed. Dense-model acceptance is not a sparse-MoE throughput
benchmark.

Evidence and final package metadata are in `build/io-lifecycle/latest.json`;
`real-latest.json` points to the current-binary real-model report. CI and Windows
release definitions now build/run the I/O test target; sanitizer CI also includes
it. Workflow definitions were updated, but remote jobs were not executed locally.

Subsequent milestones added verified mirrors, Unicode paths, and the baseline
Windows CPU gate. The latest Release and Debug runs pass all 19 current I/O
cases plus 19 end-to-end inference cancellation cases. HTTP tokens now reach
native expert reads, and discarded prefetch is cancelled/drained; see
[Native request cancellation](REQUEST_CANCELLATION.md). These new HTTP-path
checks do not inherit the older I/O-only ASan qualification.

Remaining work includes whole-process memory admission, longer concurrent
sparse-MoE and physical-driver fault testing, additional sanitizer/toolchain
coverage, and actual unsupported-CPU hardware checks. See
[Backend hardening](BACKEND_HARDENING.md) for the broader roadmap.
