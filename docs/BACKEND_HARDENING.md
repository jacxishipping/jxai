# Backend hardening and enhancement status

Updated December 1, 2026. This records an implemented reliability milestone,
not a claim that the entire advanced-engine roadmap is complete.

## Implemented in this milestone

### Native cancellation and truthful terminal outcomes

HTTP cancellation now propagates through native admission/lock waits, forward
passes, embeddings, classification, procedural image conditioning, and expert
I/O. An owned monitor detects disconnects during computation. Prefetch groups
cancel/drain their futures, incomplete tokens roll back, and scratch leases
release their pages. Missing required expert weights fail closed instead of
silently skipping computation.

Cancelled work returns HTTP 409 before headers or an explicit terminal SSE
error after streaming starts. Failed requests are recorded as failed, not
completed; request status includes the actual HTTP status, error code, and
whether cancellation can still be accepted. A completion gate prevents a late
DELETE from relabelling already-computed successful work.

Release and Debug each pass 19 new cancellation cases, all 7 CTest suites,
11 native verification groups, and 52 Python tests. Five extra Release and
three extra Debug repetitions pass. Real Qwen probes confirm cancellation,
zero scratch KV leaks, and an unchanged `Paris` answer. The SDK build/package
gate and an extracted-ZIP real-model WinUI run also pass. These are bounded
local checks, not a hard cancellation deadline, a trained sparse-MoE parity
claim, or completed resource/sanitizer/clean-machine qualification. See
[Native request cancellation](REQUEST_CANCELLATION.md) for scope and evidence.

### Transactional model replacement

The HTTP server now prepares a replacement in a separate engine instance.
It publishes that instance only after a complete successful load. Missing,
invalid, or incompatible files leave the working model unchanged. Concurrent
load requests receive HTTP 409 while another replacement is being prepared.

Each request retains a shared model snapshot until it finishes. A replacement
cannot change that request's tokenizer, weights, architecture, or KV state
between tokens. The CLI transfers ownership to the server so retired models
can be released after their final request completes. Current and retired models
now share one physical KV-page budget, including requests already in progress.
Model weights and other working memory are outside that budget; whole-process
admission control remains future work.

The reference-taking C++ server constructor is retained for embedded callers.
Those callers must keep the borrowed engine alive and must not call its
`load_model` or `unload` while the server is using it. Concurrent replacement is
the HTTP server's responsibility, not a thread-safe native-engine reload API.

### Isolated scratch operations

Embeddings, SystemOne decisions, and procedural image conditioning now each
hold a per-engine operation mutex across reset, prefill, and result collection.
Per-token locking alone did not protect their shared scratch KV slots.
Independent operation types retain distinct slots. User chats remain serialized
per conversation slot rather than across all requests.

### Request security and correctness

- Disallowed browser origins are rejected on actual requests, not only OPTIONS.
- Same-origin requests and explicitly configured CORS origins continue to work.
- Loopback listeners reject untrusted Host authorities to limit DNS rebinding.
- Nonempty POST/DELETE bodies require `application/json` before JSON parsing.
- HTTP framing recognizes field names only at line starts, rejects duplicate
  Content-Length and security-sensitive headers, and checks the entire length.
- Static/model containment resolves existing symlinks and Windows junctions
  before enforcing the root boundary. Existing outside-root links are rejected.
- An unloaded native inference endpoint returns 503 instead of a successful
  empty response.
- Worker exceptions are contained; server shutdown waits for active workers
  and requests cancellation of registered work.

API-key protection and loopback-by-default binding remain enabled as before.
Canonical path checks do not replace filesystem permissions or handle-based
protection against a local writer racing directory replacements. Do not grant
untrusted users write access to the model or public-asset directories.

### Embedding batches and telemetry

The float embedding endpoint accepts a string or 1-64 nonempty strings, returns
one indexed embedding per input, validates the complete batch, and calculates
usage from tokenizer counts. Mixed-type arrays, unsupported dimensions/formats,
and over-context inputs are rejected rather than silently ignored or truncated.
Base64 encoding and token-ID arrays are not implemented.

KV slots now allocate real 16-token FP16 K/V pages rather than full-context
vectors. Empty slots have zero KV payload; counters track actual pages and the
shared byte/block budget. See [Paged KV memory and live limits](KV_RUNTIME.md)
for admission, configuration, accounting scope, and verification. Native Windows
IOCP file reads no longer advertise unimplemented BypassIO or DirectStorage DMA support.
CLI help exits without loading or forging a model, and fixture generation
supports a plain relative output filename without a filesystem exception.

### Correct repetition sampling and generation accounting

An independent real-model comparison identified a decoding defect: the old
sampler applied the repetition penalty again for every occurrence of a token
in recent history. This compounded the penalty and caused a ten-fruit request
to produce empty numbered items and an incomplete answer.

The sampler now applies the penalty once per distinct token in its 64-token
window. Tokenizer-specific hardcoded exemptions were removed. Native unit
assertions cover repeated positive/negative logits and arbitrary token IDs.

Buffered chat and tool responses use actual generation counters, including
sampled model stop tokens, instead of character-count estimates. Responses
that exhaust their token budget report `finish_reason: length`; streamed
terminal chunks use the same finish-reason decision.

The synthetic transport fixture was also corrected: its old token basis
aliased every 128 IDs, and its output classifier accumulated a disproportionate
think-token score. It had depended on the broken compounded penalty to escape
a hidden-token loop. Structured transition tokens now have separate channels,
and many-to-one classifier rows are normalized. The native gate explicitly
requires visible output, reasoning and EOS under unpenalized greedy decoding;
cancellation still must stop after exactly one callback. Regenerate older
forged fixtures when testing the corrected sampler. This fixture repair does
not modify any downloaded real-model weights.

### Verified mirror admission and Unicode paths

Optional model mirrors are read through the actual opened handles and admitted
only after a complete SHA-256 comparison with the primary. Wrong-size, unreadable,
and content-mismatched candidates are rejected while the healthy primary remains
available; health reports verification counts and the primary digest. Windows
model handles deny write-sharing while mapped, and environment paths are read as
UTF-16 before conversion to validated UTF-8.

The follow-up audit also corrected Windows Unicode conversions in model loading,
HTTP static SPA fallback/catalog paths, and optional llama-server discovery. A
SafeTensors directory or shard set now initializes disk I/O from its resolved
primary shard, rather than trying to open the directory as a file. Multi-shard
size and identity are computed across every loaded shard.

Ollama-compatible `/api/tags` derives byte size, modification time, SHA-256,
format, architecture, parameter label, and quantization from the active model.
For sharded SafeTensors, the digest covers the ordered shard bytes; for a
single-file model, the digest is computed from the opened-file identity already
verified by model I/O or from its mapped contents.

### Owned Windows I/O and bounded prefetch

The IOCP path now owns pending operation contexts and routes completions by
identity, rather than returning from a stack-based pending read after timeout.
Timeouts/stop tokens cancel and drain before caller buffers can be released.
Shutdown and reinitialization reject new work, resolve queued futures, cancel
and drain active reads, join owned workers, and then close handles. Prefetch
uses a bounded queue/worker pool instead of unbounded engine-capturing async
threads. Queue-full selected experts receive synchronous fallback.

`GET /health` exposes actual queue/read counters and capacities in its `io` object. The new
CTest target passes 15 Windows I/O cases in Release and MSVC AddressSanitizer,
including delayed completion/cancellation, shutdown, concurrent lifecycle
changes, handle accounting, and sparse-file offsets above 4 GiB. The earlier
14-case suite also passed 50 Release and 10 ASan repetitions. Full contracts,
evidence scope, and known limitations are in [Native I/O runtime](IO_RUNTIME.md).
This does not promise a hard deadline for an uncooperative storage driver.
Native HTTP-to-I/O token propagation is now implemented and verified in the
[request cancellation follow-up](REQUEST_CANCELLATION.md).

### Baseline Windows CPU startup gate

The MSVC engine now enters through a separate SSE2-baseline gate before CRT
initialization. It checks AVX2, FMA, F16C, XSAVE/OSXSAVE, and XCR0 XMM/YMM state
before any engine C++ static initialization. Unsupported machines receive a
clear stderr diagnostic and exit code 1, rather than entering AVX2-compiled
engine code. This is rejection, not a scalar-only Windows fallback.

Release and Debug CTest runs pass 94 CPU/probe checks, two executable startup
cases (including rejection before a global constructor can run), and all 19 I/O
cases. Baseline-object disassembly contains no AVX instructions or CRT
initializer sections in either configuration. CI and the local Windows build
script build and run the added tests. See [Windows CPU gate](WINDOWS_CPU_GATE.md)
for the implementation contract, commands, evidence, and test limitations.

The Release engine passes its 11-part built-in suite and all 46 Python tests.
The full Windows build script also passes 25 Studio core tests and the 10-check
transport UI smoke. Real Qwen 2.5 1.5B inference returns `Paris` through both the
HTTP API and native WinUI streaming (11 UI checks); model metadata and full-file
SHA-256 match. That audit exposed a stale Debug KV-slot expectation and older
checks disabled by `NDEBUG`; both are repaired in the December 1 follow-up below.

### Always-on native verification

The empty-slot failure was in the verification harness, not the engine's active
slot accounting. Empty lazy slots correctly consume neither an active slot nor
physical KV pages. The updated test explicitly checks empty-slot diagnostics,
first-token activation, one-block allocation, reset/release of local and shared
budgets, context isolation, metadata deletion, and repeated deletion. It does
not change the runtime's admission policy to satisfy an obsolete assertion.

All remaining `assert` calls in the CLI verification harness are replaced by
always-on runtime requirements. Quantization tolerances, RMSNorm, RoPE, model
parsing, routing, scores, SVG preview output, and I/O checks now execute in
Release too. PILOT initialization failure is a test failure, not a silent skip.
Numbered progress labels now agree with the eleven verification groups, and
the success banner no longer claims that a passing test proves zero defects.

A new subprocess fixture uses the production CLI entry wrapper to prove that a
true requirement exits 0 and a false requirement reports a diagnostic and exits
1, in both Debug and Release. Both configurations pass all eleven native groups,
all five CTest suites, and all 46 Python tests. Windows CI now includes Debug
native verification; Linux sanitizer and Windows release build target lists
include the new failure-contract fixture. These workflow edits are local work,
not a claim that a GitHub-hosted run has already completed. Contracts and local
evidence are recorded in [Native verification](NATIVE_VERIFICATION.md).

### Exact-by-default MoE expert routing

The loader previously hard-coded a nonzero cache-substitution tolerance. The
native engine now selects exact top-K router logits by default, regardless of
resident experts, with lower expert indices breaking equal-logit ties.
Approximation requires an explicit positive `cache_route_epsilon` in native
configuration; zero restores exact selection. The option is validated, persisted,
reported in `/health`, and inherited by replacement models.

Routing changes use the same transactional runtime path as KV limits: active
or retired-model leases reject changes, failed persistence preserves the old
policy, and a successful idle switch clears prior KV context. This avoids
mixing context computed under different routing policies. Existing expert-cache
hits still work in exact mode; only identity substitutions are disabled.

Both Debug and Release pass 8,362 dedicated routing checks, all six CTest
suites, all eleven native verification groups, and all fifty Python tests.
The routing suite covers cold/warm cache independence, deterministic ties,
normalized probabilities, explicit epsilon thresholds and substitution counters,
zero-sized inputs, and invalid dimensions/nonfinite values. Native integration
also checks policy propagation, failed persistence, live/shared leases, and
model inheritance. See [MoE routing contract](MOE_ROUTING.md) for commands and
limitations; this does not establish trained sparse-MoE numerical parity across
every architecture.

### Follow-up regression and release verification

The follow-up backend audit used MSVC Release and Windows SDK 10.0.26100 on
November 29, 2026. The expanded Python suite passes 46 tests, including Unicode
model/catalog paths, llama-server path discovery, SafeTensors directory/shard
loads, and model-tag size/digest correctness. Native built-in tests pass 11/11;
the dedicated I/O suite passes 19/19. The 19-case I/O suite also passed under
MSVC AddressSanitizer and ten repeated Release runs during this audit.

The real Qwen 2.5 1.5B model answers the checked prompt with `Paris`. Its
`/api/tags` size and SHA-256 match the 1,117,320,736-byte file; reported metadata
is GGUF/Qwen2/1.8B/Q4_K_M. WinUI real-model streaming passes 11 checks. The
Windows ZIP is rebuilt after the engine build: the bundled engine hash matches
exactly, native Studio is present, no legacy executable is packaged, and model
weights are not bundled. Full gate logs and hash records are under
`build/backend-investigation/`.

## Verification performed locally

MSVC Release, C++20, Windows SDK 10.0.26100, x64, November 29, 2026:

| Gate | Result | Scope |
| --- | --- | --- |
| Native build | Passed | Updated C++ engine; no new compiler warnings in final build |
| Python suite | 42 passed | 18 existing tests plus 24 native HTTP regressions, including paged-memory limits |
| Built-in native suite | 11 passed | Loader, math, tokenizer, forward pass, parser and related checks |
| Dedicated Windows I/O suite | 15 passed | Release and MSVC ASan; separate ownership, cancellation, queue and large-offset tests |
| Studio core suite | 25 passed | Managed core contracts and local persistence |
| WinUI real-model smoke | 11 passed | Navigation, themes, owned engine, streaming, bindings, export and persistence |
| WinUI transport-fixture smoke | 10 passed | Corrected deterministic fixture, isolated state, native streaming |
| Real-model backend acceptance | Passed | Inference, failed/successful reload, concurrent and batched embeddings |
| Independent same-model comparison | Passed | Exact answer and usage matches at penalties 1.0 and 1.1 on the tested longer prompt |
| Paged-memory real-model acceptance | Passed | Byte-budget rejection before SSE headers, live/retired request guards, old-model page release |
| Optional web client | Passed | TypeScript production build; 8 offline checks passed, 5 optional live checks skipped |

The HTTP regressions cover missing/corrupt loads preserving the active model,
successful replacement resetting slots, concurrent embeddings during reload,
batch cardinality and usage, malformed input, origin/Host/media-type policy,
framing ambiguity, API keys, Windows junction containment, actual KV allocation,
capability flags, and side-effect-free CLI help. They also check measured
chat usage and token-limit finish reasons. Paged-memory cases cover lazy
allocation, trimming and clearing, admission failure rollback, strict runtime
configuration, startup/reload persistence, scratch release, and the initial
model snapshot not pinning retired pages.

Both Linux and Windows CI jobs now run the native HTTP regressions after
building the engine. The remote CI jobs and Linux runtime were not executed
from this Windows workstation. The native suite's POSIX SIGPIPE case is skipped
on Windows; an 11-test native pass is not a universal defect-free guarantee.

### Real model, not a transport fixture

- File: `models/real/qwen2.5-1.5b-instruct-q4_k_m.gguf`
- Size: 1,117,320,736 bytes.
- SHA-256: `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
- Backend: native CPU, four OpenMP threads for the backend acceptance probe.
- Answer before replacement tests: `Paris`.
- Answer after two rejected replacements: `102` for 17 multiplied by 6.
- Two parallel 1,536-dimension embeddings matched their sequential baselines
  exactly in the serialized JSON values (maximum absolute difference 0.0).
- A two-input batch returned both matching embeddings.
- Successful replacement with the same real model followed by inference:
  `Paris` again.
- The separate native WinUI streaming test also displayed and saved `Paris`.

These are functional acceptance checks, not a broad accuracy benchmark,
embedding retrieval-quality evaluation, or representative throughput test.
An instruction-tuned language model's mean-pooled hidden states are not a
validated substitute for a dedicated embedding model.

### Independent comparison and active-stream handoff

A separate CPU reference runtime was downloaded into the ignored build tree,
not installed into the production runtime or distributable. Its official
GitHub release asset digest was verified before execution. Provenance is in
`build/reference/llama-b12847/provenance.json` (build 12847, commit e18d1b215).

Using the identical real 1.5B GGUF, four CPU threads, greedy decoding, an
explicit system message and a 96-token limit, both tested repetition penalties
(1.0 and 1.1) now produce the same complete ten-fruit answer as the reference.
Both also agree on 28 prompt, 43 completion and 71 total tokens. Tokenization
of the checked ChatML prompt matched all 28 reference IDs. These two cases do
not prove full numerical parity across prompts, architectures or quantizers.

A separate handoff check replaced the real 1.5B model with the real 0.5B model
while a 1.5B response was actively streaming. The old request reached its
terminal event using only the old model identity; subsequent inference used
the new model and its 896-dimension embeddings. Two simultaneous load requests
returned 200 and 409, confirming the load-admission guard. That handoff check
preceded the later sampler correction, so its old response is lifecycle
evidence, not a quality benchmark for the corrected sampler.

Local evidence is retained under `build/backend-hardening/`; its `latest.json`
points to the native, core, real-model and WinUI smoke artifacts. HTTP regression
logs are under `build/native-server-tests/`. All test servers and generated
state are isolated from the user's saved conversations and settings.

## Re-running regression tests

Build the native engine first, then run from the repository root:

```powershell
$env:MOE_ENGINE_BIN = (Resolve-Path build/Release/moe_engine.exe).Path
$env:MOE_REQUIRE_NATIVE_TESTS = '1'
python -m unittest discover -s tests -v
```

On Linux, set `MOE_ENGINE_BIN` to the absolute `build/moe_engine` path and
`MOE_REQUIRE_NATIVE_TESTS=1` before invoking the same unittest command with
`python3`. Without a built engine, native HTTP tests skip unless explicitly
required. The small generated model is deliberately a transport fixture;
it is not evidence of real-model quality or performance.

For real-model native UI verification:

```powershell
powershell -File scripts/test_windows_studio.ps1 `
  -ModelPath models/real/qwen2.5-1.5b-instruct-q4_k_m.gguf `
  -Prompt 'What is the capital of France? Reply with the city name only.' `
  -ExpectedResponse Paris
```

## Remaining advanced-engine work

The overarching enhancement goal remains open. Highest-priority engineering
work, with evidence required before calling it complete:

1. **Whole-process resource management.** Physical paged KV storage and live
   slot/context/page/byte limits are implemented and tested. This is not a
   process-RSS limit: model weights, activations, metadata, I/O buffers, and
   temporary model staging still require separate admission accounting. Add
   longer pressure/cancellation soak tests, idle-page eviction policy, and
   fair scheduling before enabling high parallelism on large models.
2. **Broader numerical parity and decoding.** Compare logits, tokenization,
   RoPE, quantization kernels, sampling, speculative decoding, and chat templates
   against an independent reference across supported real architectures. Exact
   cache-independent routing and explicit approximate opt-in are now implemented;
   trained sparse-MoE cross-runtime parity still needs broader coverage. Extend measured
   usage checks to reasoning, tools, continuation, speculative decoding, and
   model-specific stop handling. Add longer correctness and soak tests, not
   just smoke prompts.
3. **Windows I/O and portability.** Owned cancel-and-drain IOCP lifetimes,
   bounded prefetch, content-verified mirrors, and the tested Unicode paths now
   pass focused regressions, including native HTTP-to-I/O cancellation. Still
   exercise physical driver faults and longer sparse-MoE cancellation/pressure
   workloads, and validate additional toolchains and actual unsupported-CPU
   machines. The MSVC startup gate is implemented and tested with synthetic
   feature/probe inputs and executable startup sentinels; it does not replace
   physical non-AVX2 hardware coverage or add a scalar Windows fallback.
4. **Genuine accelerator integration.** Native Vulkan currently detects devices
   but does not execute transformer kernels. GPU inference uses the optional
   separate llama-server bridge. DirectStorage/BypassIO require actual
   implementation and capability tests before they can be advertised. Refresh
   and verify the optional-runtime downloader: its legacy b5758 release lookup
   returned 404 during this investigation. The reference runtime above is
   isolated validation tooling, not a repair of that production fetch script.
5. **Real image generation.** The current synthesizer produces procedural SVG
   artwork conditioned on language-model outputs. It is not a trained diffusion
   model. Integrate and test an actual image backend, or expose it explicitly
   as a procedural demo rather than implying photorealistic generation.
6. **Release qualification.** Longer concurrent/cancellation/reload stress tests,
   sanitizer coverage for HTTP lifecycle paths, performance and memory budgets,
   accessibility/manual visual QA, signing, and clean-machine installation tests.


Do not expose the native server publicly or claim production-grade resource
isolation on the strength of this milestone alone.
