# Paged KV memory and live limits

Verified on November 29, 2026, with the native x64 CPU engine. This is bounded
KV-payload allocation, not a whole-process memory or production-readiness claim.

## Storage and admission

`KVCacheSlot` uses separate physical blocks, each holding 16 tokens of FP16 keys
and values for every transformer layer. Slot creation allocates no KV payload.
The payload size per block is:

```
n_layers * kv_dim * 16 * 2 (K and V) * 2 bytes
```

Generation reserves its worst-case prompt/output context before streaming
headers are sent. With context compaction enabled, that reservation is capped
at the effective context limit. Reservations protect pages through nested
native/server calls; unused capacity is trimmed when the last lease finishes.
Clearing an idle slot releases its pages. Embedding, SystemOne, and procedural
image-conditioning scratch slots release their pages after the operation.
Failed multi-page reservations roll back all newly acquired pages.

All user/scratch slots and current/retired model snapshots share both a block
limit and a byte limit. A model replacement cannot silently acquire a second
full KV budget. The startup snapshot is scoped to initialization so it does not
pin the original model and its pages for the lifetime of the server. Accepted
requests retain their original model, including queued scratch operations.

There is no automatic native idle-slot eviction or continuous-batching scheduler.
Idle chat pages remain cached until clear, a limit change, or model retirement.
The optional browser client uses LRU slot assignment within `active_slots` and
keeps conversation transcripts separately. Engine forwards still serialize on
the existing engine mutex; this change does not promise greater throughput.

## Configuration contract

Native `serve` reads these values from `moe_config.json` at startup. Authorized
`POST /v1/config` updates them while the server is running:

| Field | Accepted values | Meaning |
| --- | --- | --- |
| `active_slots` | Integer 1-64 | User slot IDs are 0 through this value minus 1; scratch slots are separate |
| `max_context` | Integer 256-262144 | Effective limit is also capped by the loaded model's native KV capacity |
| `paged_attention_blocks` | Integer 1-65536 | Shared maximum number of physical blocks |
| `kv_cache_memory_mb` | Integer MiB, minimum 1 | Shared KV-payload bytes; no more than half detected physical RAM |

Without overrides, runtime defaults are 64 user slots, context 32768, 2048
blocks, and up to 1 GiB of KV payload; initial available RAM can lower the byte
default. A repository configuration may override those defaults. Missing RAM
detection uses a conservative fixed validation ceiling.

Changing runtime limits rejects with HTTP 409 while any inference lease is
active, including a request using a retired model. Sampler-only persistence
with unchanged runtime limits does not reset caches. Changed limits clear idle
KV caches, not conversation files. Unknown existing configuration fields and
stored authentication/CORS settings are preserved.

Persistence happens before runtime mutation. Windows replacement uses
`MoveFileExW` with replacement/write-through flags; other platforms use rename.
A persistence failure leaves runtime settings and caches unchanged. Model
selection and network changes remain restart-dependent. Temperature/top-p
sampling is request-scoped: send the desired values with inference requests.
Native KV configuration is not applied to an external llama-server upstream.

## Errors and telemetry

- HTTP 400: malformed/out-of-range limits, disabled user slot, or over-context input.
- HTTP 503 `kv_cache_exhausted`: page or byte admission failed. For generation,
  this is returned as JSON before SSE response headers, not a misleading empty
  successful stream. Reduce the request, clear idle slots, or raise safe limits.
- HTTP 409 `runtime_busy`: limits cannot change while inference is active.
- HTTP 500 `config_write_failed`: atomic configuration persistence failed.

`GET /health` exposes `runtime_limits`, including the effective context and byte
budget. Its top-level `active_slots` counts nonempty/reserved user slots, not
scratch maps or the configured maximum.

`GET /v1/slots` retains its `paged_block_manager` object. Per-slot
`pages_allocated`/`memory_bytes` and manager `used_blocks`/`memory_bytes` describe
the current model's actual KV payload. `global_used_blocks` and
`global_memory_bytes` include retired snapshots; `global_block_limit`,
`memory_budget_bytes`, and `free_blocks` describe admission headroom. Blocks
from different models can have different byte sizes, so current-model totals
need not equal current-plus-retired usage plus headroom. `active_leases` counts
internal reservations, not HTTP requests; one chat can hold nested leases.

Model weights, activations, token histories, allocator/bookkeeping overhead,
I/O buffers, and replacement-model staging are **not** counted in KV payload.
A model load or inference can therefore still fail from host memory pressure.
Context compaction retains sinks/recent tokens but is not equivalent to an
uncompacted full-context model evaluation. No GPU kernels or real diffusion
backend were added by this change.

## Verification and evidence

- MSVC Release build and all 11 built-in native checks passed. The native guard
  suite now checks block boundaries, shared block/byte exhaustion, partial
  reservation rollback, exact cross-page K/V compaction payloads, page release,
  active leases, slot admission, and persistence-failure ordering.
- Python regression suite: 42 passed, including 24 native HTTP cases. Tests use
  isolated working directories, configuration files, and owned processes.
- Studio core: 25 passed. Native WinUI: 11 real-model smoke checks and 10
  transport-fixture checks passed; the real model answered `Paris`.
- Optional web client: TypeScript/Vite production build passed; eight offline
  checks passed. Five optional live web checks were skipped because their
  default model path was absent; native real-model checks below are separate.
- The downloaded Qwen2.5-1.5B-Instruct Q4_K_M GGUF matched the independent
  llama-server b12847 CPU reference for the tested ten-fruit prompt, at penalties
  1.0 and 1.1: exact text and prompt/completion/total usage **28/43/71**.
- A 1 MiB KV budget rejected buffered and streaming requests with HTTP 503 and
  zero leaked pages/leases. A longer real-model stream survived replacement
  with Qwen2.5-0.5B while the shared budget held 20 old-model blocks (9,175,040
  payload bytes). Runtime changes returned 409 before and after replacement.
  After the old stream completed, all retired pages/leases reached zero; the
  new model returned 896-dimensional embeddings and freed its scratch pages.

Local evidence is under `build/kv-paging/`; `real-latest.json` points to the
successful real-model report. Final release metadata is in `latest.json`.
Reference tooling and model weights are not bundled into the Windows release.
These are focused acceptance checks, not broad architecture/quality benchmarks,
long-running stress qualification, a Linux runtime pass, or a security audit.
Remaining risks and priorities are listed in [Backend hardening](BACKEND_HARDENING.md).
