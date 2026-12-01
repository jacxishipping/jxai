# Native MoE routing: exact by default

Verified December 1, 2026, on the Windows x64 native CPU engine. This corrects
implicit cache-biased expert selection; it is not a claim of complete numerical
parity for every model architecture.

## Policy

The native loader no longer hard-codes the previous `0.08` substitution epsilon.
With the default `cache_route_epsilon: 0`, routing selects the highest K finite
router logits. Cache residency does not change selected expert identities or
their weights. Equal logits use lower expert indices first for deterministic
ordering. Already-selected experts still reuse cached weights normally.

A finite positive epsilon explicitly enables **approximate cache-aware routing**.
An uncached candidate can be replaced by an unselected resident alternative
outside the original top-K if their raw router-logit gap is no larger than that
epsilon. Weights are normalized over the experts actually selected, and each
substitution is counted. This can change activations, tokens, and quality;
epsilon is not a bound on output error, probability error, or quality loss.
A larger epsilon can permit larger substitutions. Choose it deliberately and
compare the actual workload before enabling it.

The setting accepts finite nonnegative JSON numbers. Negative values, strings,
booleans, null, nonfinite values, and structured objects/arrays are rejected.
Zero disables substitutions even for tied logits. Selection also guards empty
K/expert sets, invalid dimensions, null nonempty inputs, and nonfinite logits
before sorting or indexing a selected expert.

Here, exact means cache-independent top-K selection from the supplied router
logits. Model architecture, router-score transforms, quantization, tokenization,
and overall forward-pass parity still require their own validation. This
setting applies only to the native backend, not the optional llama-server bridge.
Standalone native CLI inference and new embedded engines default to exact mode;
embedded callers can opt in through `configure_runtime`.

## Configure a native server

Native servers read `cache_route_epsilon` from `moe_config.json` on startup.
It can also be changed through the authenticated native configuration endpoint:

```powershell
$base = 'http://127.0.0.1:8001'
$headers = @{}
if ($env:MOE_API_KEY) { $headers.Authorization = "Bearer $env:MOE_API_KEY" }
Invoke-RestMethod "$base/v1/config" -Method Post -Headers $headers -ContentType 'application/json' -Body '{"cache_route_epsilon":0.08}'
Invoke-RestMethod "$base/health" -Headers $headers | Select-Object -ExpandProperty moe_routing
Invoke-RestMethod "$base/v1/config" -Method Post -Headers $headers -ContentType 'application/json' -Body '{"cache_route_epsilon":0}'
```

`GET /health` reports the policy separately from cumulative substitution counts:

```json
{
  "moe_routing": {
    "mode": "exact_top_k",
    "approximate": false,
    "cache_route_epsilon": 0
  }
}
```

Positive epsilon reports `approximate_cache_aware` and `approximate: true`.
`runtime_limits.cache_route_epsilon` reports the configured value; existing
`tiers.cache_routed` counts substitutions over the model instance's lifetime.
It need not return to zero when approximation is disabled after prior use.
Dense layers do not use MoE expert substitution.

## Transactional changes and replacement models

A policy switch is a runtime configuration change, not a per-token toggle:

- Active inference leases, including shared/retired-model leases, reject changes
  with HTTP 409 before persistence or policy mutation.
- A successful idle switch clears KV context, so later inference cannot continue
  a cache computed under a different expert-selection policy. Saved conversation
  transcripts are not deleted.
- Invalid values or failed config persistence preserve the previous effective
  runtime setting and tier-manager setting.
- Replacement models inherit the explicit policy as well as the shared KV
  budget. Preparing a candidate does not change existing requests' model/policy.
- Reposting an unchanged setting does not force a context reset.

`LFRUTierManager` also defaults to zero epsilon for direct library callers.
Its explicit initialization argument or setter can enable approximation;
engine callers should use `configure_runtime` to retain lease/persistence guards.

## Local verification

```powershell
cmake -S . -B build -A x64 -DCMAKE_SYSTEM_VERSION=10.0.26100.0 -DBUILD_TESTING=ON
cmake --build build --config Release --target moe_engine pilot_io_tests isa_guard_tests isa_startup_0_tests isa_startup_1_tests verification_contract_tests tier_routing_tests --parallel 4
ctest --test-dir build -C Release --verbose --output-on-failure
$env:MOE_ENGINE_BIN = (Resolve-Path build/Release/moe_engine.exe).Path
$env:MOE_REQUIRE_NATIVE_TESTS = '1'
$env:OMP_NUM_THREADS = '2'
python -m unittest discover -s tests -v
```

Repeat with `Debug` instead of `Release`. Both configurations pass:

| Gate | Result |
| --- | --- |
| Dedicated routing tests | 8,362 checks |
| CTest | 6/6 suites, including I/O, CPU startup, and CLI failure contracts |
| Native built-in verification | 11/11 groups |
| Python/native HTTP regressions | 50 tests |

Cold/warm cache tests cover 32 deterministic logit patterns across two layers
and multiple top-K sizes, ties, identity/weight invariance, hit flags, and counters.
Approximate tests cover gap thresholds independently for each candidate,
substitution identity/normalization, uniqueness, explicit disablement, and
cumulative counters. Native integration tests cover active/shared leases,
persistence failure, and actual tier-policy inheritance. HTTP tests cover exact
startup defaults, explicit startup settings, live enable/disable, invalid values,
precision-preserving serialization, cache reset, persistence, and reload.

Evidence is under `build/backend-investigation/moe-routing/`, including current
Debug/Release build, CTest, native, and Python logs, plus final package records.
The initial routing-test log preserves a corrected test-fixture expectation:
a `0.01` epsilon legitimately permitted a substitution for the second expert;
that boundary now has an explicit positive test as well as a smaller-gap
rejection test. It was not a production algorithm defect.

The separate packaged real-model smoke uses dense Qwen 2.5 1.5B and is a Windows
app/inference regression gate, not trained sparse-MoE accuracy qualification.
Broader trained sparse-MoE parity, memory-pressure and routing-quality benchmarks,
whole-process admission, and genuine native GPU kernels remain open.
