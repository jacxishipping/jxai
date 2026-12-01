# Always-on native verification

Verified December 1, 2026, on Windows x64 with MSVC and Windows SDK 10.0.26100.
This improves verification fidelity; it does not finish the engine roadmap.

## Repaired failure

`active_slot_count()` intentionally counts user slots that contain context or
hold an inference reservation. Creating an empty lazy slot does neither and
allocates no physical KV pages. The older built-in test incorrectly expected
that operation to raise the active count, so Debug aborted. Release hid the
mistake because `assert` was disabled by `NDEBUG`.

The test now checks the actual lifecycle without changing production slot
accounting:

1. Empty slot creation leaves active counts and physical page usage unchanged.
2. Diagnostics include the empty slot with zero tokens, pages, and bytes.
3. Its first forward pass produces vocabulary logits, activates one slot, and
   allocates exactly one physical KV block.
4. Reset releases the tokens, active-slot usage, and local/shared page budget.
5. Operations on the second slot preserve the first slot's token context.
6. Deletion removes its metadata; repeated deletion reports no removal.

## Release checks cannot disappear

The CLI harness uses `verification_require` from `include/verification.h`
instead of C assertions. A failed requirement throws a descriptive exception;
the production CLI entry wrapper reports it on stderr and returns exit code 1.
Successful requirements return normally. This behavior is independent of
`NDEBUG`; no compiler flags are changed to artificially enable assertions.

Former assertion checks for quantization/dot tolerances, RMSNorm, RoPE, model
parsing, speculative output, routing, SystemOne scores, procedural SVG previews,
and I/O now run in Release. Existing explicit runtime checks remain intact.
PILOT initialization errors now fail the test rather than skipping that block.
The output uses eleven consistent progress labels, and a green test no longer
claims that the entire engine has zero defects.

`verification_contract_tests` is a separate test-only executable using the same
requirement helper and `src/main_entry.cpp` as production. CTest starts it with
a passing and a failing condition and checks exit status and failure diagnostics.
It exposes no failure-injection option in the production engine and is not
included in the Windows ZIP.

## Reproduce

```powershell
cmake -S . -B build -A x64 -DCMAKE_SYSTEM_VERSION=10.0.26100.0 -DBUILD_TESTING=ON
cmake --build build --config Debug --target moe_engine pilot_io_tests isa_guard_tests isa_startup_0_tests isa_startup_1_tests verification_contract_tests tier_routing_tests --parallel 4
ctest --test-dir build -C Debug --verbose --output-on-failure
$engine = (Resolve-Path build/Debug/moe_engine.exe).Path
$env:OMP_NUM_THREADS = '2'
New-Item -ItemType Directory -Force -Path build/debug-native-verification | Out-Null
Push-Location build/debug-native-verification
try { & $engine test; if ($LASTEXITCODE -ne 0) { throw 'Native verification failed.' } }
finally { Pop-Location }
$env:MOE_ENGINE_BIN = $engine
$env:MOE_REQUIRE_NATIVE_TESTS = '1'
python -m unittest discover -s tests -v
```

Repeat with `Release` in place of `Debug`. Run the built-in command from a
scratch directory because it creates local model fixtures. No downloaded model
is needed for the deterministic native suite. Real-model acceptance is a
separate gate; synthetic fixtures are not evidence of language-model quality.

The Windows build script also builds the new fixture and runs it through CTest.
Windows CI adds a Debug native build, CTest, and built-in run. Existing Linux
sanitizer and Windows release jobs build the new fixture before CTest. These
are workflow changes, not evidence of a completed remote CI run.

## Local evidence and scope

The original repair records are in `build/backend-investigation/native-verification/`.
The subsequent same-day [routing follow-up](MOE_ROUTING.md) records under
`build/backend-investigation/moe-routing/` provide the current counts below:

| Gate | Debug | Release |
| --- | --- | --- |
| Native build | Passed, no compiler/linker warnings | Passed, no compiler/linker warnings |
| Built-in native verification | 11/11 groups passed | 11/11 groups passed |
| CTest | 6/6 suites passed | 6/6 suites passed |
| Python/native HTTP regression suite | 50 passed | 50 passed |

The six CTest suites cover 19 I/O lifecycle cases, 94 CPU/probe checks, 8,362
MoE routing checks, startup admission/rejection before engine initialization,
and the verification success/failure contract. Test-only subprocesses exercise controlled conditions; they
do not prove behavior on physical unsupported-CPU hardware or every platform.
The broader numerical-parity and whole-process-resource work remains open.

The JSON result, package-verification record, build/CTest/native/Python logs,
and package real-model UI log preserve the exact current binary identity and
verification scope. Earlier `isa-*` logs and `isa-milestone.json` in the parent
directory describe the preceding CPU-gate milestone and are historical records.
