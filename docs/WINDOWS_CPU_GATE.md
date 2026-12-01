# Windows CPU startup gate

Verified November 30, 2026, using MSVC x64 and Windows SDK 10.0.26100.

## Contract

The MSVC inference engine is compiled with `/arch:AVX2`. Its entire translation
units can contain compiler-generated AVX instructions, even when runtime dot
kernel selection is forced to scalar with `MOE_AVX2=0`. That environment setting
is not a way to run this Windows binary on unsupported hardware.

The PE entrypoint is `moe_windows_startup`, in a separate baseline object target.
It admits the process only when all these conditions hold:

- CPUID exposes leaf 7 and reports AVX, AVX2, FMA, F16C, XSAVE, and OSXSAVE.
- XGETBV reports enabled XMM and YMM state in XCR0 bits 1 and 2.
- XGETBV is never executed unless all required CPU and OS feature bits exist.

On rejection, the gate writes an error to the inherited standard-error handle
using Win32 `WriteFile`, then calls `ExitProcess(1)`. It does not use iostreams,
heap allocation, exceptions, environment parsing, or engine routines. It does
not enter the CRT or engine C++ static constructors. Imported DLL loader work
still precedes the executable entrypoint; this is an engine-startup contract,
not a guarantee about arbitrary third-party DLL initialization.

On admission it calls the normal `mainCRTStartup`, retaining ordinary CRT
initialization, security-cookie setup, C++ initialization, and teardown. Normal
`main` then forwards to a shared CLI entry wrapper. Windows arguments are still
decoded with `CommandLineToArgvW` and converted to UTF-8; non-MSVC Windows and
POSIX builds retain a normal `main` and exception reporting.

## Build boundaries

Only the three pre-CRT source files (`isa_guard.cpp`, `windows_cpu_probe.cpp`,
and `windows_isa_guard.cpp`) belong to `moe_windows_entry`:

- `/arch:SSE2` keeps the x64 baseline, independent of engine AVX2 options.
- `/GL-` prevents link-time optimization from merging engine code into the gate.
- `/GS-` is limited to this small pre-CRT boundary because its check runs before
  the normal CRT initializes the security cookie. Engine stack protection stays
  enabled.
- Runtime-check instrumentation is disabled within pre-CRT source files so
  Debug startup does not depend on an uninitialized CRT. Normal engine Debug
  instrumentation is unchanged.

The pure feature/probe logic is separate from the Windows intrinsics adapter.
The shared `cli_entry.h` prevents inconsistent C++ entrypoint declarations and
fixes the prior linker signature mismatch.

## Verification

Configure x64 with testing enabled, then build and run:

```powershell
cmake -S . -B build -A x64 -DCMAKE_SYSTEM_VERSION=10.0.26100.0 -DBUILD_TESTING=ON
cmake --build build --config Release --target moe_engine pilot_io_tests isa_guard_tests isa_startup_0_tests isa_startup_1_tests verification_contract_tests tier_routing_tests --parallel 4
ctest --test-dir build -C Release --verbose --output-on-failure
```

Use `Debug` instead of `Release` to exercise the Debug startup boundary. Both
configurations passed the following local gates:

| Gate | Evidence |
| --- | --- |
| Feature and probe unit tests | 94 checks, including missing mandatory bits, old CPUID leaf ranges, null probes, XGETBV call guards, missing OS state, and unrelated feature bits |
| Rejected executable | Exit 1 and expected stderr before a global constructor that would terminate with code 92 |
| Admitted executable | CRT global constructor runs, CLI arguments reach the engine stub, and exit code 43 is preserved |
| I/O lifecycle tests | 19 cases pass |
| Baseline-object inspection | Six Release/Debug object disassemblies contain no AVX instructions and no CRT initializer sections |

The startup executable tests substitute the detector result, not the startup
implementation. Probe unit tests independently exercise CPUID/XGETBV decisions
with controlled callbacks. All tests here run on the current AVX2 host: actual
non-AVX2 hardware and additional toolchains remain unverified. No environment
variable or production runtime switch exists to bypass admission.

The full Release Windows build script additionally passes the native built-in
suite, 25 Studio core checks, and 10 WinUI transport checks. The native HTTP and
Python suite passes all 46 tests. A real Qwen 2.5 1.5B Q4_K_M model answers the
checked capital-of-France prompt with `Paris` through the API and WinUI; the UI
passes 11 checks and `/api/tags` matches the model file's size and SHA-256.

The November 30 audit found an older Debug KV-slot assertion that incorrectly
counted an empty lazy slot as active, plus CLI checks disabled by `NDEBUG`.
The December 1 [native verification follow-up](NATIVE_VERIFICATION.md) repairs
those harness issues without changing engine admission semantics. Both Debug
and Release now pass the full native suite with always-on requirements, and a
new subprocess contract proves verification failures produce exit code 1.
The startup-gate evidence below remains the historical November 30 record;
current follow-up records are under `build/backend-investigation/native-verification/`.

Local records are under `build/backend-investigation/`:
`isa-ctest.log`, `isa-debug-ctest.log`, `isa-object-verification.json`,
`isa-windows-build-verified.log`, `isa-python.log`, `isa-debug-native.log`,
`isa-real-model.json`, `isa-winui-real.log`, and `isa-package-verification.json`.

This is one reliability milestone. Whole-process memory admission, native GPU
kernels, broader numerical parity, longer cancellation/pressure stress, signing, and
clean-machine qualification remain on the [backend roadmap](BACKEND_HARDENING.md).
