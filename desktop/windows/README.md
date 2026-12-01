# Native Windows 11 Studio

This is the only Windows desktop application. The hand-painted Direct2D
client and the unused Tauri shell have been removed. The C++ inference
engine, Linux terminal client, and independent React web UI remain intact.

## Build

Install the x64 .NET 10 SDK and Visual Studio 2022/2026 Build Tools with
Desktop development with C++, CMake, and Windows 11 SDK **10.0.26100.0**.
The desktop targets `net10.0-windows10.0.26100.0` with minimum OS build
22000 (Windows 11), and uses pinned Windows App SDK 2.7.0 packages.

From the repository root:

```powershell
powershell -NoProfile -File scripts/build_windows.ps1 -Package
.\run_studio.bat
```

The script builds both targets and runs native I/O, CPU-feature and pre-CRT
startup tests, exact/approximate MoE routing regressions, verification
success/failure contracts, the always-on engine
verification suite, the dependency-free Studio core harness, and the isolated
WinUI transport smoke test. `-SkipTests` is available for
local iteration. Default output:

- `build/Release/moe_engine.exe`
- `build/windows-x64/studio/Jxai.Studio.exe`
- `dist/jxai-windows-x64.zip` when `-Package` is specified

CMake also exposes the native app directly:

```powershell
cmake -S . -B build -A x64 -DCMAKE_SYSTEM_VERSION=10.0.26100.0
cmake --build build --config Release --parallel --target moe_engine jxai_studio
dotnet run --project tests/Windows.Core.Tests/Windows.Core.Tests.csproj -c Release
powershell -NoProfile -File scripts/test_windows_studio.ps1
```

Publishing includes the .NET, Windows App SDK, and app-local x64 Visual C++
runtimes. Keep the whole
`studio` directory; this is an unpackaged portable release, not a signed
MSIX installer. NuGet access is required during the first build. The web
bundle is optional and Node.js is not required to build the native UI.

## Structure

- `Jxai.Studio`: real WinUI 3/XAML application, Mica, NavigationView,
  native pickers, caption buttons, Snap Layouts, keyboard/accessibility,
  Windows App Lifecycle single-instance redirection, Credential Locker.
- `Jxai.Core`: UI-independent streaming HTTP client, telemetry contracts,
  contained model loading, owned engine process, atomic state storage,
  legacy conversation import, and Markdown export.
- `tests/Windows.Core.Tests`: HTTP/SSE fragmentation, auth, cancellation,
  error handling, endpoint security, model loading, persistence, recovery,
  and migration tests, without external test-framework dependencies.

The native UI smoke test explicitly creates a tiny transport-only GGUF in
the build tree. It verifies actual XAML resources, page navigation, light
and dark themes, owned engine startup/shutdown, live SSE output (including
reasoning-only responses), compiled text bindings, diagnostics, export,
and persistence. It does not measure model quality or replace visual QA.
No fixture or test conversations are included in release packages.

To test the native UI against downloaded weights instead of the synthetic
transport fixture, pass an existing GGUF. This also checks the factual answer:

```powershell
powershell -NoProfile -File scripts/test_windows_studio.ps1 -ModelPath models/real/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

The default real-model question expects Paris as the capital of France.
Use `-Prompt` and `-ExpectedResponse` to change that check. The isolated JSON
report records the actual model path, prompt, response, and fixture status;
the model file and normal Studio conversations are not modified.

## Runtime behavior

No model is bundled or silently generated. Choose an existing GGUF in
Models & engine, then start it. `--model`, `--port`, and `--endpoint` may
preconfigure a launch; `MOE_MODEL` and `MOE_API_KEY` are also supported.
An already-running engine can be used without transferring ownership.
Stop/exit only terminates the process tree created by Studio, never a
process found by port or name. CPU thread changes require an engine restart.

Remote URLs must use HTTPS. Plain HTTP is restricted to loopback; redirects
are disabled to avoid forwarding bearer keys. Keys stay in memory unless
the user opts into Windows Credential Locker. Settings and conversations
live in `%LOCALAPPDATA%/JXAI/Studio/studio.json`, with a recovery copy made
before replacing unreadable state. Legacy sessions are imported without
changing the original `moe_studio_sessions.json`.

The `JXAI_STUDIO_DATA` environment variable can isolate state for automated
smoke testing. Model-generated code is never executed. Dropped context
files are limited to supported text extensions and 256 KB. Telemetry is
read from `/health`; GPU detection is not presented as acceleration.
