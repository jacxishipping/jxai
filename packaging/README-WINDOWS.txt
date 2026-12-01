JXAI Studio for Windows 11 (x64)
================================

Native WinUI 3 desktop application, built with Windows App SDK 2.7,
Windows 11 SDK 10.0.26100.0, and .NET 10. No browser shell, Tauri,
or legacy Direct2D application is included.

Requirements
------------
- Windows 11 x64, build 22000 or newer.
- x64 CPU with AVX2, FMA, F16C, and OS-enabled AVX state.
  Unsupported CPUs are rejected before engine initialization with a clear
  stderr message and exit code 1; there is no scalar-only Windows fallback.
- A compatible GGUF model, downloaded separately.
- No SDK, compiler, Node.js, Python, or separate .NET installation is
  required to run this self-contained portable package.

Start
-----
1. Extract the ENTIRE zip, keeping the studio subfolder intact.
2. Double-click start_jxai.bat or run_studio.bat.
3. Open Models & engine, browse to a real GGUF, and click Start engine.
4. Wait for Connected, then return to Workspace and chat.

To download a model, run this command from the extracted folder:
  .\moe_engine.exe pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --out models\real

You can also run studio\Jxai.Studio.exe directly. To preselect a file:
  run_studio.bat --model "D:\Models\my-model.gguf" --port 8001

Features
--------
- Native Windows 11 Mica, system/light/dark themes, accessible WinUI
  controls, per-monitor DPI, native caption buttons and Snap Layouts.
- Cancellable streaming chat, optional reasoning, selectable responses,
  message copying, safe text-file context, and Markdown export.
- Saved conversations with rename/delete, atomic local persistence,
  recovery backups, and non-destructive legacy conversation import.
- Native model picker, model discovery/hot-loading, managed engine
  lifecycle, bounded logs, and live hardware/memory/cache diagnostics.
- HTTPS remote engine connections and optional Windows Credential
  Locker API-key storage (never plaintext JSON).
- Single-instance activation and remembered window size.

Keyboard
--------
Ctrl+Enter  Send                 Ctrl+N  New conversation
Ctrl+L      Focus prompt         Ctrl+E  Export Markdown
Esc         Stop generation

Engine and security notes
-------------------------
Inference runs on CPU (AVX2 + OpenMP). GPU detection is not GPU compute.
MoE routing defaults to exact top-K. A positive cache_route_epsilon in native
/v1/config explicitly enables approximate cache-biased expert substitutions,
which can change outputs; zero disables them. /health reports this policy.
The app never silently creates a toy model or downloads model weights.
Managed engines bind to loopback only. Remote engines require HTTPS.
Only the engine started by this app can be stopped by this app.
By default that engine is stopped when the app exits; change this in
Settings if you intentionally want it to keep running.

Settings and chats: %LOCALAPPDATA%\JXAI\Studio\studio.json
Crash diagnostics: %LOCALAPPDATA%\JXAI\Studio\crash.log
API keys: Windows Credential Locker, only when explicitly enabled.
Existing moe_studio_sessions.json is imported but never deleted.

Optional web UI
---------------
If web\dist is present, the same engine also serves it at the configured
loopback URL (default http://127.0.0.1:8001/). The Windows app itself
does not require the web bundle.

Contents
--------
studio\            Complete self-contained native app and runtimes
moe_engine.exe     Inference engine and HTTP API
vcomp140.dll       x64 OpenMP runtime
models\real\       Suggested location for downloaded GGUF models
start_jxai.bat     Native Windows 11 app launcher
run_studio.bat     Same launcher, with optional --model / --port
web\dist\          Optional independent web UI

Source and issues: https://github.com/jacxishipping/jxai
