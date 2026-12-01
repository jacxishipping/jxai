[CmdletBinding()]
param(
    [string]$BuildDir = 'build',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [string]$ModelPath,
    [string]$Prompt = 'What is the capital of France? Answer in one short sentence.',
    [string]$ExpectedResponse = 'Paris',
    [ValidateRange(60, 1800)][int]$TimeoutSeconds = 300
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$build = if ([IO.Path]::IsPathRooted($BuildDir)) { [IO.Path]::GetFullPath($BuildDir) } else { [IO.Path]::GetFullPath((Join-Path $Root $BuildDir)) }
$engine = Join-Path $build "$Configuration\moe_engine.exe"
if (-not (Test-Path -LiteralPath $engine)) { $engine = Join-Path $build 'moe_engine.exe' }
$studio = Join-Path $build 'windows-x64\studio\Jxai.Studio.exe'
if (-not (Test-Path -LiteralPath $studio)) { $studio = Join-Path $build 'studio\Jxai.Studio.exe' }
if (-not (Test-Path -LiteralPath $engine) -or -not (Test-Path -LiteralPath $studio)) { throw 'Build both Windows targets before running the native UI smoke test.' }
$testDirectory = Join-Path $build ('windows-smoke\' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $testDirectory -Force | Out-Null
$report = Join-Path $testDirectory 'smoke-report.json'
$fixtureOnly = [string]::IsNullOrWhiteSpace($ModelPath)
if ($fixtureOnly) {
    $model = Join-Path $testDirectory 'transport-test-only.gguf'
    & $engine forge --out $model
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the explicit transport-test fixture.' }
    $Prompt = 'MoE Architecture'
    $ExpectedResponse = ''
} else {
    $model = if ([IO.Path]::IsPathRooted($ModelPath)) { [IO.Path]::GetFullPath($ModelPath) } else { [IO.Path]::GetFullPath((Join-Path $Root $ModelPath)) }
    if (-not (Test-Path -LiteralPath $model -PathType Leaf) -or [IO.Path]::GetExtension($model) -ne '.gguf') {
        throw 'ModelPath must identify an existing GGUF model.'
    }
}
$listener = New-Object System.Net.Sockets.TcpListener([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$listener.Stop()
$variables = @('JXAI_STUDIO_DATA', 'JXAI_STUDIO_SMOKE_REPORT', 'JXAI_STUDIO_SMOKE_FIXTURE', 'JXAI_STUDIO_SMOKE_PROMPT', 'JXAI_STUDIO_SMOKE_EXPECTED', 'MOE_API_KEY', 'OMP_NUM_THREADS')
$previous = @{}
foreach ($name in $variables) { $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
$app = $null
try {
    $env:JXAI_STUDIO_DATA = Join-Path $testDirectory 'data'
    $env:JXAI_STUDIO_SMOKE_REPORT = $report
    $env:JXAI_STUDIO_SMOKE_FIXTURE = if ($fixtureOnly) { '1' } else { '0' }
    $env:JXAI_STUDIO_SMOKE_PROMPT = $Prompt
    $env:JXAI_STUDIO_SMOKE_EXPECTED = $ExpectedResponse
    $env:MOE_API_KEY = ''
    if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = '4' }
    $app = Start-Process -FilePath $studio -ArgumentList @('--model', ('"' + $model + '"'), '--port', $port) -PassThru
    if (-not $app.WaitForExit($TimeoutSeconds * 1000)) { throw "Native UI smoke test timed out after $TimeoutSeconds seconds." }
    if (-not (Test-Path -LiteralPath $report)) {
        $crash = Join-Path $env:JXAI_STUDIO_DATA 'crash.log'
        if (Test-Path -LiteralPath $crash) { Get-Content -LiteralPath $crash | Write-Host }
        throw "Native app exited without a smoke report (exit $($app.ExitCode))."
    }
    $result = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
    foreach ($check in $result.checks) { Write-Host "PASS $check" }
    if (-not $result.passed) { throw "Native UI smoke test failed: $($result.error)" }
    if (-not $fixtureOnly) { Write-Host "Real-model response: $($result.response)" }
    Write-Host "Native Studio smoke test passed. Report: $report"
} finally {
    if ($app -and -not $app.HasExited) {
        $null = $app.CloseMainWindow()
        if (-not $app.WaitForExit(8000)) { & taskkill.exe /PID $app.Id /T /F | Out-Null }
    }
    foreach ($name in $variables) { [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process') }
}
