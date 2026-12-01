[CmdletBinding()]
param(
    [string]$BuildDir = 'build',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [switch]$Package,
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if ([Environment]::OSVersion.Platform -ne 'Win32NT' -or [Environment]::OSVersion.Version.Build -lt 22000) {
        throw 'Build on Windows 11 (build 22000+) x64, with the Windows 11 SDK 10.0.26100.0 installed.'
    }
    $dotnetCandidates = @()
    if ($env:DOTNET_ROOT) { $dotnetCandidates += Join-Path $env:DOTNET_ROOT 'dotnet.exe' }
    $dotnetCandidates += Join-Path $env:LOCALAPPDATA 'JXAI\BuildTools\dotnet\dotnet.exe'
    $installed = Get-Command dotnet.exe -ErrorAction SilentlyContinue
    if ($installed) { $dotnetCandidates += $installed.Source }
    $dotnet = $null
    foreach ($candidate in $dotnetCandidates | Select-Object -Unique) {
        if ((Test-Path -LiteralPath $candidate) -and ((& $candidate --list-sdks) -match '^10\.')) {
            $dotnet = $candidate
            break
        }
    }
    if (-not $dotnet) { throw '.NET 10 SDK is required (a .NET runtime alone is not enough). Install the x64 SDK from https://dotnet.microsoft.com/download/dotnet/10.0' }
    $cmakeCommand = Get-Command cmake.exe -ErrorAction SilentlyContinue
    $cmake = if ($cmakeCommand) { $cmakeCommand.Source } else { $null }
    if (-not $cmake) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $vswhere) {
            $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($vs) { $cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' }
        }
    }
    if (-not $cmake -or -not (Test-Path -LiteralPath $cmake)) { throw 'Install Visual Studio 2022/2026 Build Tools with Desktop development with C++, CMake, and the Windows 11 SDK.' }
    $sdk = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\Include\10.0.26100.0\um\Windows.h'
    if (-not (Test-Path -LiteralPath $sdk)) { throw 'Windows 11 SDK 10.0.26100.0 is required. Add it through the Visual Studio Installer.' }

    $buildTesting = if ($SkipTests) { 'OFF' } else { 'ON' }
    & $cmake -S $Root -B $BuildDir -A x64 '-DCMAKE_SYSTEM_VERSION=10.0.26100.0' "-DDOTNET_EXECUTABLE=$dotnet" "-DBUILD_TESTING=$buildTesting"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed.' }
    $targets = @('moe_engine', 'jxai_studio')
    if (-not $SkipTests) { $targets += @('pilot_io_tests', 'isa_guard_tests', 'isa_startup_0_tests', 'isa_startup_1_tests', 'verification_contract_tests', 'tier_routing_tests', 'inference_scheduler_tests', 'inference_cancellation_tests') }
    & $cmake --build $BuildDir --config $Configuration --parallel --target $targets
    if ($LASTEXITCODE -ne 0) { throw 'Windows build failed.' }
    if (-not $SkipTests) {
        $ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
        & $ctest --test-dir $BuildDir -C $Configuration --output-on-failure
        if ($LASTEXITCODE -ne 0) { throw 'Native I/O and ISA startup tests failed.' }
        $engine = Join-Path $BuildDir "$Configuration\moe_engine.exe"
        if (-not (Test-Path -LiteralPath $engine)) { $engine = Join-Path $BuildDir 'moe_engine.exe' }
        & $engine test
        if ($LASTEXITCODE -ne 0) { throw 'Native engine verification failed.' }
        & $dotnet run --project tests/Windows.Core.Tests/Windows.Core.Tests.csproj --configuration $Configuration
        if ($LASTEXITCODE -ne 0) { throw 'Windows Studio core tests failed.' }
        & (Join-Path $PSScriptRoot 'test_windows_studio.ps1') -BuildDir $BuildDir -Configuration $Configuration
    }
    if ($Package) { & (Join-Path $PSScriptRoot 'package_windows.ps1') -BuildDir $BuildDir -Configuration $Configuration }
    Write-Host "Windows 11 Studio ready: $BuildDir\windows-x64\studio\Jxai.Studio.exe"
} finally { Pop-Location }
