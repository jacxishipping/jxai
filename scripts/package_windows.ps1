[CmdletBinding()]
param(
    [string]$BuildDir = 'build',
    [string]$OutDir = 'dist',
    [string]$ZipName = 'jxai-windows-x64.zip',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release'
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$build = if ([IO.Path]::IsPathRooted($BuildDir)) { [IO.Path]::GetFullPath($BuildDir) } else { [IO.Path]::GetFullPath((Join-Path $Root $BuildDir)) }
$output = if ([IO.Path]::IsPathRooted($OutDir)) { [IO.Path]::GetFullPath($OutDir) } else { [IO.Path]::GetFullPath((Join-Path $Root $OutDir)) }
$rootPrefix = $Root.TrimEnd('\') + '\'
if (-not $output.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'OutDir must be inside the repository.' }
for ($parent = $output; $parent -and $parent -ne $Root; $parent = [IO.Path]::GetDirectoryName($parent)) {
    if ((Test-Path -LiteralPath $parent) -and ((Get-Item -LiteralPath $parent -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'OutDir must not pass through a filesystem junction or symbolic link.'
    }
}
if ([IO.Path]::GetFileName($ZipName) -ne $ZipName -or [IO.Path]::GetExtension($ZipName) -ne '.zip') { throw 'ZipName must be a .zip filename, not a path.' }
$engine = Join-Path $build "$Configuration\moe_engine.exe"
if (-not (Test-Path -LiteralPath $engine)) { $engine = Join-Path $build 'moe_engine.exe' }
if (-not (Test-Path -LiteralPath $engine)) { throw 'moe_engine.exe is missing. Run scripts/build_windows.ps1 first.' }
$studio = Join-Path $build 'windows-x64\studio'
foreach ($required in @('Jxai.Studio.exe', 'Jxai.Studio.dll', 'Microsoft.UI.Xaml.dll', 'Jxai.Studio.pri', 'coreclr.dll', 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $studio $required))) { throw "Native Studio publish output is incomplete: $required. Refusing to package a legacy or engine-only release." }
}

New-Item -ItemType Directory -Force -Path $output | Out-Null
$container = Join-Path $output ('.package-' + [Guid]::NewGuid().ToString('N'))
$stage = Join-Path $container 'jxai-windows-x64'
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    Copy-Item -LiteralPath $engine -Destination (Join-Path $stage 'moe_engine.exe')
    Copy-Item -LiteralPath $studio -Destination (Join-Path $stage 'studio') -Recurse
    foreach ($file in @('start_jxai.bat', 'run_studio.bat', 'LICENSE')) {
        Copy-Item -LiteralPath (Join-Path $Root $file) -Destination $stage
    }
    Copy-Item -LiteralPath (Join-Path $Root 'packaging\README-WINDOWS.txt') -Destination (Join-Path $stage 'README-WINDOWS.txt')
    New-Item -ItemType Directory -Path (Join-Path $stage 'models\real') -Force | Out-Null
    Set-Content -LiteralPath (Join-Path $stage 'models\real\.gitkeep') -Value ''
    $web = Join-Path $Root 'web\dist'
    if (Test-Path -LiteralPath (Join-Path $web 'index.html')) {
        New-Item -ItemType Directory -Path (Join-Path $stage 'web') | Out-Null
        Copy-Item -LiteralPath $web -Destination (Join-Path $stage 'web\dist') -Recurse
    }
    $runtime = Join-Path $env:SystemRoot 'System32\vcomp140.dll'
    if (-not (Test-Path -LiteralPath $runtime)) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path -LiteralPath $vswhere) {
            $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($vs) { $runtime = Get-ChildItem -LiteralPath (Join-Path $vs 'VC\Redist\MSVC') -Recurse -Filter vcomp140.dll | Where-Object { $_.FullName -match '\\x64\\' } | Select-Object -First 1 -ExpandProperty FullName }
        }
    }
    if (-not $runtime -or -not (Test-Path -LiteralPath $runtime)) { throw 'The x64 OpenMP runtime vcomp140.dll is required. Install the Visual C++ x64 redistributable before packaging.' }
    Copy-Item -LiteralPath $runtime -Destination (Join-Path $stage 'vcomp140.dll')
    $zip = Join-Path $output $ZipName
    Compress-Archive -LiteralPath $stage -DestinationPath $zip -Force
    Write-Host "Packaged native Windows 11 app: $zip"
    Get-Item -LiteralPath $zip | Select-Object FullName, Length
} finally {
    $resolvedContainer = [IO.Path]::GetFullPath($container)
    if (-not $resolvedContainer.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase) -or
        [IO.Path]::GetDirectoryName($resolvedContainer) -ne $output -or
        -not ([IO.Path]::GetFileName($resolvedContainer).StartsWith('.package-'))) {
        throw 'Refusing to remove an unverified staging path.'
    }
    if (Test-Path -LiteralPath $resolvedContainer) { Remove-Item -LiteralPath $resolvedContainer -Recurse -Force }
}
