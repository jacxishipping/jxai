[CmdletBinding()]
param([Parameter(Mandatory = $true)][string]$StudioDir)

$ErrorActionPreference = 'Stop'
$destination = [IO.Path]::GetFullPath($StudioDir)
if (-not (Test-Path -LiteralPath (Join-Path $destination 'Jxai.Studio.exe'))) { throw 'Publish Jxai.Studio.exe before staging its native runtime.' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$runtimeDirectory = $null
if (Test-Path -LiteralPath $vswhere) {
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vs) {
        $redist = Join-Path $vs 'VC\Redist\MSVC'
        $runtimeDirectory = Get-ChildItem -LiteralPath $redist -Recurse -Filter msvcp140.dll |
            Where-Object { $_.DirectoryName -match '\\x64\\Microsoft\.VC[^\\]+\.CRT$' } |
            Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty DirectoryName
    }
}
if (-not $runtimeDirectory) { throw 'The Visual C++ x64 redistributable files are missing. Install the MSVC C++ Build Tools redistributables before publishing a portable app.' }
Get-ChildItem -LiteralPath $runtimeDirectory -Filter '*.dll' | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $destination $_.Name) -Force
}
foreach ($name in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $destination $name))) { throw "The published app is missing $name." }
}
Write-Host 'Staged app-local x64 Visual C++ runtime for the self-contained WinUI app.'
