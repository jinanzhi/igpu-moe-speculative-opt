# Run from a VS 2022 x64 developer PowerShell with CMake, Ninja and Vulkan SDK on PATH.
[CmdletBinding()]
param(
    [string]$Source = (Join-Path $PSScriptRoot 'llama.cpp'),
    [string]$Build = (Join-Path $env:LOCALAPPDATA ('Temp\psvk-' + (Get-Date -Format 'MMddHHmmss'))),
    [ValidateSet('Projection','Inkling')][string]$Profile = 'Projection',
    [ValidateRange(1,16)][int]$Jobs = 7
)
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path -LiteralPath $Source).Path
$Build = [IO.Path]::GetFullPath($Build)
if (Test-Path -LiteralPath $Build) { throw 'Choose an unused build path. This script never overwrites a build.' }
if ($Build.Length -gt 60 -or $Build -match '[^\x00-\x7f]') { throw 'Select a short ASCII-only build path.' }
foreach ($tool in 'cl.exe','cmake.exe','ninja.exe','glslc.exe') { Get-Command $tool -ErrorAction Stop | Out-Null }
function Assert-SourceMarker([string]$File,[string]$Marker) {
    if (!(Select-String -LiteralPath (Join-Path $Source $File) -SimpleMatch -Pattern $Marker -Quiet)) {
        throw "Missing $Marker in $File. Check the patches before building."
    }
}
Assert-SourceMarker 'common/sampling.cpp' 'LLAMA_SPEC_SOFT_GAMMA'
Assert-SourceMarker 'common/arg.cpp' '--no-spec-draft-backend-sampling'
Assert-SourceMarker 'common/speculative.cpp' 'draft-dspark'
if ($Profile -eq 'Projection') {
    Assert-SourceMarker 'common/arg.cpp' '--cvec-mode'
    Assert-SourceMarker 'common/common.cpp' 'llama_set_projected_cvec'
    Assert-SourceMarker 'src/llama-adapter.cpp' 'project_alpha'
}
$envSave = @($env:TEMP, $env:TMP, $env:VSLANG)
$null = New-Item -ItemType Directory -Path $Build
Push-Location -LiteralPath $Build
try {
    $env:TEMP=$Build
    $env:TMP=$Build
    $env:VSLANG='1033'
    cmake.exe -S $Source -B b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DGGML_CCACHE=OFF
    if ($LASTEXITCODE) { throw 'CMake configuration failed' }
    cmake.exe --build b --target llama-server --parallel $Jobs
    if ($LASTEXITCODE) { throw 'Build failed' }
    $binary = Join-Path $Build 'b\bin\llama-server.exe'
    $usage = & $binary --help | Out-String
    if ($LASTEXITCODE -or $usage -notmatch 'draft-dspark' -or $usage -notmatch 'no-spec-draft-backend-sampling') {throw 'DSpark flags missing'}
    if ($Profile -eq 'Projection' -and $usage -notmatch 'cvec-mode') {throw 'Projection flag missing'}
    & $binary --list-devices
    if ($LASTEXITCODE) {throw 'Device enumeration failed'}
    Write-Output "Test binaries only: $Build\b\bin"
} finally {
    Pop-Location
    $env:TEMP,$env:TMP,$env:VSLANG=$envSave
}
