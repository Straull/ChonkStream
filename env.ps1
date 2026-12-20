# Dot-source this file (. .\env.ps1) to get the toolchain variables used by every build/test command.
# Put the toolchain in a directory with a SHORT path (for example C:\nc-tc): deep toolchain trees and pip break on Windows' 260-character path limit.
# Create it with tools\setup_toolchain.ps1, then set NC_TC to that directory before dot-sourcing this file.
$env:NC_ROOT  = $PSScriptRoot
if (-not $env:NC_TC -or -not (Test-Path (Join-Path $env:NC_TC 'llvm-mingw\bin\clang++.exe'))) { throw 'set NC_TC to the directory created by tools\setup_toolchain.ps1' }
$env:NC_CXX   = Join-Path $env:NC_TC 'llvm-mingw\bin\clang++.exe'
$env:NC_PY    = Join-Path $env:NC_TC 'venv\Scripts\python.exe'
$ncNvrtcDirect = Join-Path $env:NC_TC 'nvrtc\nvrtc64_120_0.dll'
$ncNvrtcVenv   = Join-Path $env:NC_TC 'venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll'
$ncNvrtcDist   = Join-Path $PSScriptRoot 'dist\nvrtc64_120_0.dll'
$env:NC_NVRTC  = if (Test-Path -LiteralPath $ncNvrtcDirect) { $ncNvrtcDirect }
                 elseif (Test-Path -LiteralPath $ncNvrtcVenv) { $ncNvrtcVenv }
                 elseif (Test-Path -LiteralPath $ncNvrtcDist) { $ncNvrtcDist }
                 else { $ncNvrtcVenv }
# The model folder: set NC_CKPT before dot-sourcing this file, or pass --ckpt DIR to nc.exe. There is no default.
# Common compiler flags: C++20, x86-64-v3 (AVX2 + dynamic AVX-512 dispatch) by default, static so the exe is
# self-contained. For a Zen 5 / host-tuned all-AVX-512 build (benchmark reference), set NC_MARCH = 'znver5' or
# 'native' before dot-sourcing this file; it is read again each time, also in a window where this file was
# dot-sourced before. NC_CXXFLAGS set by hand replaces the whole line and is kept. build.ps1 rebuilds every object
# when the flags change.
$ncAutoFlags = "-O3 -march=$(if ($env:NC_MARCH) { $env:NC_MARCH } else { 'x86-64-v3' }) -std=c++20 -static -Wall -Wno-unused-function"
if (-not $env:NC_CXXFLAGS -or $env:NC_CXXFLAGS -eq $env:NC_CXXFLAGS_AUTO) { $env:NC_CXXFLAGS = $ncAutoFlags; $env:NC_CXXFLAGS_AUTO = $ncAutoFlags }
function Invoke-NcBuild {
    # Invoke-NcBuild <output exe name without path> <source files relative to the project root...>
    param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Sources)
    $outDir = Join-Path $env:NC_ROOT 'build'
    New-Item -ItemType Directory -Force $outDir | Out-Null
    $srcs = $Sources | ForEach-Object { Join-Path $env:NC_ROOT $_ }
    $flags = $env:NC_CXXFLAGS -split ' '
    & $env:NC_CXX @flags -I (Join-Path $env:NC_ROOT 'src') -o (Join-Path $outDir $Out) @srcs
    if ($LASTEXITCODE -ne 0) { throw "build of $Out failed" }
}
