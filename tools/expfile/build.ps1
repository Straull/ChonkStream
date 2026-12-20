# Builds build\xf\xf_expfile.exe (the expert-record file tool) and build\xf\xf_t_expfile.exe (tests\t_expfile.cpp). The root build.ps1 builds the same tool as build\xf_expfile.exe (& .\build.ps1 xf_expfile), the one the README and docs\INSTALL.md use; the poke command only writes under build\xf\.
# The engine sources are compiled from src\ (-I src), like every other program (see build.ps1 at the root).
. "$PSScriptRoot\..\..\env.ps1"
$root = $env:NC_ROOT
$out = Join-Path $root 'build\xf'
New-Item -ItemType Directory -Force $out | Out-Null
$flags = $env:NC_CXXFLAGS -split ' '
$fv = Join-Path $root 'src'
$engine = @('cpu\cpuexp.cpp', 'cpu\expert_kernel.cpp', 'load\ckpt.cpp', 'load\config.cpp', 'load\json.cpp', 'load\dense.cpp') | ForEach-Object { Join-Path $fv $_ }
$common = @((Join-Path $root 'src\expfile\expfile.cpp')) + $engine
$targets = @(
    @{ exe = 'xf_expfile.exe'; main = 'tools\expfile\xf_expfile.cpp' },
    @{ exe = 'xf_t_expfile.exe'; main = 'tests\t_expfile.cpp' }
)
foreach ($t in $targets) {
    $main = Join-Path $root $t.main
    if (-not (Test-Path $main)) { "skip $($t.exe) (no $($t.main))"; continue }
    & $env:NC_CXX @flags -I $fv -o (Join-Path $out $t.exe) $main @common -lbcrypt -lsynchronization
    if ($LASTEXITCODE -ne 0) { throw "build of $($t.exe) failed" }
    "$($t.exe) ok"
}
