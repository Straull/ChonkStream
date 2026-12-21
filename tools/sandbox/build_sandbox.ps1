# build_sandbox.ps1 - builds the tool sandbox broker and its test programs into build\ (one compilation at a time):
#   build\nc-sandbox.exe   the broker (tools\sandbox\nc_sandbox.cpp)
#   build\sb-probe.exe     the test helper that runs inside the sandbox (tools\sandbox\sb_probe.cpp)
#   build\t_sandbox.exe    the negative and positive tests (tests\t_sandbox.cpp, uses src\tools\sandbox_client.h)
# Set NC_TC first (see env.ps1). Usage: & tools\sandbox\build_sandbox.ps1 [nc_sandbox] [sb_probe] [t_sandbox]
# Until build.ps1 knows the target, this script is the build of these three programs.
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Targets = @())
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
. (Join-Path $root 'env.ps1')
$out = Join-Path $root 'build'
New-Item -ItemType Directory -Force $out | Out-Null
$all = [ordered]@{
    'nc_sandbox' = @('tools\sandbox\nc_sandbox.cpp', 'nc-sandbox.exe', @('-lbcrypt'))
    'sb_probe'   = @('tools\sandbox\sb_probe.cpp', 'sb-probe.exe', @('-lws2_32'))
    't_sandbox'  = @('tests\t_sandbox.cpp', 't_sandbox.exe', @('-lws2_32'))
}
if ($Targets.Count -eq 0) { $Targets = @($all.Keys) }
$flags = @($env:NC_CXXFLAGS -split ' ' | Where-Object { $_ })
$ErrorActionPreference = 'Continue'
foreach ($t in $Targets) {
    if (-not $all.Contains($t)) { throw "unknown target $t" }
    $src, $exe, $libs = $all[$t]
    & $env:NC_CXX @flags "-fmacro-prefix-map=$root\=" -I (Join-Path $root 'src') -o (Join-Path $out $exe) (Join-Path $root $src) @libs
    if ($LASTEXITCODE -ne 0) { throw "build of $exe failed" }
    Write-Host "built build\$exe"
}
