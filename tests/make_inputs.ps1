# make_inputs.ps1 - writes the generated inputs of the test programs that need neither the model nor a download:
# tiny synthetic checkpoints (ref\make_tiny.py) and dumps of the numpy reference (ref\ncref.py, tools\kv_lref.py) on
# them, all under build\ (git ignores that folder). A clean clone has none of them.
#
#   Set-ExecutionPolicy -Scope Process Bypass ; $env:NC_TC = 'C:\nc-tc' ; . .\env.ps1
#   & tests\make_inputs.ps1            everything below except the long dump (about a minute, CPU only, < 1 GB of RAM)
#   & tests\make_inputs.ps1 -Long      also the 40,000-token dump of t_kvadv part B (several minutes of numpy)
#   & tests\make_inputs.ps1 -Force     writes everything again (otherwise an existing output is kept)
#
# What uses what (then build the tests: & .\build.ps1 tests):
#   build\pf\tiny\ta, build\pf\tiny\tk      t_prefill, t_ingest, t_s2radv          (no argument needed; the scratch
#                                            folders build\s2, build\s2r and build\xf (t_expfile) are created too)
#   build\mtp_tiny, build\mtp_tk8 + dumps   t_mtp                                  (no argument needed)
#   build\kv_tk8 + kv_tk8_fp32_fp32.npz      build\t_kvadv.exe build\kv_tk8 build\kv_tk8_fp32_fp32.npz [build\kv_tk8_40k_32.npz]
#   build\tl_reftiny                         t_load part 6 (optional cross-check; skipped when absent)
# t_engine writes its own tiny checkpoints (build\te_a, te_k, ...). t_gsamp needs a dump of the REAL model's logits:
#   python -I ref\ncref.py $env:NC_CKPT --ids <comma-separated prompt ids> --out build\e2_real.npz      (see ref\README.md;
#   a long run on the real model with tens of GB of RAM), then build\t_gsamp.exe build\e2_real.npz.
[CmdletBinding()]
param([switch]$Long, [switch]$Force)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\..\env.ps1"
if (-not (Test-Path -LiteralPath $env:NC_PY)) { throw "the toolchain's Python is missing ($env:NC_PY): run tools\setup_toolchain.ps1" }
$b = Join-Path $env:NC_ROOT 'build'
New-Item -ItemType Directory -Force $b | Out-Null
function Invoke-Py {
    & $env:NC_PY -I @args
    if ($LASTEXITCODE -ne 0) { throw "python $($args -join ' ') failed (exit $LASTEXITCODE)" }
}
function New-Tiny([string]$rel, [string[]]$opt) {
    $dir = Join-Path $b $rel
    if (-not $Force -and (Test-Path -LiteralPath (Join-Path $dir 'params.json'))) { Write-Host "kept  build\$rel"; return }
    New-Item -ItemType Directory -Force (Split-Path $dir) | Out-Null
    Invoke-Py (Join-Path $env:NC_ROOT 'ref\make_tiny.py') $dir @opt | Out-Null
    Write-Host "wrote build\$rel (make_tiny.py $($opt -join ' '))"
}
function New-Dump([string]$ckptRel, [string]$outRel, [string]$ids, [string[]]$opt) {
    $out = Join-Path $b $outRel
    if (-not $Force -and (Test-Path -LiteralPath $out)) { Write-Host "kept  build\$outRel"; return }
    Invoke-Py (Join-Path $env:NC_ROOT 'ref\ncref.py') (Join-Path $b $ckptRel) --ids $ids --quiet --out $out @opt | Out-Null
    Write-Host "wrote build\$outRel (ncref.py $($opt -join ' '))"
}
$t0 = Get-Date
# t_prefill, t_ingest, t_s2radv: dense attention (idx_topk 2048) and sparse attention from 8 cached tokens
New-Tiny 'pf\tiny\ta' @('--seed', '21')
New-Tiny 'pf\tiny\tk' @('--seed', '23', '--topk', '8')
# t_mtp: the multi-token-prediction head against ncref, fp32 and FP8 caches (the sparse model with saturating scales)
New-Tiny 'mtp_tiny' @('--seed', '3')
New-Tiny 'mtp_tk8' @('--seed', '4', '--topk', '8', '--sat')
$mtpIds = '1,17,300,45,99,12,401,7,250,3,88,190,5,77'
foreach ($m in 'mtp_tiny', 'mtp_tk8') {
    New-Dump $m "${m}_fp32.npz" $mtpIds @('--gen', '6', '--mtp', '3')
    New-Dump $m "${m}_fp8.npz" $mtpIds @('--gen', '6', '--mtp', '3', '--kv', 'fp8', '--iq', 'fp8')
}
# t_kvadv: 200 prompt ids of a fixed-seed generator + 6 generated (205 rows), sparse attention from 8 tokens
New-Tiny 'kv_tk8' @('--seed', '7', '--topk', '8')
$kvIds = (& $env:NC_PY -I -c "import numpy as np; print(','.join(str(int(x)) for x in np.random.default_rng(7).integers(0, 512, 200)))").Trim()
if ($LASTEXITCODE -ne 0 -or -not $kvIds) { throw 'could not draw the ids of kv_tk8' }
New-Dump 'kv_tk8' 'kv_tk8_fp32_fp32.npz' $kvIds @('--gen', '6')
# t_load part 6: the default tiny checkpoint
New-Tiny 'tl_reftiny' @()
# the scratch folders of t_ingest (build\s2), t_s2radv (build\s2r) and t_expfile (build\xf: its sparse damaged copies):
# they write there and do not create the folder
foreach ($s in 's2', 's2r', 'xf') { New-Item -ItemType Directory -Force (Join-Path $b $s) | Out-Null }
if ($Long) {
    $out = Join-Path $b 'kv_tk8_40k_32.npz'
    if (-not $Force -and (Test-Path -LiteralPath $out)) { Write-Host 'kept  build\kv_tk8_40k_32.npz' }
    else {
        $idsFile = Join-Path $b 'kv_tk8_40k_ids.txt'
        Invoke-Py -c "import numpy as np, sys; open(sys.argv[1], 'w').write(','.join(str(int(x)) for x in np.random.default_rng(40000).integers(0, 512, 40000)))" $idsFile
        Invoke-Py (Join-Path $env:NC_ROOT 'tools\kv_lref.py') (Join-Path $b 'kv_tk8') --params (Join-Path $b 'kv_tk8\params.json') --ids-file $idsFile --out $out --max-blocks 7 --rows -1
        Write-Host 'wrote build\kv_tk8_40k_32.npz (kv_lref.py, 40,000 ids, 7 blocks)'
    }
}
Write-Host ("make_inputs: done in {0:n0} s" -f ((Get-Date) - $t0).TotalSeconds)
