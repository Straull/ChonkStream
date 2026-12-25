# fidelity.ps1 - fidelity benchmark of the engine (bench/fidelity): perplexity, FP8 against fp32 caches, engine against
# the NumPy reference, bit-exactness checks and generation determinism. Windows PowerShell 5.1. See README.md.
#
#   .\fidelity.ps1 -Nc ..\..\build\nc.exe -Ckpt <checkpoint dir> [-Set quick|full] [-Parts ppl,ref,exact,det]
#                  [-RamGb 12] [-RamGbAlt 6] [-VramGbAlt 2] [-RefDir <dir of ncref dumps>] [-UsageSeed <usage.bin>] [-Out <dir>]
#                  [-FullStride 8] [-KeepRaw] [-Python python] [-NoLock] [-AnalyzeOnly]
#
# Every engine process is short (one text, one cache mode); when the project's tools\gpu_lock.ps1 is found two levels
# up (the repository layout), each one runs inside Invoke-WithGpuLock, so other GPU jobs of the machine wait for it.
# Outputs go to -Out (default results\<date>-<set>): results.json, summary.md (with the block between
# <!-- FIDELITY:START --> and <!-- FIDELITY:END -->), logs\ (machine paths replaced by placeholders).
[CmdletBinding()]
param(
    [string]$Nc = '',
    [string]$Ckpt = '',
    [ValidateSet('quick', 'full')][string]$Set = 'quick',
    [string[]]$Parts = @('ppl', 'ref', 'exact', 'det'),
    [double]$RamGb = 12,
    [double]$RamGbAlt = 6,
    [double]$VramGbAlt = 2,
    [string]$RefDir = '',
    [string]$UsageSeed = '',
    [string]$Out = '',
    [int]$FullStride = 8,
    [switch]$KeepRaw,
    [string]$Python = '',
    [switch]$NoLock,
    [switch]$AnalyzeOnly,
    [double]$MinFreeRamExtraGb = 5.5,
    [int]$Batch = 6
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
$Here = $PSScriptRoot
$Parts = @($Parts | ForEach-Object { $_ -split ',' } | Where-Object { $_ })

# ---------------------------------------------------------------------------------------------- inputs
if (-not $Nc) { if ($env:NC_EXE) { $Nc = $env:NC_EXE } else { $Nc = Join-Path $Here '..\..\build\nc.exe' } }
if (-not (Test-Path $Nc)) { throw "engine not found: pass -Nc <path to nc.exe>" }
$Nc = (Resolve-Path $Nc).Path
if (-not $Ckpt) { $Ckpt = $env:NC_CKPT }
if (-not $Ckpt -or -not (Test-Path (Join-Path $Ckpt 'tekken.json'))) { throw "checkpoint not found: pass -Ckpt <dir with tekken.json>" }
$Ckpt = (Resolve-Path $Ckpt).Path
if (-not $Python) { if ($env:NC_PY) { $Python = $env:NC_PY } else { $Python = 'python' } }
if (-not $RefDir) { $RefDir = Join-Path $Here '..\..\build' }
if (Test-Path $RefDir) { $RefDir = (Resolve-Path $RefDir).Path } else { $RefDir = '' }
if (-not $Out) { $Out = Join-Path $Here ("results\" + (Get-Date -Format 'yyyy-MM-dd') + "-$Set") }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
foreach ($d in 'logs', 'ids', 'chat', 'score', 'ref', 'exact', 'det', 'pos') { New-Item -ItemType Directory -Force (Join-Path $Out $d) | Out-Null }
$Manifest = Join-Path $Here 'texts\manifest.json'
$Refs = Join-Path $Here 'refs.json'
$PyScript = Join-Path $Here 'fidelity.py'
$Usage = Join-Path $Out 'usage_run.bin'

$lockScript = Join-Path $Here '..\..\tools\gpu_lock.ps1'
$useLock = (-not $NoLock) -and (Test-Path $lockScript)
if ($useLock) { . (Resolve-Path $lockScript).Path }

# machine-specific strings never written to an output (logs, json, summary)
$Scrub = New-Object System.Collections.Generic.List[object]
function Add-Scrub([string]$s, [string]$tag) {
    if (-not $s -or $s.Length -lt 3) { return }
    foreach ($v in @($s, $s.Replace('\', '/'), $s.Replace('\', '\\'))) { $Scrub.Add(@($v, $tag)) }
}
# longest first: the repository may sit inside the checkpoint directory or the profile
Add-Scrub $Out '<out>'
Add-Scrub $Here '<bench>'
Add-Scrub (Split-Path $Nc) '<engine-dir>'
if ($RefDir) { Add-Scrub $RefDir '<ref-dir>' }
Add-Scrub ((Resolve-Path (Join-Path $Here '..\..')).Path) '<root>'
Add-Scrub $Ckpt '<ckpt>'
Add-Scrub $env:TEMP '<temp>'
Add-Scrub $env:USERPROFILE '<home>'
function Protect-Text([string]$t) {
    if ($null -eq $t) { return '' }
    foreach ($p in $Scrub) { $t = [regex]::Replace($t, [regex]::Escape($p[0]), $p[1], 'IgnoreCase') }
    foreach ($w in @($env:USERNAME, $env:COMPUTERNAME)) { if ($w -and $w.Length -ge 3) { $t = [regex]::Replace($t, '\b' + [regex]::Escape($w) + '\b', '<redacted>', 'IgnoreCase') } }
    return $t
}
function Protect-File([string]$p) {
    if (Test-Path $p) { [System.IO.File]::WriteAllText($p, (Protect-Text ([System.IO.File]::ReadAllText($p))), (New-Object System.Text.UTF8Encoding($false))) }
}

$Steps = New-Object System.Collections.Generic.List[object]
$StepsFile = Join-Path $Out 'steps.json'
function Save-Steps { [System.IO.File]::WriteAllText($StepsFile, (Protect-Text (ConvertTo-Json -InputObject ([object[]]$Steps.ToArray()) -Depth 4)), (New-Object System.Text.UTF8Encoding($false))) }

# a folder that ends in "\" would take the closing quotation mark with it: backslashes before a mark are doubled
function Format-Arg([string]$a) { if ($a -match '[\s"]' -or $a -eq '') { return '"' + (($a -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' } return $a }

function Invoke-Native([string]$exe, [string[]]$argv, [string]$log) {
    # runs exe with argv, stdout + stderr into $log (scrubbed), returns the exit code; waits for the process
    $so = "$log.out"; $se = "$log.err"
    $p = Start-Process -FilePath $exe -ArgumentList (($argv | ForEach-Object { Format-Arg $_ }) -join ' ') -NoNewWindow -PassThru `
        -RedirectStandardOutput $so -RedirectStandardError $se -WorkingDirectory $Out
    $null = $p.Handle
    $p.WaitForExit()
    $code = $p.ExitCode
    $txt = ''
    if (Test-Path $so) { $txt += [System.IO.File]::ReadAllText($so); Remove-Item $so }
    if (Test-Path $se) { $e = [System.IO.File]::ReadAllText($se); Remove-Item $se; if ($e) { $txt += "`n--- stderr ---`n" + $e } }
    [System.IO.File]::WriteAllText($log, (Protect-Text $txt), (New-Object System.Text.UTF8Encoding($false)))
    return $code
}

function Get-FreeRamGb { $os = Get-CimInstance Win32_OperatingSystem; return [double]$os.FreePhysicalMemory / 1MB }

function Reset-Usage {
    if (Test-Path $Usage) { Remove-Item $Usage -Force }
    if ($UsageSeed) { Copy-Item $UsageSeed $Usage -Force }
}

function Invoke-EngineNow([string]$name, [string[]]$argv, [double]$ram) {
    # one engine process (the caller holds the GPU lock); the usage file starts from the same seed every time
    $log = Join-Path $Out "logs\$name.log"
    $free = Get-FreeRamGb
    if ($free -lt $ram + $MinFreeRamExtraGb) { throw ("{0}: {1:N1} GB of RAM free, {2:N1} needed (arena {3} GB + {4} GB); close programs or lower -RamGb" -f $name, $free, ($ram + $MinFreeRamExtraGb), $ram, $MinFreeRamExtraGb) }
    Reset-Usage
    $t0 = Get-Date
    $code = Invoke-Native $Nc $argv $log
    $s = [pscustomobject][ordered]@{ name = $name; args = (Protect-Text ('nc ' + (($argv | ForEach-Object { Format-Arg $_ }) -join ' '))); exit = $code;
        seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1); free_ram_gb_before = [math]::Round($free, 1) }
    $Steps.Add($s)
    Save-Steps
    Write-Host ("  {0,-34} exit {1}  {2,6:N1} s" -f $name, $s.exit, $s.seconds)
    if ($s.exit -ne 0) { throw "$name failed (exit $($s.exit)): see logs\$name.log" }
}

# engine processes are queued and run in batches of -Batch, one GPU-lock section per batch (a section of 6 scoring
# runs lasts about 2 minutes; other GPU jobs of the machine get the lock between batches)
$Queue = New-Object System.Collections.Generic.List[object]
function Add-Engine([string]$name, [string[]]$argv, [double]$ram) { $Queue.Add(@{ name = $name; argv = $argv; ram = $ram }) }
function Invoke-Queue {
    $jobs = $Queue.ToArray()
    $Queue.Clear()
    for ($i = 0; $i -lt $jobs.Count; $i += $Batch) {
        $chunk = @($jobs[$i..([math]::Min($i + $Batch, $jobs.Count) - 1)])
        $body = { foreach ($j in $chunk) { Invoke-EngineNow $j.name $j.argv $j.ram } }
        if ($useLock) { Invoke-WithGpuLock -Name "fidelity $($chunk[0].name) +$($chunk.Count - 1)" $body } else { & $body }
    }
}

function Invoke-Py([string[]]$argv) {
    & $Python -I $PyScript @argv
    if ($LASTEXITCODE -ne 0) { throw "fidelity.py $($argv[0]) failed" }
}

# options common to every scoring run: explicit, so that no default or environment variable (NC_PACK12, NC_EXPFILE)
# changes what is measured
function Get-Common([double]$ram) { return @('--ckpt', $Ckpt, '--provider', 'tier', '--ram-gb', "$ram", '--usage', $Usage) }

# ---------------------------------------------------------------------------------------------- meta
$engineSha = (Get-FileHash $Nc -Algorithm SHA256).Hash.ToLower()
$gpu = ''
try { $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1) } catch {}
$cpu = ((Get-CimInstance Win32_Processor | Select-Object -First 1).Name).Trim()
$ramTot = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$meta = [ordered]@{ date = (Get-Date -Format 'yyyy-MM-dd HH:mm'); set = $Set; parts = ($Parts -join ','); engine_name = (Split-Path $Nc -Leaf);
    engine_sha256 = $engineSha; machine = "$cpu; $ramTot GiB RAM; GPU $gpu"; ram_gb = $RamGb; ram_gb_alt = $RamGbAlt; vram_gb_alt = $VramGbAlt; full_stride = $FullStride;
    usage_seed = [bool]$UsageSeed; gpu_lock = $useLock }
[System.IO.File]::WriteAllText((Join-Path $Out 'meta.json'), (Protect-Text (ConvertTo-Json $meta)), (New-Object System.Text.UTF8Encoding($false)))
Write-Host "fidelity: set $Set, parts $($Parts -join ','), engine $(Split-Path $Nc -Leaf) ($($engineSha.Substring(0,16))), --ram-gb $RamGb"

$man = Get-Content $Manifest -Raw -Encoding UTF8 | ConvertFrom-Json
$texts = @($man.texts | Where-Object { $Set -eq 'full' -or $_.set -eq 'quick' })

if (-not $AnalyzeOnly) {
    # ------------------------------------------------------------------------------------------ tokenisation (CPU only)
    Write-Host "tokenising $($texts.Count) texts"
    foreach ($t in $texts) {
        $code = Invoke-Native $Nc @('tokens', '--ckpt', $Ckpt, '--prompt-file', (Join-Path $Here "texts\$($t.file)"), '--out', (Join-Path $Out "chat\$($t.name).chat")) (Join-Path $Out "logs\tokens_$($t.name).log")
        if ($code -ne 0) { throw "nc tokens failed for $($t.name)" }
    }
    Invoke-Py @('prep', '--manifest', $Manifest, '--chat-ids', (Join-Path $Out 'chat'), '--out-ids', (Join-Path $Out 'ids'), '--set', $Set)

    # ------------------------------------------------------------------------------------------ a + b: perplexity, FP8 against fp32
    if ($Parts -contains 'ppl') {
        Write-Host "perplexity: $($texts.Count) texts x fp32 / FP8 caches"
        foreach ($t in $texts) {
            $ids = Join-Path $Out "ids\$($t.name).ids"
            $pos = Join-Path $Out "pos\$($t.name).pos"
            Invoke-Py @('fullpos', '--ids', $ids, '--stride', "$FullStride", '--out', $pos)
            foreach ($m in 'fp32', 'fp8') {
                $o = Join-Path $Out "score\$($t.name).$m.npz"
                if (Test-Path $o) { Write-Host "  $($t.name).$m exists, kept"; continue }
                Add-Engine "score_$($t.name)_$m" (@('score') + (Get-Common $RamGb) + @('--ids-file', $ids, '--out', $o, '--kv', $m, '--iq', $m,
                    '--full-pos', $pos, '--pack12', 'off', '--expfile', 'auto')) $RamGb
            }
        }
    }

    # ------------------------------------------------------------------------------------------ c: engine against the NumPy reference
    if ($Parts -contains 'ref') {
        if (-not $RefDir) { Write-Host "reference: no -RefDir, skipped (README.md: how to make a dump)" }
        else {
            Invoke-Py @('refprep', '--refs', $Refs, '--ref-dir', $RefDir, '--out', (Join-Path $Out 'ref'))
            $plan = Get-Content (Join-Path $Out 'ref\plan.json') -Raw | ConvertFrom-Json
            foreach ($r in $plan) {
                $o = Join-Path $Out "ref\$($r.run).npz"
                if (Test-Path $o) { Write-Host "  $($r.run) exists, kept"; continue }
                Add-Engine "ref_$($r.run)" (@('score') + (Get-Common $RamGb) + @('--ids-file', (Join-Path $Out "ref\$($r.run).ids"), '--out', $o,
                    '--kv', $r.kv, '--iq', $r.iq, '--full-pos', (Join-Path $Out "ref\$($r.run).pos"), '--pack12', 'off', '--expfile', 'auto')) $RamGb
            }
        }
    }

    # ------------------------------------------------------------------------------------------ d: exactness
    if ($Parts -contains 'exact') {
        # the first 96 ids of the first quick text; full rows 40..94 hashed. Base: fp32 caches, plain BF16 weights,
        # expert file in use, --ram-gb $RamGb. Each other run changes ONE thing.
        $first = @($man.texts | Where-Object { $_.set -eq 'quick' })[0]
        $all = (Get-Content (Join-Path $Out "ids\$($first.name).ids") -Raw).Trim().Split(',')
        $seq = Join-Path $Out 'exact\seq.ids'
        [System.IO.File]::WriteAllText($seq, (($all | Select-Object -First 96) -join ','))
        $pos = Join-Path $Out 'exact\seq.pos'
        [System.IO.File]::WriteAllText($pos, ((40..94) -join ','))
        $base = @('--kv', 'fp32', '--iq', 'fp32')
        $cfgs = @(
            [ordered]@{ name = 'base'; label = 'base'; ram = $RamGb; extra = @('--pack12', 'off', '--expfile', 'auto'); expect = 'identical' },
            [ordered]@{ name = 'repeat'; label = 'same options, second process'; ram = $RamGb; extra = @('--pack12', 'off', '--expfile', 'auto'); expect = 'identical' },
            [ordered]@{ name = 'ram_alt'; label = "--ram-gb $RamGbAlt instead of $RamGb (fewer experts in RAM, more read from the SSD)"; ram = $RamGbAlt; extra = @('--pack12', 'off', '--expfile', 'auto'); expect = 'identical' },
            [ordered]@{ name = 'vram_alt'; label = "--vram-gb $VramGbAlt (far fewer experts on the GPU, more computed by the CPU kernel)"; ram = $RamGb; extra = @('--vram-gb', "$VramGbAlt", '--pack12', 'off', '--expfile', 'auto'); expect = 'identical' },
            [ordered]@{ name = 'expfile_off'; label = 'derived expert file off (experts read from the checkpoint shards)'; ram = $RamGb; extra = @('--pack12', 'off', '--expfile', 'off'); expect = 'identical' },
            [ordered]@{ name = 'pack12_on'; label = '12-bit packing of the BF16 matrices on'; ram = $RamGb; extra = @('--pack12', 'on', '--expfile', 'auto'); expect = 'close (fp32 summation order of rows with exception weights differs: docs/DESIGN.md section 3)' }
        )
        $planCfg = @()
        foreach ($c in $cfgs) {
            $o = Join-Path $Out "exact\$($c.name).npz"
            $argv = @('score') + (Get-Common $c.ram) + @('--ids-file', $seq, '--out', $o, '--full-pos', $pos) + $base + $c.extra
            $planCfg += [ordered]@{ name = $c.name; label = $c.label; expect = $c.expect; args = ("--ram-gb {0} {1}" -f $c.ram, (($base + $c.extra) -join ' ')) }
            if (Test-Path $o) { Write-Host "  exact $($c.name) exists, kept"; continue }
            Add-Engine "exact_$($c.name)" $argv $c.ram
        }
        [System.IO.File]::WriteAllText((Join-Path $Out 'exact\plan.json'), (ConvertTo-Json ([ordered]@{ configs = $planCfg }) -Depth 4))
    }

    # ------------------------------------------------------------------------------------------ e: generation determinism
    if ($Parts -contains 'det') {
        $prompt = Join-Path $Here 'texts\det_prompt.txt'
        $runs = @(
            [ordered]@{ name = 'run1'; label = 'run 1'; ram = $RamGb },
            [ordered]@{ name = 'run2'; label = 'run 2 (same options)'; ram = $RamGb },
            [ordered]@{ name = 'run3'; label = "run 3 (--ram-gb $RamGbAlt)"; ram = $RamGbAlt }
        )
        $planRuns = @()
        foreach ($r in $runs) {
            $o = Join-Path $Out "det\$($r.name).json"
            $opts = @('--seed', '1234', '--max-tokens', '64')
            $planRuns += [ordered]@{ name = $r.name; label = $r.label; args = ("--ram-gb {0} {1} (defaults otherwise: FP8 caches, packing on, temperature 1)" -f $r.ram, ($opts -join ' ')) }
            if (Test-Path $o) { Write-Host "  det $($r.name) exists, kept"; continue }
            Add-Engine "det_$($r.name)" (@('run', '--ckpt', $Ckpt, '--ram-gb', "$($r.ram)", '--usage', $Usage, '--prompt-file', $prompt, '--json', $o) + $opts) $r.ram
        }
        [System.IO.File]::WriteAllText((Join-Path $Out 'det\plan.json'), (ConvertTo-Json ([ordered]@{ prompt = 'texts/det_prompt.txt'; runs = $planRuns }) -Depth 4))
    }

    Write-Host "engine runs: $($Queue.Count) (batches of $Batch under the GPU lock: $useLock)"
    Invoke-Queue
    Get-ChildItem (Join-Path $Out 'det') -Filter *.json | ForEach-Object { Protect-File $_.FullName }      # run.json holds paths
}

# ---------------------------------------------------------------------------------------------- analysis
Write-Host "analysis"
$pyArgs = @('analyze', '--run', $Out, '--manifest', $Manifest, '--refs', $Refs, '--set', $Set, '--json', (Join-Path $Out 'results.json'), '--md', (Join-Path $Out 'summary.md'))
if ($RefDir) { $pyArgs += @('--ref-dir', $RefDir) }
& $Python -I $PyScript @pyArgs | Out-Null
if ($LASTEXITCODE -ne 0) { throw "fidelity.py analyze failed" }
Protect-File (Join-Path $Out 'results.json')
Protect-File (Join-Path $Out 'summary.md')
Get-ChildItem (Join-Path $Out 'logs') -File | ForEach-Object { Protect-File $_.FullName }
if (-not $KeepRaw) {
    # the full logit rows are 1 MB each: kept only with -KeepRaw (results.json holds every figure)
    Get-ChildItem $Out -Recurse -Include *.npz | Remove-Item -Force
}
if (Test-Path $Usage) { Remove-Item $Usage -Force }
Write-Host ("done: " + (Protect-Text (Join-Path $Out 'summary.md')))
Get-Content (Join-Path $Out 'summary.md') -Encoding UTF8 | Write-Host
