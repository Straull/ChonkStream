#requires -Version 5.1
<#
.SYNOPSIS
  Benchmark suite of the ChonkStream engine (nc.exe): generation speed, memory sweep, long-context ingestion, fixed request shapes,
  held-out prompts, domains, cold and warm starts, determinism, sessions, and the resources of every run.

.DESCRIPTION
  Runs `nc run` (and `nc bench` for the fixed request shapes) with fixed prompts, seeds and token budgets, one engine
  process at a time, and keeps every run's report (`--json`), its console output and a small metadata file (with the
  peak memory, VRAM and I/O of the process) in the output folder. summarize.py turns that folder into tables
  (summary.md, summary.json). See bench/README.md for what each scenario measures.

  The script checks free RAM, free VRAM, free disk space and the input files first, and refuses with a message
  instead of starting runs that would push the machine into swapping. It writes only inside -OutDir.

  -Profile real is another suite: coding, chats, documents, an agent, long contexts and long answers, through the local server
  (bench/real, bench/README.md "Real use"). Its scenarios: coding, depth, chat, agent, document, settings, everyday, synthetic,
  quality, history, beyond. It can be interrupted: the same command goes on where it stopped.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Engine dist\nc.exe -Checkpoint D:\models\nano

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe -Checkpoint D:\models\nano -RamGb 12

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile quick -Engine dist\nc.exe -Checkpoint D:\models\nano -DryRun

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile real -Scenarios coding,depth -Engine dist\nc.exe -Checkpoint D:\models\nano
#>
[CmdletBinding()]
param(
    # nc.exe to measure. Default: dist\nc.exe, then build\nc.exe of the repository, then nc.exe on the PATH.
    [string]$Engine = '',
    # Model folder (params.json, tekken.json, *.safetensors). Default: the environment variable NC_CKPT.
    [string]$Checkpoint = '',
    # Expert-record file: auto (the engine's own rule: NC_EXPFILE, else data\experts.ncx beside the engine's folder),
    # off (read the experts from the checkpoint shards), or the path of an experts.ncx file.
    [string]$ExpertFile = 'auto',
    # Second expert file (compact records in the RAM arena, engines from 1.1.0): auto (the engine's own rule: NC_EXPFILE2,
    # else data\experts2.ncx beside the engine's folder; also asked for when -ExpertFile is a path, which alone would turn
    # it off), off (raw records in RAM, the engine before compact records), or the path of an experts2.ncx file.
    # Ignored by an engine without the --expfile2 option.
    [string]$ExpertFile2 = 'auto',
    # Output folder. Default: bench\results\<date-time>. Must be new or empty. Profile real: default bench\results\real, and a
    # folder that it began is continued.
    [string]$OutDir = '',
    # quick (about 6 to 7 min), standard (30 to 40 min), full (about 2 hours), real (about 4 hours, real use): see bench\README.md.
    [Alias('Profile')][ValidateSet('quick', 'standard', 'full', 'real')][string]$BenchProfile = 'quick',
    # Repeats of every configuration (0 = the profile's default).
    [int]$Repeats = 0,
    # Scenarios to run: gen, memory, context, shapes, heldout, domain, coldwarm, determinism, session (default: the
    # profile's list).
    [string[]]$Scenarios = @(),
    # Prompt ids of prompts\prompts.json for the generation scenario (default: the profile's list).
    [string[]]$Prompts = @(),
    # Generated tokens per run of the generation, memory and determinism scenarios (0 = the profile's default).
    [int]$Tokens = 0,
    # RAM arena (--ram-gb) of every run except the memory sweep. 0 = min(17, free RAM - RamMarginGb); default = no
    # --ram-gb (the engine's own arena: available RAM - 3 GB), what a user gets with no option.
    [string]$RamGb = '0',
    # Points of the memory sweep besides -RamGb, e.g. 6,12,default ('default' = no --ram-gb: the engine's own choice).
    [string[]]$RamSweep = @(),
    # Usage statistics the runs start from: auto (usage.bin next to the engine, if any), none (cold start), or a path.
    # Every run starts from its own fresh copy, so that runs are comparable; the original is never modified.
    [string]$UsageFile = 'auto',
    # Long-context sizes in tokens (default: the profile's list).
    [string[]]$ContextSizes = @(),
    # Fixed request shapes "INxOUT" (prompt tokens x generated tokens), e.g. 4096x128,16384x512,65536x256.
    [string[]]$Shapes = @(),
    # Held-out prompt ids for the heldout scenario (default: the profile's list; 'all' = every held-out prompt).
    [string[]]$HeldOut = @(),
    # coldwarm scenario: the measured prompt (a held-out prompt: never used to teach the warm statistics), its token
    # budget (0 = the profile's), the length of the "first tokens" window (-1 = the profile's; 0 = no split), and the
    # number of teaching runs that build the warm usage file (-1 = the profile's).
    [string]$ColdWarmPrompt = 'h_science',
    [int]$ColdWarmTokens = 0,
    [int]$ColdWarmFirst = -1,
    [int]$TeachRuns = -1,
    # Seconds between two samples of the GPU memory (nvidia-smi) and of the process counters during a run; 0 = no
    # sampling (the peak RAM and the I/O of the process are still read when it ends).
    [double]$SampleSec = 2.0,
    # Repository root whose src\ is assembled into the long prompts (default: the parent of bench\).
    [string]$RepoRoot = '',
    # Python 3.8+ for the long-context prompts and the summary (default: python, then py).
    [string]$Python = '',
    # A run is flagged as disturbed when other programs used more than this many CPU cores on average during its
    # prefill or generation window (from the run report).
    [double]$BusyCores = 1.0,
    # Optional: a PowerShell script defining Invoke-WithGpuLock -Name N { ... }, for machines where several jobs share
    # the GPU. Every engine call is then made inside that lock.
    [string]$GpuLockScript = '',
    # Optional priority of the engine processes (default: inherited from this PowerShell).
    [ValidateSet('', 'Normal', 'BelowNormal', 'AboveNormal')][string]$Priority = '',
    # RAM that must be free beyond the arena of a run (engine buffers and the rest of the system). Lower it only on a
    # machine with nothing else running: with too little left, Windows starts paging and the runs slow down or fail.
    [double]$RamMarginGb = 4.5,
    # Extra engine options added to every run, in one string, e.g. -EngineArgs '--vram-reserve-mb 512'. Recorded in
    # env.json. For measuring a tuned configuration; the published figures say which options they used.
    [string]$EngineArgs = '',
    # Profile real only: stop after the last step that fits into this many minutes (0 = no limit), and a PowerShell script that
    # defines Invoke-FreeRam, called when a step with a fixed arena finds too little RAM (never before a step at default settings).
    [double]$MaxMinutes = 0,
    [string]$FreeRamScript = '',
    # Print the plan and the estimated duration, run nothing, write nothing.
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$BenchDir = $PSScriptRoot
if ($BenchProfile -eq 'real') {
    # real use: a suite of its own. An option that it does not have is refused, not ignored.
    $known = 'Engine', 'Checkpoint', 'ExpertFile', 'ExpertFile2', 'OutDir', 'Scenarios', 'UsageFile', 'Python', 'BusyCores', 'GpuLockScript', 'FreeRamScript', 'MaxMinutes', 'DryRun'
    $pass = @{}
    foreach ($k in @($PSBoundParameters.Keys | Where-Object { $_ -ne 'BenchProfile' })) {
        if ($known -notcontains $k) { Write-Host "run_bench: -$k has no effect with -Profile real (its settings are fixed; see bench\README.md)" -ForegroundColor Red; exit 2 }
        $pass[$k] = $PSBoundParameters[$k]
    }
    & (Join-Path $BenchDir 'real\real.ps1') @pass
    exit $LASTEXITCODE
}
$Utf8 = New-Object System.Text.UTF8Encoding($false)
$EngineArgList = @($EngineArgs -split '\s+' | Where-Object { $_ })
if ($RamMarginGb -lt 1.5) { throw 'run_bench: -RamMarginGb must be at least 1.5' }
$RamDefault = ($RamGb.Trim().ToLowerInvariant() -eq 'default')
$RamGbN = 0.0
if (-not $RamDefault -and -not [double]::TryParse($RamGb.Trim(), [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$RamGbN)) {
    throw "run_bench: -RamGb must be a number of GiB, 0 (automatic) or default (the engine's own arena), not '$RamGb'"
}
$MinVramFreeGb = 7.5        # dense model (6.1 GB) + attention caches + the 1 GB the engine leaves to the desktop
$MinDiskFreeGb = 3.0

function Stop-Bench([string]$Msg) { Write-Host "run_bench: $Msg" -ForegroundColor Red; exit 2 }
function Write-Utf8([string]$Path, [string]$Text) { [System.IO.File]::WriteAllText($Path, $Text, $Utf8) }
function ConvertTo-JsonText($Obj) { return ($Obj | ConvertTo-Json -Depth 8) }

# ------------------------------------------------------------------ profiles
$AllScenarios = @('gen', 'memory', 'context', 'shapes', 'heldout', 'domain', 'coldwarm', 'determinism', 'session')
$AllHeldOut = @('h_js', 'h_c', 'h_math', 'h_science', 'h_chat', 'h_fr', 'h_summary', 'h_json', 'h_poem', 'h_advice')
$AllShapes = @('4096x128', '16384x512', '65536x256')
# Shape*: fixed request shapes and their repeats. Held*: held-out prompts, their repeats, and whether the standard prompts
# are also run from a fresh installation's statistics (for a like-for-like comparison). Domain: prompts that exist only
# for the domain table (the multi-turn conversation). Cw*: cold / warm scenario (token budget, first-tokens window,
# repeats); Teach: teaching runs that build the warm usage file (8 = the engine's threshold for the placement by
# conversations, src/tier/tier.h "conv_min").
$Profiles = @{
    quick    = @{ Repeats = 1; Prompts = @('code', 'fr'); Tokens = 128; Sweep = @('6'); Ctx = @(1024, 4096); CtxGen = 32
                  StepsMax = 4096; StepsCompareMax = 1024; SessionRuns = 0
                  Scenarios = @('gen', 'memory', 'context', 'shapes', 'heldout', 'domain', 'coldwarm', 'determinism')
                  Shapes = @('4096x128'); ShapeRepeats = 1; HeldOut = @('h_js', 'h_science'); HeldRepeats = 1; HeldStdFresh = $false
                  Domain = @('chat'); CwTokens = 200; CwFirst = 0; CwRepeats = 1; Teach = 2 }
    standard = @{ Repeats = 3; Prompts = @('code', 'fr', 'story', 'math'); Tokens = 256; Sweep = @('6', '12', 'default'); Ctx = @(1024, 4096, 16384)
                  CtxGen = 64; StepsMax = 4096; StepsCompareMax = 4096; Scenarios = $AllScenarios; SessionRuns = 1
                  Shapes = $AllShapes; ShapeRepeats = 1; HeldOut = $AllHeldOut; HeldRepeats = 1; HeldStdFresh = $true
                  Domain = @('chat'); CwTokens = 300; CwFirst = 100; CwRepeats = 2; Teach = 8 }
    full     = @{ Repeats = 5; Prompts = @('code', 'fr', 'story', 'math'); Tokens = 512; Sweep = @('4', '6', '9', '12', '15', 'default')
                  Ctx = @(1024, 4096, 16384, 65536, 131072); CtxGen = 128; StepsMax = 16384; StepsCompareMax = 16384; Scenarios = $AllScenarios; SessionRuns = 2
                  Shapes = $AllShapes; ShapeRepeats = 2; HeldOut = $AllHeldOut; HeldRepeats = 2; HeldStdFresh = $true
                  Domain = @('chat'); CwTokens = 500; CwFirst = 100; CwRepeats = 3; Teach = 8 }
}
$Prof = $Profiles[$BenchProfile]
if ($Repeats -le 0) { $Repeats = $Prof.Repeats }
if ($Scenarios.Count -eq 0) { $Scenarios = $Prof.Scenarios }
$Scenarios = @($Scenarios | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
foreach ($s in $Scenarios) { if ($AllScenarios -notcontains $s) { Stop-Bench "unknown scenario '$s' ($($AllScenarios -join ', '))" } }
if ($Shapes.Count -eq 0) { $Shapes = $Prof.Shapes }
$Shapes = @($Shapes | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
$ShapeList = @()
foreach ($sh in $Shapes) {
    if ($sh -notmatch '^(\d+)x(\d+)$') { Stop-Bench "shape '$sh' is not IN x OUT tokens, e.g. 4096x128" }
    $ShapeList += , @([int]$Matches[1], [int]$Matches[2])
}
if ($HeldOut.Count -eq 0) { $HeldOut = $Prof.HeldOut }
$HeldOut = @($HeldOut | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($HeldOut -contains 'all') { $HeldOut = $AllHeldOut }
if ($ColdWarmTokens -le 0) { $ColdWarmTokens = $Prof.CwTokens }
if ($ColdWarmFirst -lt 0) { $ColdWarmFirst = $Prof.CwFirst }
if ($ColdWarmFirst -ge $ColdWarmTokens) { Stop-Bench "-ColdWarmFirst ($ColdWarmFirst) must be smaller than the cold / warm token budget ($ColdWarmTokens)" }
if ($TeachRuns -lt 0) { $TeachRuns = $Prof.Teach }
$TeachTokens = 128
if ($Prompts.Count -eq 0) { $Prompts = $Prof.Prompts }
$Prompts = @($Prompts | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($Tokens -le 0) { $Tokens = $Prof.Tokens }
if ($RamSweep.Count -eq 0) { $RamSweep = $Prof.Sweep }
$RamSweep = @($RamSweep | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
[int[]]$CtxSizes = @($ContextSizes | ForEach-Object { $_ -split ',' } | Where-Object { $_.Trim() } | ForEach-Object { [int]$_ })
if ($CtxSizes.Count -eq 0) { $CtxSizes = $Prof.Ctx }
$SweepPrompt = 'code'
$SessionPrompt = 'story'

# ------------------------------------------------------------------ helpers
function ConvertTo-ArgString([string[]]$Items) {
    # Windows command-line quoting (CommandLineToArgvW rules), so that paths with spaces survive Start-Process
    $parts = foreach ($it in $Items) {
        $s = [string]$it
        if ($s -eq '') { '""' }
        elseif ($s -notmatch '[\s"]') { $s }
        else {
            $o = '"'; $bs = 0
            foreach ($ch in $s.ToCharArray()) {
                if ($ch -eq '\') { $bs++ }
                elseif ($ch -eq '"') { $o += ('\' * (2 * $bs + 1)) + '"'; $bs = 0 }
                else { $o += ('\' * $bs) + $ch; $bs = 0 }
            }
            $o + ('\' * (2 * $bs)) + '"'
        }
    }
    return ($parts -join ' ')
}

function Invoke-Capture([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = ConvertTo-ArgString $ArgList
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $errTask = $p.StandardError.ReadToEndAsync()
    $out = $p.StandardOutput.ReadToEnd()
    $p.WaitForExit()
    return @{ Code = $p.ExitCode; Out = $out; Err = $errTask.Result }
}

function Get-FreeRamGb { return [double](Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB }

$NvSmi = $null
$c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($c) { $NvSmi = $c.Source }
function Get-GpuNow {
    # free and used VRAM (GB = 10^9 bytes, the unit of the engine's run report; nvidia-smi gives MiB) and utilisation (%)
    # of the first GPU; $null when nvidia-smi is missing
    if (-not $NvSmi) { return $null }
    try {
        $r = Invoke-Capture $NvSmi @('--query-gpu=memory.free,memory.used,utilization.gpu', '--format=csv,noheader,nounits')
        $f = ($r.Out -split "`n")[0].Split(',')
        return @{ vram_free_gb = [math]::Round([double]$f[0].Trim() * 1048576.0 / 1e9, 2); vram_used_gb = [math]::Round([double]$f[1].Trim() * 1048576.0 / 1e9, 2); util_pct = [int]$f[2].Trim() }
    } catch { return $null }
}

# Peak memory and I/O counters of an engine process, read through its handle (also valid once the process has ended,
# as long as the handle is open): PROCESS_MEMORY_COUNTERS (peak working set, peak commit = PeakPagefileUsage) and
# IO_COUNTERS (bytes read by the process, all files, whether the OS file cache served them or the disk did).
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class NcBenchProc {
    [StructLayout(LayoutKind.Sequential)]
    public struct PMC {
        public uint cb; public uint PageFaultCount;
        public UIntPtr PeakWorkingSetSize, WorkingSetSize, QuotaPeakPagedPoolUsage, QuotaPagedPoolUsage,
                       QuotaPeakNonPagedPoolUsage, QuotaNonPagedPoolUsage, PagefileUsage, PeakPagefileUsage;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct IOC {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount, ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool K32GetProcessMemoryInfo(IntPtr h, ref PMC c, uint cb);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetProcessIoCounters(IntPtr h, out IOC c);
    // peak working set, working set, peak commit, commit (bytes); null on failure
    public static double[] Mem(IntPtr h) {
        PMC c = new PMC(); c.cb = (uint)Marshal.SizeOf(typeof(PMC));
        if (!K32GetProcessMemoryInfo(h, ref c, c.cb)) return null;
        return new double[] { (double)c.PeakWorkingSetSize.ToUInt64(), (double)c.WorkingSetSize.ToUInt64(),
                              (double)c.PeakPagefileUsage.ToUInt64(), (double)c.PagefileUsage.ToUInt64() };
    }
    // bytes read, read operations, bytes written; null on failure
    public static double[] Io(IntPtr h) {
        IOC c;
        if (!GetProcessIoCounters(h, out c)) return null;
        return new double[] { (double)c.ReadTransferCount, (double)c.ReadOperationCount, (double)c.WriteTransferCount };
    }
}
'@

# relative paths are taken from PowerShell's current location (not the process' current directory, which PowerShell 5.1
# does not move with Set-Location: `cd C:\repo; .\bench\run_bench.ps1 -OutDir x` must write to C:\repo\x)
function Resolve-Full([string]$Path) { return [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)) }

# ------------------------------------------------------------------ GPU lock (optional): every engine call goes through it
$script:HaveLock = $false
if ($GpuLockScript) {
    if (-not (Test-Path -LiteralPath $GpuLockScript)) { Stop-Bench "lock script not found: $GpuLockScript" }
    . $GpuLockScript
    if (-not (Get-Command Invoke-WithGpuLock -ErrorAction SilentlyContinue)) { Stop-Bench 'the lock script does not define Invoke-WithGpuLock' }
    $script:HaveLock = $true
}
function Invoke-Guarded([string]$Name, [scriptblock]$Body) {
    if ($script:HaveLock) { Invoke-WithGpuLock -Name $Name $Body } else { & $Body }
}

# ------------------------------------------------------------------ inputs
if (-not $Engine) {
    foreach ($cand in @((Join-Path $BenchDir '..\dist\nc.exe'), (Join-Path $BenchDir '..\build\nc.exe'))) {
        if (Test-Path -LiteralPath $cand) { $Engine = $cand; break }
    }
    if (-not $Engine) { $c = Get-Command nc.exe -ErrorAction SilentlyContinue; if ($c) { $Engine = $c.Source } }
    if (-not $Engine) { Stop-Bench 'no engine found: pass -Engine path\to\nc.exe (build it first: see the main README, "Quick start")' }
}
if (-not (Test-Path -LiteralPath $Engine -PathType Leaf)) { Stop-Bench "engine not found: $Engine" }
$Engine = Resolve-Full $Engine
if (-not $Checkpoint) { $Checkpoint = $env:NC_CKPT }
if (-not $Checkpoint) { Stop-Bench 'no model folder: pass -Checkpoint DIR or set NC_CKPT' }
if (-not (Test-Path -LiteralPath $Checkpoint -PathType Container)) { Stop-Bench "model folder not found: $Checkpoint" }
$Checkpoint = Resolve-Full $Checkpoint
foreach ($f in 'params.json', 'tekken.json') {
    if (-not (Test-Path -LiteralPath (Join-Path $Checkpoint $f))) { Stop-Bench "the model folder has no $f (expected: params.json, tekken.json and the *.safetensors shards)" }
}
if (-not (Get-ChildItem -LiteralPath $Checkpoint -Filter '*.safetensors' | Select-Object -First 1)) { Stop-Bench 'the model folder has no *.safetensors shard' }
$ExpArgs = @()
$ExpPath = ''
if ($ExpertFile -eq 'off') { $ExpArgs = @('--expfile', 'off') }
elseif ($ExpertFile -ne 'auto') {
    if (-not (Test-Path -LiteralPath $ExpertFile -PathType Leaf)) { Stop-Bench "expert file not found: $ExpertFile (pass -ExpertFile auto or off to let the engine choose or read the shards)" }
    $ExpPath = Resolve-Full $ExpertFile
    $ExpArgs = @('--expfile', $ExpPath)
}
if (-not $RepoRoot) { $RepoRoot = Join-Path $BenchDir '..' }
$RepoRoot = Resolve-Full $RepoRoot

$PromptSet = (Get-Content -LiteralPath (Join-Path $BenchDir 'prompts\prompts.json') -Raw -Encoding UTF8 | ConvertFrom-Json).prompts
$PromptById = @{}
foreach ($p in $PromptSet) { $PromptById[$p.id] = $p }
function Get-PType([string]$Id) { $t = [string]$PromptById[$Id].type; if ($t) { return $t } else { return 'text' } }
function Get-PSet([string]$Id) { $t = [string]$PromptById[$Id].set; if ($t) { return $t } else { return 'standard' } }
# teaching prompts of the warm usage file: the standard set, in the order of prompts.json
$TeachPrompts = @($PromptSet | Where-Object { (Get-PSet $_.id) -eq 'standard' } | ForEach-Object { $_.id })
$DomainPrompts = @($Prof.Domain)
foreach ($id in @($Prompts + $SweepPrompt + $SessionPrompt + $HeldOut + $ColdWarmPrompt + $TeachPrompts + $DomainPrompts)) {
    if (-not $PromptById.ContainsKey($id)) { Stop-Bench "unknown prompt id '$id' (see prompts\prompts.json)" }
    $pf = Join-Path $BenchDir ('prompts\' + $PromptById[$id].file)
    if (-not (Test-Path -LiteralPath $pf)) { Stop-Bench "prompt file missing: prompts\$($PromptById[$id].file)" }
}
foreach ($id in $HeldOut) { if ((Get-PSet $id) -ne 'heldout') { Stop-Bench "prompt '$id' is not a held-out prompt (set 'heldout' in prompts\prompts.json)" } }
foreach ($id in @($SessionPrompt, $SweepPrompt)) { if ((Get-PType $id) -ne 'text') { Stop-Bench "prompt '$id' must be a text prompt" } }
# the cold / warm prompt must never teach the warm statistics: not a teaching prompt, and not the same text as one
if ($Scenarios -contains 'coldwarm') {
    if ($TeachPrompts -contains $ColdWarmPrompt -or (Get-PSet $ColdWarmPrompt) -ne 'heldout') { Stop-Bench "-ColdWarmPrompt '$ColdWarmPrompt' must be a held-out prompt: the warm statistics are taught with the standard prompts" }
    $cwSha = (Get-FileHash -LiteralPath (Join-Path $BenchDir ('prompts\' + $PromptById[$ColdWarmPrompt].file)) -Algorithm SHA256).Hash
    foreach ($id in $TeachPrompts) {
        if ((Get-FileHash -LiteralPath (Join-Path $BenchDir ('prompts\' + $PromptById[$id].file)) -Algorithm SHA256).Hash -eq $cwSha) { Stop-Bench "the teaching prompt '$id' has the same text as -ColdWarmPrompt" }
    }
    if ($TeachRuns -lt 1) { Stop-Bench '-TeachRuns must be at least 1 for the coldwarm scenario' }
}

# what the binary supports, from its usage text (no model is loaded)
$script:Help = $null
Invoke-Guarded 'nc bench usage text' { $script:Help = Invoke-Capture $Engine @('help') }
$Help = $script:Help
if ($Help.Code -ne 0 -or $Help.Out -notmatch 'nc run') { Stop-Bench "the engine did not print its usage text (exit $($Help.Code)); is $([IO.Path]::GetFileName($Engine)) an nc binary?" }
$Features = [ordered]@{
    json    = [bool]($Help.Out -match '--json')
    session = [bool]($Help.Out -match '--save-session')
    tokens  = [bool]($Help.Out -match 'nc tokens')
    expfile = [bool]($Help.Out -match '--expfile')
    ingest  = [bool]($Help.Out -match '--ingest\s+auto\|pass\|steps')
    ids_file = [bool]($Help.Out -match '--ids-file')
    bench   = [bool]($Help.Out -match 'nc bench\s.*--ids-file')
}
if (-not $Features.json) { Stop-Bench 'this engine binary has no --json run report; the suite needs it' }
if ($ExpArgs.Count -gt 0 -and -not $Features.expfile) { Stop-Bench 'this engine binary has no --expfile option: use -ExpertFile auto' }
# the second expert file: --expfile2 is passed only to an engine that has it (older engines have no compact records)
$Features.expfile2 = [bool]($Help.Out -match '--expfile2')
$Exp2Args = @()
$Exp2Path = ''
if ($ExpertFile2 -eq 'off') { if ($Features.expfile2) { $Exp2Args = @('--expfile2', 'off') } }
elseif ($ExpertFile2 -eq 'auto') { if ($Features.expfile2 -and $ExpPath) { $Exp2Args = @('--expfile2', 'auto') } }
else {
    if (-not $Features.expfile2) { Stop-Bench 'this engine binary has no --expfile2 option: use -ExpertFile2 auto' }
    if ($ExpertFile -eq 'off') { Stop-Bench '-ExpertFile off with -ExpertFile2 PATH: give -ExpertFile auto or a path (the second file is checked against the first)' }
    if (-not (Test-Path -LiteralPath $ExpertFile2 -PathType Leaf)) { Stop-Bench "second expert file not found: $ExpertFile2 (pass -ExpertFile2 auto or off)" }
    $Exp2Path = Resolve-Full $ExpertFile2
    $Exp2Args = @('--expfile2', $Exp2Path)
}
if ($Scenarios -contains 'session' -and -not $Features.session) { Write-Host 'run_bench: this binary has no session options: the session scenario is skipped'; $Scenarios = @($Scenarios | Where-Object { $_ -ne 'session' }) }

# Python (long-context prompts, summary)
$PyExe = $null; $PyPre = @()
$pyCands = @()
if ($Python) { $pyCands += , @($Python) } else { $pyCands += , @('python'); $pyCands += , @('py', '-3') }
foreach ($cand in $pyCands) {
    $cmd = Get-Command $cand[0] -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    try {
        $pre = @(); if ($cand.Count -gt 1) { $pre = $cand[1..($cand.Count - 1)] }
        $r = Invoke-Capture $cmd.Source ($pre + @('-I', '-c', 'import sys; print(sys.version_info >= (3, 8))'))
        if ($r.Code -eq 0 -and $r.Out.Trim() -eq 'True') { $PyExe = $cmd.Source; $PyPre = $pre; break }
    } catch {}
}
foreach ($sc in @('context', 'shapes')) {
    if ($Scenarios -notcontains $sc) { continue }
    $why = ''
    if (-not $PyExe) { $why = 'Python 3.8+ not found (python / py; pass -Python path\to\python.exe)' }
    elseif (-not $Features.tokens) { $why = 'no `nc tokens` in this binary' }
    elseif (-not (Test-Path -LiteralPath (Join-Path $RepoRoot 'src'))) { $why = 'no src\ folder under the repository root (pass -RepoRoot)' }
    if ($sc -eq 'shapes' -and -not $Features.bench) { $why = 'this binary has no `nc bench --ids-file`' }
    if ($why) { Write-Host "run_bench: $why`: the $sc scenario is skipped"; $Scenarios = @($Scenarios | Where-Object { $_ -ne $sc }) }
}
# conversation prompts are given to the engine as token ids built by chatids.py (Python + `nc tokens` + `nc run --ids-file`)
$ConvOk = [bool]($PyExe -and $Features.tokens -and $Features.ids_file)
if (-not $ConvOk) {
    $conv = @($PromptSet | Where-Object { (Get-PType $_.id) -eq 'conversation' } | ForEach-Object { $_.id })
    if ($conv.Count) {
        Write-Host ("run_bench: conversation prompts ({0}) need Python, ``nc tokens`` and ``nc run --ids-file``: they are left out" -f ($conv -join ', '))
        $Prompts = @($Prompts | Where-Object { $conv -notcontains $_ })
        $TeachPrompts = @($TeachPrompts | Where-Object { $conv -notcontains $_ })
        $DomainPrompts = @($DomainPrompts | Where-Object { $conv -notcontains $_ })
    }
}

# ------------------------------------------------------------------ machine checks (refuse instead of freezing the machine)
$Inv = [Globalization.CultureInfo]::InvariantCulture
$script:FreeRam = 0.0; $script:Gpu0 = $null
Invoke-Guarded 'nc bench machine check' {
    # a short wait (2 minutes at most) lets a program that is just finishing give its memory back
    $want = $(if ($RamDefault) { 12.0 } elseif ($RamGbN -gt 0) { $RamGbN + $RamMarginGb } else { 2 + $RamMarginGb })
    for ($w = 0; $w -lt 24; $w++) {
        $script:FreeRam = Get-FreeRamGb
        $script:Gpu0 = Get-GpuNow
        $vramOk = (-not $script:Gpu0) -or ($script:Gpu0.vram_free_gb -ge $MinVramFreeGb)
        if ($script:FreeRam -ge $want -and $vramOk) { break }
        if ($w -eq 0) { Write-Host 'run_bench: waiting up to 2 minutes for free RAM / VRAM ...' }
        Start-Sleep -Seconds 5
    }
}
$FreeRam = $script:FreeRam; $Gpu0 = $script:Gpu0
if ($RamDefault) {
    # no --ram-gb: the engine sizes its own arena; the same minimum as a 'default' point of the memory sweep
    if ($FreeRam -lt 12.0) { Stop-Bench ("only {0:n1} GB of RAM are free: runs at the engine's default arena need 12 GB. Close programs and try again." -f $FreeRam) }
} else {
    if ($RamGbN -le 0) { $RamGbN = [math]::Floor([math]::Min(17.0, $FreeRam - $RamMarginGb)) }
    if ($RamGbN -lt 2) { Stop-Bench ("only {0:n1} GB of RAM are free: the engine needs an arena of at least 2 GB plus {1} GB. Close programs and try again." -f $FreeRam, $RamMarginGb) }
    if ($FreeRam -lt $RamGbN + $RamMarginGb) {
        Stop-Bench ("{0:n1} GB of RAM are free; runs with a {1} GB arena need {2:n1} GB (arena + {3} GB for the engine and the system). Close programs, or pass a smaller -RamGb." -f $FreeRam, $RamGbN, ($RamGbN + $RamMarginGb), $RamMarginGb)
    }
}
if ($Gpu0 -and $Gpu0.vram_free_gb -lt $MinVramFreeGb) {
    Stop-Bench ("{0:n1} GB of VRAM are free; the engine needs about {1} GB (dense model 6.1 GB, caches, 1 GB left to the desktop). Close GPU programs (games, browsers with video, other models) and try again." -f $Gpu0.vram_free_gb, $MinVramFreeGb)
}
if (-not $Gpu0) { Write-Host 'run_bench: nvidia-smi not found: free VRAM is not checked and the GPU is not recorded' }
$MainRam = $(if ($RamDefault) { 'default' } else { [string]::Format($Inv, '{0:0.##}', $RamGbN) })

# ------------------------------------------------------------------ plan
$Plan = New-Object System.Collections.Generic.List[object]
$Skipped = New-Object System.Collections.Generic.List[object]

# The usage statistics a run starts from ("start" of a run):
#   main  = a fresh copy of -UsageFile (auto: usage.bin next to the engine; none: no file)
#   fresh = no usage file: what a new installation starts from (the published tree ships no usage file)
#   warm  = a fresh copy of the statistics learnt by the teaching runs (coldwarm scenario)
#   teach = the teaching chain itself: every teaching run reads and updates the same file, starting from none
$usageSrc = ''
if ($UsageFile -eq 'auto') { $cand = Join-Path ([IO.Path]::GetDirectoryName($Engine)) 'usage.bin'; if (Test-Path -LiteralPath $cand) { $usageSrc = $cand } }
elseif ($UsageFile -ne 'none') { if (-not (Test-Path -LiteralPath $UsageFile -PathType Leaf)) { Stop-Bench "usage file not found: $UsageFile" }; $usageSrc = $UsageFile }

function New-Run([string]$Scen, [string]$Kind, [string]$PromptId, [string]$Ram, [int]$Rep, [string]$Start = 'main') {
    $p = $PromptById[$PromptId]
    $pt = Get-PType $PromptId
    return [ordered]@{ id = ''; job = 0; scenario = $Scen; kind = $Kind; prompt = $PromptId; prompt_file = ('prompts/' + $p.file); ptype = $pt
                       pset = (Get-PSet $PromptId); domain = [string]$p.domain
                       seed = [int64]$p.seed; effort = [string]$p.effort; tokens = $Tokens; ram = $Ram; ingest = ''; ctx_target = 0
                       repeat = $Rep; session_role = ''; session_pair = ''; save_at = 0; start = $Start; command = 'run'; tag = ''
                       shape_in = 0; shape_out = 0; cw_role = ''; cw_first = 0; teach_index = -1 }
}

# ---- INGESTION: the one place to complete once the engine has --ingest auto|pass|steps --------------------------------
# A binary whose usage text lists "--ingest auto|pass|steps" ingests long prompts with the layer-major pass by default
# ("auto": prompts of 150 tokens and more); token steps can be forced with --ingest steps. For each context size this
# returns the ingestion modes to measure: '' = the engine's default (what users get), 'steps' = forced token steps (for
# the comparison, only up to StepsCompareMax tokens because it is slow). A binary without the option ingests token by
# token: sizes above StepsMax are then skipped (64K tokens by token steps take about half an hour).
# The run report of such a binary has an "ingest" object (tried, result, tokens_per_s, ...) that summarize.py reads; a
# binary without it is reported as "token steps".
function Get-IngestModes([int]$Size) {
    if ($Features.ingest) {
        $m = @('')
        if ($Size -le $Prof.StepsCompareMax) { $m += 'steps' }
        return , $m
    }
    if ($Size -le $Prof.StepsMax) { return , @('') }
    return , @()
}
function Get-IngestArgs([string]$Mode) {
    if ($Mode -and $Features.ingest) { return @('--ingest', $Mode) }
    return @()
}
# ----------------------------------------------------------------------------------------------------------------------

$OtherRam = ''
foreach ($pt in $RamSweep) { if ($pt -ne 'default' -and $pt -ne $MainRam) { $OtherRam = $pt; break } }
$halfOf = $(if ($RamDefault) { [math]::Min(17.0, $FreeRam - $RamMarginGb) } else { $RamGbN })
if (-not $OtherRam) { $OtherRam = [string]::Format($Inv, '{0:0.##}', [math]::Max(2, [math]::Floor($halfOf / 2))) }

$CtxReps = @{}
foreach ($sz in $CtxSizes) { if ($sz -le 4096) { $CtxReps[$sz] = $Repeats } else { $CtxReps[$sz] = [math]::Max(1, [math]::Min(2, $Repeats)) } }
if ($Scenarios -contains 'context') {
    foreach ($sz in $CtxSizes) {
        if ((Get-IngestModes $sz).Count -eq 0) {
            $Skipped.Add([ordered]@{ scenario = 'context'; ctx_target = $sz; reason = 'this binary has no --ingest option: token steps would take too long at this size' })
        }
    }
}

# fixed request shapes: the engine's default ingestion; without --ingest only the sizes token steps can do in reasonable time
$ShapeOk = @()
if ($Scenarios -contains 'shapes') {
    foreach ($sh in $ShapeList) {
        if ($Features.ingest -or $sh[0] -le $Prof.StepsMax) { $ShapeOk += , $sh }
        else { $Skipped.Add([ordered]@{ scenario = 'shapes'; ctx_target = $sh[0]; shape = ('{0}x{1}' -f $sh[0], $sh[1]); reason = 'this binary has no --ingest option: token steps would take too long at this size' }) }
    }
}
$ShapeReps = [math]::Max(1, [math]::Min($Prof.ShapeRepeats, $Repeats))
$HeldReps = [math]::Max(1, [math]::Min($Prof.HeldRepeats, $Repeats))
$CwReps = [math]::Max(1, [math]::Min($Prof.CwRepeats, $Repeats))
$HeldStarts = @('fresh')
if ($usageSrc) { $HeldStarts = @('fresh', 'main') }       # without a usage file "main" is the fresh start already

$Jobs = New-Object System.Collections.Generic.List[object]     # a job = runs made back to back (one lock acquisition)
for ($r = 0; $r -lt $Repeats; $r++) {
    $queues = [ordered]@{}
    if ($Scenarios -contains 'gen') {
        $q = New-Object System.Collections.Generic.List[object]
        $n = $Prompts.Count
        for ($i = 0; $i -lt $n; $i++) { $q.Add(@(New-Run 'gen' 'short' $Prompts[($i + $r) % $n] $MainRam $r)) }
        $queues['gen'] = $q
    }
    if ($Scenarios -contains 'memory') {
        $q = New-Object System.Collections.Generic.List[object]
        $pts = @($RamSweep | Where-Object { $_ -ne $MainRam })
        if (-not ($Scenarios -contains 'gen' -and $Prompts -contains $SweepPrompt)) { $pts = @($MainRam) + $pts }
        $n = $pts.Count
        for ($i = 0; $i -lt $n; $i++) { $q.Add(@(New-Run 'memory' 'short' $SweepPrompt $pts[($i + $r) % $n] $r)) }
        $queues['memory'] = $q
    }
    if ($Scenarios -contains 'context') {
        $q = New-Object System.Collections.Generic.List[object]
        foreach ($sz in $CtxSizes) {
            if ($r -ge $CtxReps[$sz]) { continue }
            foreach ($m in (Get-IngestModes $sz)) {
                $x = New-Run 'context' 'ctx' $SweepPrompt $MainRam $r
                $x.prompt = "ctx$sz"; $x.prompt_file = "longctx/ctx_$sz.txt"; $x.seed = 5501; $x.effort = 'high'
                $x.tokens = $Prof.CtxGen; $x.ingest = $m; $x.ctx_target = $sz
                $q.Add(@($x))
            }
        }
        $queues['context'] = $q
    }
    if ($Scenarios -contains 'shapes' -and $r -lt $ShapeReps) {
        $q = New-Object System.Collections.Generic.List[object]
        foreach ($sh in $ShapeOk) {
            $x = New-Run 'shapes' 'shape' $SweepPrompt $MainRam $r
            $x.prompt = ('shape{0}x{1}' -f $sh[0], $sh[1]); $x.prompt_file = "longctx/ctx_$($sh[0]).ids"; $x.ptype = 'ids'
            $x.pset = ''; $x.domain = ''; $x.seed = 0; $x.effort = 'ids'; $x.command = 'bench'
            $x.tokens = $sh[1]; $x.ctx_target = $sh[0]; $x.shape_in = $sh[0]; $x.shape_out = $sh[1]
            $q.Add(@($x))
        }
        $queues['shapes'] = $q
    }
    if ($Scenarios -contains 'heldout' -and $r -lt $HeldReps) {
        $q = New-Object System.Collections.Generic.List[object]
        # the two starts of a prompt back to back, in alternating order, so that a drift of the machine during the
        # scenario cannot favour one start over the other
        for ($hi = 0; $hi -lt $HeldOut.Count; $hi++) {
            $sts = @($HeldStarts)
            if (($hi + $r) % 2 -eq 1) { [array]::Reverse($sts) }
            foreach ($st in $sts) { $q.Add(@(New-Run 'heldout' 'short' $HeldOut[$hi] $MainRam $r $st)) }
        }
        # the standard prompts from the same fresh start, for a like-for-like comparison (their main-start runs are the
        # generation scenario's); spread evenly among the held-out runs rather than appended at the end
        # (without a usage file the generation scenario's runs are fresh-start runs already)
        if ($Prof.HeldStdFresh -and ($usageSrc -or $Scenarios -notcontains 'gen')) {
            $nStd = $Prompts.Count
            for ($si = 0; $si -lt $nStd; $si++) {
                $pos = [int][math]::Floor(($si + 1) * ($q.Count + $si) / ($nStd + 1))
                $q.Insert([math]::Min($pos, $q.Count), @(New-Run 'heldout' 'short' $Prompts[$si] $MainRam $r 'fresh'))
            }
        }
        $queues['heldout'] = $q
    }
    if ($Scenarios -contains 'domain') {
        $q = New-Object System.Collections.Generic.List[object]
        foreach ($id in $DomainPrompts) {
            if ($Scenarios -contains 'gen' -and $Prompts -contains $id) { continue }
            $q.Add(@(New-Run 'domain' 'short' $id $MainRam $r))
        }
        $queues['domain'] = $q
    }
    if ($Scenarios -contains 'coldwarm' -and $r -lt $CwReps) {
        $q = New-Object System.Collections.Generic.List[object]
        $order = @('fresh', 'warm')
        if ($r % 2 -eq 1) { $order = @('warm', 'fresh') }
        foreach ($st in $order) {
            $budgets = @($ColdWarmTokens)
            if ($ColdWarmFirst -gt 0) { $budgets += $ColdWarmFirst }
            foreach ($b in $budgets) {
                $x = New-Run 'coldwarm' 'short' $ColdWarmPrompt $MainRam $r $st
                $x.tokens = $b; $x.cw_role = $(if ($st -eq 'fresh') { 'cold' } else { 'warm' }); $x.cw_first = $ColdWarmFirst
                if ($b -ne $ColdWarmTokens) { $x.tag = "t$b" }
                $q.Add(@($x))
            }
        }
        $queues['coldwarm'] = $q
    }
    if ($Scenarios -contains 'session' -and $r -lt $Prof.SessionRuns) {
        $q = New-Object System.Collections.Generic.List[object]
        $a = New-Run 'session' 'session' $SessionPrompt $MainRam $r
        $b = New-Run 'session' 'session' $SessionPrompt $OtherRam $r
        $half = [int][math]::Floor($Tokens / 2)
        $a.session_role = 'save'; $a.save_at = $half
        $b.session_role = 'load'; $b.save_at = $half; $b.tokens = $Tokens - $half
        $q.Add(@($a, $b))
        $queues['session'] = $q
    }
    # interleave: one job of each scenario in turn, the scenario order reversed every other repeat
    $names = @($queues.Keys)
    if ($r % 2 -eq 1) { [array]::Reverse($names) }
    $more = $true
    while ($more) {
        $more = $false
        foreach ($nm in $names) {
            $q = $queues[$nm]
            if ($q.Count -gt 0) { $Jobs.Add($q[0]); $q.RemoveAt(0); $more = $true }
        }
    }
}
# determinism: at least two runs of the same prompt and seed at the main arena and one at another arena
if ($Scenarios -contains 'determinism') {
    $atMain = 0; $atOther = 0
    foreach ($j in $Jobs) { foreach ($x in $j) {
        if ($x.kind -eq 'short' -and $x.prompt -eq $SweepPrompt -and $x.tokens -eq $Tokens) { if ($x.ram -eq $MainRam) { $atMain++ } else { $atOther++ } }
    } }
    $extra = @()
    for ($k = $atMain; $k -lt 2; $k++) { $extra += , @(New-Run 'determinism' 'short' $SweepPrompt $MainRam 0) }
    if ($atOther -lt 1) { $extra += , @(New-Run 'determinism' 'short' $SweepPrompt $OtherRam 0) }
    # spread them: after the first job, then at the end
    $pos = [math]::Min(1, $Jobs.Count)
    foreach ($e in $extra) { $Jobs.Insert($pos, $e); $pos = [math]::Min($pos + 2, $Jobs.Count) }
}
# coldwarm: the teaching runs come first, two per lock acquisition. They start from no usage file and every one updates
# the same file (work\usage_learn.bin); the warm runs start from a frozen copy of it. The teaching prompts are the
# standard prompts (never the measured held-out prompt: checked above), each with another seed on every round.
if ($Scenarios -contains 'coldwarm' -and @($Jobs | ForEach-Object { $_ } | Where-Object { $_.cw_role -eq 'warm' }).Count -gt 0) {
    $teach = @()
    for ($t = 0; $t -lt $TeachRuns; $t++) {
        $id = $TeachPrompts[$t % $TeachPrompts.Count]
        $round = [math]::Floor($t / $TeachPrompts.Count)
        $x = New-Run 'coldwarm' 'teach' $id $MainRam 0 'teach'
        $x.tokens = $TeachTokens; $x.seed = [int64]$PromptById[$id].seed + 7919 * ($round + 1); $x.teach_index = $t
        $teach += $x
    }
    $ins = 0
    for ($t = 0; $t -lt $teach.Count; $t += 2) {
        $grp = @($teach[$t]); if ($t + 1 -lt $teach.Count) { $grp += $teach[$t + 1] }
        $Jobs.Insert($ins, $grp); $ins++
    }
}
$k = 0
for ($ji = 0; $ji -lt $Jobs.Count; $ji++) {
    foreach ($x in $Jobs[$ji]) {
        $k++
        $tag = $x.prompt
        $x.id = '{0:d3}_{1}_{2}_ram{3}{4}_r{5}' -f $k, $x.scenario, $tag, ($x.ram -replace '\.', 'p'), $(if ($x.ingest) { '_' + $x.ingest } else { '' }), ($x.repeat + 1)
        if ($x.start -ne 'main') { $x.id += '_' + $x.start }
        if ($x.kind -eq 'teach') { $x.id += ('{0}' -f ($x.teach_index + 1)) }
        if ($x.tag) { $x.id += '_' + $x.tag }
        if ($x.session_role) { $x.id += '_' + $x.session_role }
        $x.job = $ji + 1
        $Plan.Add($x)
    }
}
foreach ($x in $Plan) { if ($x.session_role -eq 'load') { $x.session_pair = ($Plan | Where-Object { $_.job -eq $x.job -and $_.session_role -eq 'save' } | Select-Object -First 1).id } }
foreach ($x in $Plan) { if ($x.session_role -eq 'save') { $x.session_pair = $x.id } }

function Get-EstimateSec($x) {
    $s = 18.0 + $x.tokens / 45.0
    if ($x.kind -eq 'ctx' -or $x.kind -eq 'shape') {
        $s = 18.0 + $x.tokens / 30.0          # generation is slower with a long context in place
        if ($Features.ingest -and $x.ingest -ne 'steps') { $s += $x.ctx_target / 1000.0 } else { $s += $x.ctx_target / 35.0 }
    }
    return $s
}
$EstTotal = 0.0
foreach ($x in $Plan) { $EstTotal += Get-EstimateSec $x }

Write-Host ("nc benchmark: profile {0}, {1} repeat(s), scenarios {2}; {3} runs, about {4:n0} min on the reference machine" -f $BenchProfile, $Repeats, ($Scenarios -join ', '), $Plan.Count, ($EstTotal / 60.0))
Write-Host ("  engine {0}; RAM arena {1} (memory sweep: {2}); {3} generated tokens per run; ingestion option in this binary: {4}" -f [IO.Path]::GetFileName($Engine), $(if ($RamDefault) { "the engine's default" } else { "$MainRam GB" }), (($RamSweep) -join ', '), $Tokens, $(if ($Features.ingest) { 'yes' } else { 'no (token steps)' }))
Write-Host ("  usage statistics: main start = {0}; fresh start = none" -f $(if ($usageSrc) { 'a copy of ' + [IO.Path]::GetFileName($usageSrc) } else { 'none' }))
Write-Host ([string]::Format($Inv, "  extra engine options: {0}; RAM margin beyond the arena: {1} GB", $(if ($EngineArgList.Count) { $EngineArgList -join ' ' } else { 'none' }), $RamMarginGb))
Write-Host ("  expert files: {0}; second (compact records): {1}" -f $(if ($ExpPath) { [IO.Path]::GetFileName($ExpPath) } else { $ExpertFile }), $(if (-not $Features.expfile2) { 'not in this binary' } elseif ($Exp2Path) { [IO.Path]::GetFileName($Exp2Path) } else { $ExpertFile2 }))
foreach ($s in $Skipped) { Write-Host ("  skipped: {0} {1} tokens: {2}" -f $s.scenario, $s.ctx_target, $s.reason) }
if ($DryRun) {
    foreach ($x in $Plan) { Write-Host ("  [{0,3}] {1,-50} {2,-11} prompt {3,-15} ram {4,-7} tokens {5,4} start {6,-5} ingest {7}" -f $x.job, $x.id, $x.scenario, $x.prompt, $x.ram, $x.tokens, $x.start, $(if ($x.ingest) { $x.ingest } else { 'default' })) }
    Write-Host 'dry run: nothing was run or written'
    exit 0
}

# ------------------------------------------------------------------ output folder
if (-not $OutDir) { $OutDir = Join-Path $BenchDir ('results\' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$OutDir = Resolve-Full $OutDir
if ((Test-Path -LiteralPath $OutDir) -and (Get-ChildItem -LiteralPath $OutDir -Force | Select-Object -First 1)) { Stop-Bench "the output folder is not empty: $OutDir (give a new -OutDir)" }
$Work = Join-Path $OutDir 'work'
$RunsDir = Join-Path $OutDir 'runs'
$LogsDir = Join-Path $OutDir 'logs'
$RawDir = Join-Path $Work 'raw'
foreach ($d in $OutDir, $Work, $RunsDir, $LogsDir, $RawDir) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$drv = Get-PSDrive -Name $OutDir.Substring(0, 1) -ErrorAction SilentlyContinue
if ($drv -and $drv.Free -lt $MinDiskFreeGb * 1GB) { Stop-Bench ("only {0:n1} GB free on the drive of the output folder; {1} GB are needed" -f ($drv.Free / 1GB), $MinDiskFreeGb) }

# ------------------------------------------------------------------ privacy: what may appear in reports and logs
# Run reports and console output contain absolute paths (usage file, expert file, session files). Everything kept in
# the output folder goes through Protect-Text: known folders become placeholders, any other absolute path is reduced
# to its file name, and the account and host names are replaced.
$Placeholders = New-Object System.Collections.Generic.List[object]
function Add-Placeholder([string]$Path, [string]$Tag) {
    if (-not $Path -or $Path.Length -lt 4) { return }
    $p = $Path.TrimEnd('\', '/')
    foreach ($v in @($p, $p.Replace('\', '/'), $p.Replace('\', '\\'))) { $Placeholders.Add(@($v, $Tag)) }
}
Add-Placeholder $Work '<out>/work'
Add-Placeholder $OutDir '<out>'
Add-Placeholder $BenchDir '<bench>'
Add-Placeholder $RepoRoot '<repo>'
Add-Placeholder ([IO.Path]::GetDirectoryName($Engine)) '<engine-dir>'
Add-Placeholder $Checkpoint '<model>'
if ($ExpPath) { Add-Placeholder ([IO.Path]::GetDirectoryName($ExpPath)) '<expert-file-dir>' }
Add-Placeholder $env:USERPROFILE '<home>'
Add-Placeholder $env:TEMP '<temp>'
$sorted = @($Placeholders | Sort-Object { $_[0].Length } -Descending)
$AbsPathRx = New-Object System.Text.RegularExpressions.Regex('(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|\\|/)[^"\s<>|*?]*', 'CultureInvariant')
$UncRx = New-Object System.Text.RegularExpressions.Regex('\\\\\\\\[^"\s<>|*?]+|(?<![A-Za-z0-9:])\\\\[A-Za-z0-9._-]+\\[^"\s<>|*?]+', 'CultureInvariant')
$Names = @()
foreach ($n in @($env:USERNAME, $env:COMPUTERNAME, $(if ($env:USERPROFILE) { Split-Path $env:USERPROFILE -Leaf } else { '' }))) {
    if ($n -and $n.Length -ge 3) { $Names += $n }
}
function Protect-Text([string]$Text) {
    if (-not $Text) { return $Text }
    $t = $Text
    foreach ($ph in $sorted) { $t = [regex]::Replace($t, [regex]::Escape($ph[0]), $ph[1], 'IgnoreCase') }
    $t = $AbsPathRx.Replace($t, { param($m) $leaf = @($m.Value -split '[\\/]+' | Where-Object { $_ }) | Select-Object -Last 1; '<path>/' + $leaf })
    $t = $UncRx.Replace($t, { param($m) $leaf = @($m.Value -split '[\\/]+' | Where-Object { $_ }) | Select-Object -Last 1; '<path>/' + $leaf })
    # the names wherever they are (any case, also inside a word), except inside JSON keys (written by the engine and this
    # script, never personal): an account named e.g. "gen" must not turn the key "gen_tps" of a run report into another key
    foreach ($n in $Names) {
        $t = [regex]::Replace($t, '("[A-Za-z0-9_]+"(?=\s*:))|' + [regex]::Escape($n), { param($m) if ($m.Groups[1].Success) { $m.Value } else { '<redacted>' } }, 'IgnoreCase')
    }
    return $t
}

# ------------------------------------------------------------------ environment (hardware by model, never by name)
function Get-DiskInfo([string]$Path) {
    try {
        $letter = (Resolve-Full $Path).Substring(0, 1)
        $part = Get-Partition -DriveLetter $letter -ErrorAction Stop | Select-Object -First 1
        $disk = $part | Get-Disk -ErrorAction Stop
        $media = ''
        try { $media = [string](Get-PhysicalDisk -ErrorAction Stop | Where-Object { [string]$_.DeviceId -eq [string]$disk.Number } | Select-Object -First 1).MediaType } catch {}
        return [ordered]@{ model = [string]$disk.FriendlyName; bus = [string]$disk.BusType; media = $media; size_gb = [math]::Round($disk.Size / 1e9) }
    } catch { return [ordered]@{ model = 'unknown'; bus = 'unknown'; media = ''; size_gb = $null } }
}
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$cs = Get-CimInstance Win32_ComputerSystem
$os = Get-CimInstance Win32_OperatingSystem
$ramSpeed = $null
try { $ramSpeed = (Get-CimInstance Win32_PhysicalMemory | Measure-Object -Property ConfiguredClockSpeed -Maximum).Maximum } catch {}
$gpuInfo = [ordered]@{ name = 'unknown'; vram_total_gib = $null; driver = 'unknown'; pcie = '' }
if ($NvSmi) {
    try {
        $r = Invoke-Capture $NvSmi @('--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max', '--format=csv,noheader,nounits')
        $f = ($r.Out -split "`n")[0].Split(',')
        $gpuInfo = [ordered]@{ name = $f[0].Trim(); vram_total_gib = [math]::Round([double]$f[1].Trim() / 1024.0, 1); driver = $f[2].Trim(); pcie = ('gen {0} x{1}' -f $f[3].Trim(), $f[4].Trim()) }
    } catch {}
}
$power = ''
try { $pc = (& powercfg /getactivescheme) -join ' '; if ($pc -match '\(([^)]+)\)') { $power = $Matches[1] } } catch {}
$engHash = (Get-FileHash -LiteralPath $Engine -Algorithm SHA256).Hash.ToLowerInvariant()

# usage statistics the runs start from (copied once: the original is never touched again)
$UsageStart = ''
if ($usageSrc) { $UsageStart = Join-Path $Work 'usage_start.bin'; Copy-Item -LiteralPath $usageSrc -Destination $UsageStart -Force }

$promptInfo = @()
foreach ($p in $PromptSet) {
    $pf = Join-Path $BenchDir ('prompts\' + $p.file)
    if (Test-Path -LiteralPath $pf) { $promptInfo += [ordered]@{ id = $p.id; file = 'prompts/' + $p.file; seed = $p.seed; effort = $p.effort; set = (Get-PSet $p.id); domain = [string]$p.domain
                                                                 type = (Get-PType $p.id); sha256 = (Get-FileHash -LiteralPath $pf -Algorithm SHA256).Hash.ToLowerInvariant() } }
}
# special token ids (the end-of-answer id lets the summary say where an answer ended inside a fixed request shape)
$Specials = $null
if ($PyExe) {
    $r = Invoke-Capture $PyExe ($PyPre + @('-I', (Join-Path $BenchDir 'chatids.py'), '--specials', '--ckpt', $Checkpoint))
    if ($r.Code -eq 0) { try { $Specials = $r.Out.Trim() | ConvertFrom-Json } catch {} }
}
$EnvRec = [ordered]@{
    schema      = 'nc-bench-env/1'
    started_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    profile     = $BenchProfile
    repeats     = $Repeats
    scenarios   = $Scenarios
    tokens      = $Tokens
    ram_gb      = $MainRam
    ram_sweep   = $RamSweep
    sweep_prompt = $SweepPrompt
    session_prompt = $SessionPrompt
    context_sizes = $CtxSizes
    context_gen_tokens = $Prof.CtxGen
    busy_cores  = $BusyCores
    ram_margin_gb = $RamMarginGb
    engine_args = $EngineArgList
    usage_start = $(if ($usageSrc) { 'copy of ' + [IO.Path]::GetFileName($usageSrc) } else { 'none (cold start)' })
    fresh_start = 'none: no usage file, as in a new installation (the published tree ships no usage file)'
    shapes      = @($ShapeList | ForEach-Object { [ordered]@{ prompt_tokens_target = $_[0]; output_tokens = $_[1] } })
    shape_command = 'nc bench --ids-file (greedy; no end-of-answer stop, so exactly the requested tokens are generated)'
    heldout     = [ordered]@{ prompts = $HeldOut; starts = $HeldStarts; repeats = $HeldReps; standard_fresh = [bool]($Prof.HeldStdFresh -and ($usageSrc -or $Scenarios -notcontains 'gen')) }
    domain_prompts = $DomainPrompts
    coldwarm    = [ordered]@{ prompt = $ColdWarmPrompt; tokens = $ColdWarmTokens; first = $ColdWarmFirst; repeats = $CwReps
                              teach_runs = $TeachRuns; teach_prompts = $TeachPrompts; teach_tokens = $TeachTokens }
    sample_s    = $SampleSec
    tokenizer   = $Specials
    expert_file_option = $(if ($ExpPath) { 'path: ' + [IO.Path]::GetFileName($ExpPath) } else { $ExpertFile })
    expert_file2_option = $(if (-not $Features.expfile2) { 'none (engine without --expfile2)' } elseif ($Exp2Path) { 'path: ' + [IO.Path]::GetFileName($Exp2Path) } else { $ExpertFile2 })
    engine      = [ordered]@{ file = [IO.Path]::GetFileName($Engine); bytes = (Get-Item -LiteralPath $Engine).Length; sha256 = $engHash; features = $Features }
    gpu         = $gpuInfo
    cpu         = [ordered]@{ model = ([string]$cpu.Name).Trim(); cores = $cpu.NumberOfCores; threads = $cpu.NumberOfLogicalProcessors }
    ram         = [ordered]@{ total_gb = [math]::Round($cs.TotalPhysicalMemory / 1GB, 1); speed_mts = $ramSpeed; free_at_start_gb = [math]::Round($FreeRam, 1) }
    os          = [ordered]@{ name = [string]$os.Caption; version = [string]$os.Version; build = [string]$os.BuildNumber; power_plan = $power }
    disk_model  = Get-DiskInfo $Checkpoint
    disk_expert_file = $(if ($ExpPath) { Get-DiskInfo $ExpPath } else { $null })
    disk_expert_file2 = $(if ($Exp2Path) { Get-DiskInfo $Exp2Path } else { $null })
    vram_free_at_start_gb = $(if ($Gpu0) { $Gpu0.vram_free_gb } else { $null })
    prompts     = $promptInfo
    skipped     = $Skipped
}
Write-Utf8 (Join-Path $OutDir 'env.json') (Protect-Text (ConvertTo-JsonText $EnvRec))
Write-Utf8 (Join-Path $OutDir 'plan.json') (Protect-Text (ConvertTo-JsonText ([ordered]@{ schema = 'nc-bench-plan/1'; runs = $Plan; skipped = $Skipped })))

# ------------------------------------------------------------------ long-context prompts
$LongCtx = $null
if ($Scenarios -contains 'context' -or $Scenarios -contains 'shapes') {
    $lcDir = Join-Path $Work 'longctx'
    New-Item -ItemType Directory -Force -Path $lcDir | Out-Null
    $sizesNeeded = @($Plan | Where-Object { $_.kind -eq 'ctx' -or $_.kind -eq 'shape' } | ForEach-Object { $_.ctx_target } | Sort-Object -Unique)
    if ($sizesNeeded.Count -gt 0) {
        Write-Host ("assembling the long-context prompts ({0} tokens) from {1}\src ..." -f ($sizesNeeded -join ', '), '<repo>')
        $script:lcr = $null
        Invoke-Guarded 'bench longctx tokens' {
            $script:lcr = Invoke-Capture $PyExe ($PyPre + @('-I', (Join-Path $BenchDir 'longctx.py'), '--repo', $RepoRoot, '--engine', $Engine, '--ckpt', $Checkpoint,
                                                            '--out', $lcDir, '--sizes', ($sizesNeeded -join ',')))
        }
        Write-Host (Protect-Text $script:lcr.Out.TrimEnd())
        if ($script:lcr.Code -ne 0) { Stop-Bench ('long-context prompts failed: ' + (Protect-Text $script:lcr.Err.Trim())) }
        $lcText = Get-Content -LiteralPath (Join-Path $lcDir 'longctx.json') -Raw -Encoding UTF8
        Write-Utf8 (Join-Path $OutDir 'longctx.json') (Protect-Text $lcText)
        $LongCtx = $lcText | ConvertFrom-Json
        foreach ($e in $LongCtx.sizes) {
            if ($e.PSObject.Properties.Name -contains 'skipped') {
                foreach ($x in @($Plan | Where-Object { ($_.kind -eq 'ctx' -or $_.kind -eq 'shape') -and $_.ctx_target -eq $e.target })) { $x.kind = 'skip'; $x.skip_reason = 'long prompt: ' + $e.skipped }
            }
        }
    }
}

# ------------------------------------------------------------------ conversation prompts: token ids in the engine's chat format
$ConvInfo = [ordered]@{}
$convIds = @($Plan | Where-Object { $_.ptype -eq 'conversation' -and $_.kind -ne 'skip' } | ForEach-Object { $_.prompt } | Sort-Object -Unique)
if ($convIds.Count -gt 0) {
    $idsDir = Join-Path $Work 'ids'
    New-Item -ItemType Directory -Force -Path $idsDir | Out-Null
    foreach ($cid in $convIds) {
        $script:ccr = $null
        Invoke-Guarded 'bench chat ids' {
            $script:ccr = Invoke-Capture $PyExe ($PyPre + @('-I', (Join-Path $BenchDir 'chatids.py'), '--engine', $Engine, '--ckpt', $Checkpoint,
                                                            '--conv', (Join-Path $BenchDir ('prompts\' + $PromptById[$cid].file)), '--effort', [string]$PromptById[$cid].effort,
                                                            '--out', (Join-Path $idsDir "$cid.ids")))
        }
        if ($script:ccr.Code -eq 0) {
            $ci = $script:ccr.Out.Trim() | ConvertFrom-Json
            $ConvInfo[$cid] = [ordered]@{ tokens = $ci.tokens; ids_sha256 = $ci.sha256; turns = $ci.turns }
            Write-Host ("conversation prompt {0}: {1} turns, {2} tokens, ids sha256 {3}" -f $cid, $ci.turns, $ci.tokens, $ci.sha256.Substring(0, 16))
        } else {
            $why = 'conversation ids failed: ' + (Protect-Text $script:ccr.Err.Trim())
            Write-Host "run_bench: $why"
            foreach ($x in @($Plan | Where-Object { $_.prompt -eq $cid })) { $x.kind = 'skip'; $x.skip_reason = $why }
        }
    }
    Write-Utf8 (Join-Path $OutDir 'conversations.json') (Protect-Text (ConvertTo-JsonText $ConvInfo))
}

# ------------------------------------------------------------------ one run
$LatRx = 'generation latency per token \([^)]*\): mean ([\d.]+), median ([\d.]+), p90 ([\d.]+), p99 ([\d.]+), max ([\d.]+)'
$MissRx = 'SSD misses per generated token: mean ([\d.]+), median ([\d.]+), p90 ([\d.]+), p99 ([\d.]+), max ([\d.]+)'
$script:Done = 0
$script:SessionFiles = @{}

function Write-Meta($x, $Meta) {
    $rec = [ordered]@{}
    foreach ($k in $x.Keys) { $rec[$k] = $x[$k] }
    foreach ($k in $Meta.Keys) { $rec[$k] = $Meta[$k] }
    Write-Utf8 (Join-Path $RunsDir ($x.id + '.meta.json')) (Protect-Text (ConvertTo-JsonText $rec))
}

function Invoke-Run($x) {
    $script:Done++
    $meta = [ordered]@{ schema = 'nc-bench-run/1'; started_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'); flags = @(); exit_code = $null
                        timed_out = $false; wall_s = $null; report = $false; pre = $null; latency_ms = $null; misses_dist = $null; prompt_sha256 = '' }
    $head = '[{0}/{1}] {2}' -f $script:Done, $Plan.Count, $x.id
    if ($x.kind -eq 'skip') { $meta.flags = @('skipped: ' + $x.skip_reason); Write-Meta $x $meta; Write-Host "$head SKIPPED ($($x.skip_reason))"; return }
    # what the engine reads: a prompt text, the token ids of a long prompt (shapes), or the ids of a conversation
    if ($x.kind -eq 'ctx' -or $x.kind -eq 'shape') { $pf = Join-Path (Join-Path $Work 'longctx') ([IO.Path]::GetFileName($x.prompt_file)) }
    elseif ($x.ptype -eq 'conversation') { $pf = Join-Path (Join-Path $Work 'ids') ($x.prompt + '.ids') }
    else { $pf = Join-Path (Join-Path $BenchDir 'prompts') ([IO.Path]::GetFileName($x.prompt_file)) }
    if ($x.session_role -ne 'load') { $meta.prompt_sha256 = (Get-FileHash -LiteralPath $pf -Algorithm SHA256).Hash.ToLowerInvariant() }
    # free RAM before the run: wait up to a minute, then skip (recorded, not dropped). Long prompts need more: the
    # layer-major pass plans about 1 GB of host memory (and refuses to run unless --ingest-keep-gb, 1.5 GB by default,
    # stays available after that).
    $need = $(if ($x.ram -eq 'default') { 12.0 } else { [double]$x.ram + $RamMarginGb })
    if ($x.ctx_target -ge 32768) { $need += 1.5 }
    $free = Get-FreeRamGb
    for ($w = 0; $w -lt 12 -and $free -lt $need; $w++) { Start-Sleep -Seconds 5; $free = Get-FreeRamGb }
    if ($free -lt $need) {
        $meta.flags = @(('skipped: {0:n1} GB of RAM free, {1:n1} GB needed' -f $free, $need))
        Write-Meta $x $meta; Write-Host "$head SKIPPED (low free RAM: $('{0:n1}' -f $free) GB)"; return
    }
    if ($x.session_role -eq 'load' -and -not $script:SessionFiles.ContainsKey($x.session_pair)) {
        $meta.flags = @('skipped: the session save run did not produce a session file'); Write-Meta $x $meta; Write-Host "$head SKIPPED (no session file)"; return
    }
    # nvidia-smi's utilisation is an average over its last sample period, which can still include the end of the previous
    # run: three samples half a second apart, and the GPU counts as busy only if it was busy in all of them
    $g = Get-GpuNow
    for ($gi = 0; $g -and $gi -lt 2 -and $g.util_pct -ge 30; $gi++) {
        Start-Sleep -Milliseconds 500
        $g2 = Get-GpuNow
        if ($g2) { if ($g2.util_pct -lt $g.util_pct) { $g.util_pct = $g2.util_pct }; if ($g2.vram_free_gb -gt $g.vram_free_gb) { $g.vram_free_gb = $g2.vram_free_gb; $g.vram_used_gb = $g2.vram_used_gb } }
    }
    $meta.pre = [ordered]@{ ram_free_gb = [math]::Round($free, 2); vram_free_gb = $(if ($g) { $g.vram_free_gb } else { $null }); gpu_util_pct = $(if ($g) { $g.util_pct } else { $null }) }
    if ($g -and $g.util_pct -ge 30) { $meta.flags += ('GPU busy before the run ({0} % utilisation)' -f $g.util_pct) }
    if ($g -and $g.vram_free_gb -lt $MinVramFreeGb) { $meta.flags += ('little free VRAM before the run ({0:n1} GB)' -f $g.vram_free_gb) }
    # the usage statistics this run starts from ("start", see the plan): always a private copy, except the teaching chain
    $uf = Join-Path $Work 'usage_run.bin'
    $meta.usage = [ordered]@{ start = $x.start; file_sha256 = $null }
    switch ($x.start) {
        'teach' { $uf = Join-Path $Work 'usage_learn.bin' }
        'fresh' { if (Test-Path -LiteralPath $uf) { Remove-Item -LiteralPath $uf -Force } }
        'warm' {
            $warm = Join-Path $Work 'usage_warm.bin'
            if (-not (Test-Path -LiteralPath $warm)) {
                # freeze the learnt statistics once, after the last teaching run (the teaching jobs all come first)
                $learn = Join-Path $Work 'usage_learn.bin'
                if (-not (Test-Path -LiteralPath $learn)) {
                    $meta.flags = @('skipped: the teaching runs left no usage file'); Write-Meta $x $meta; Write-Host "$head SKIPPED (no learnt usage file)"; return
                }
                Copy-Item -LiteralPath $learn -Destination $warm -Force
                $script:WarmSha = (Get-FileHash -LiteralPath $warm -Algorithm SHA256).Hash.ToLowerInvariant()
            }
            Copy-Item -LiteralPath $warm -Destination $uf -Force
        }
        default { if ($UsageStart) { Copy-Item -LiteralPath $UsageStart -Destination $uf -Force } elseif (Test-Path -LiteralPath $uf) { Remove-Item -LiteralPath $uf -Force } }
    }
    if (Test-Path -LiteralPath $uf) { $meta.usage.file_sha256 = (Get-FileHash -LiteralPath $uf -Algorithm SHA256).Hash.ToLowerInvariant() }
    $json = Join-Path $RawDir ($x.id + '.json')
    $out = Join-Path $RawDir ($x.id + '.out')
    $err = Join-Path $RawDir ($x.id + '.err')
    if ($x.command -eq 'bench') {
        # fixed request shape: `nc bench` with the prompt as token ids has no end-of-answer stop, so the requested number
        # of tokens is always generated (greedy sampling); one pass
        $argv = @('bench', '--ckpt', $Checkpoint, '--usage', $uf, '--json', $json, '--tokens', [string]$x.tokens, '--ids-file', $pf)
    } else {
        $argv = @('run', '--ckpt', $Checkpoint, '--usage', $uf, '--json', $json, '--max-tokens', [string]$x.tokens)
    }
    if ($x.ram -ne 'default') { $argv += @('--ram-gb', $x.ram) }
    $argv += $ExpArgs
    $argv += $Exp2Args
    $argv += $EngineArgList
    $argv += Get-IngestArgs $x.ingest
    $ses = Join-Path $Work ($x.session_pair + '.ses')
    if ($x.command -eq 'bench') { }
    elseif ($x.session_role -eq 'load') { $argv += @('--load-session', $ses, '--continue') }
    else {
        if ($x.ptype -eq 'conversation') { $argv += @('--ids-file', $pf, '--seed', [string]$x.seed, '--effort', $x.effort) }
        else { $argv += @('--prompt-file', $pf, '--seed', [string]$x.seed, '--effort', $x.effort) }
        if ($x.session_role -eq 'save') { $argv += @('--save-session', $ses, '--save-at', [string]$x.save_at) }
    }
    $est = Get-EstimateSec $x
    $timeout = [int][math]::Max(300, 4 * $est)
    $t0 = Get-Date
    $proc = Start-Process -FilePath $Engine -ArgumentList (ConvertTo-ArgString $argv) -WorkingDirectory $Work -NoNewWindow -PassThru `
                          -RedirectStandardOutput $out -RedirectStandardError $err
    $h = $proc.Handle
    if ($Priority) { try { $proc.PriorityClass = $Priority } catch {} }
    # resources: the process' own counters (peak working set, peak commit, bytes read) through its handle, and the GPU's
    # memory sampled every -SampleSec seconds (the run report has the engine's VRAM at the end and, for a long prompt, the
    # smallest free VRAM during the pass, but no peak over the whole run)
    $res = [ordered]@{ peak_working_set_gb = $null; peak_commit_gb = $null; process_read_gb = $null; process_read_ops = $null; process_write_gb = $null
                       vram_used_before_gb = $(if ($g) { $g.vram_used_gb } else { $null }); vram_used_max_gb = $null; vram_free_min_gb = $null; vram_samples = 0
                       sample_s = $SampleSec; counters_after_exit = $false }
    $lastMem = $null; $lastIo = $null
    $deadline = $t0.AddSeconds($timeout)
    $waitMs = $(if ($SampleSec -gt 0) { [int]($SampleSec * 1000) } else { 5000 })
    while (-not $proc.WaitForExit($waitMs)) {
        try { $mm = [NcBenchProc]::Mem($h); if ($mm) { $lastMem = $mm }; $ii = [NcBenchProc]::Io($h); if ($ii) { $lastIo = $ii } } catch {}
        if ($SampleSec -gt 0) {
            $gs = Get-GpuNow
            if ($gs) {
                $res.vram_samples++
                if ($null -eq $res.vram_used_max_gb -or $gs.vram_used_gb -gt $res.vram_used_max_gb) { $res.vram_used_max_gb = $gs.vram_used_gb }
                if ($null -eq $res.vram_free_min_gb -or $gs.vram_free_gb -lt $res.vram_free_min_gb) { $res.vram_free_min_gb = $gs.vram_free_gb }
            }
        }
        if (-not $meta.timed_out -and (Get-Date) -gt $deadline) {
            # never ended by force: a program that is killed in the middle of work on the card can take the display driver with it
            $meta.timed_out = $true
            $meta.flags += ('took longer than {0} s' -f $timeout)
            Write-Host ("$head has taken more than {0} s; waiting for it to end (Ctrl+C stops the suite)" -f $timeout)
        }
    }
    $meta.wall_s = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2)
    try {
        $mm = [NcBenchProc]::Mem($h); $ii = [NcBenchProc]::Io($h)
        if ($mm) { $lastMem = $mm; $res.counters_after_exit = $true }
        if ($ii) { $lastIo = $ii }
    } catch {}
    if ($lastMem) { $res.peak_working_set_gb = [math]::Round($lastMem[0] / 1e9, 3); $res.peak_commit_gb = [math]::Round($lastMem[2] / 1e9, 3) }
    if ($lastIo) { $res.process_read_gb = [math]::Round($lastIo[0] / 1e9, 3); $res.process_read_ops = [int64]$lastIo[1]; $res.process_write_gb = [math]::Round($lastIo[2] / 1e9, 3) }
    $meta.resources = $res
    $meta.exit_code = $proc.ExitCode
    if ($proc.ExitCode -ne 0 -and -not $meta.timed_out) { $meta.flags += ('engine exit code {0}' -f $proc.ExitCode) }
    # keep sanitised copies only
    $so = ''; $se = ''
    if (Test-Path -LiteralPath $out) { $so = [IO.File]::ReadAllText($out, $Utf8); Remove-Item -LiteralPath $out -Force }
    if (Test-Path -LiteralPath $err) { $se = [IO.File]::ReadAllText($err, $Utf8); Remove-Item -LiteralPath $err -Force }
    Write-Utf8 (Join-Path $LogsDir ($x.id + '.stdout.txt')) (Protect-Text $so)
    Write-Utf8 (Join-Path $LogsDir ($x.id + '.stderr.txt')) (Protect-Text $se)
    $m = [regex]::Match($so, $LatRx)
    if ($m.Success) { $meta.latency_ms = [ordered]@{ mean = [double]$m.Groups[1].Value; p50 = [double]$m.Groups[2].Value; p90 = [double]$m.Groups[3].Value; p99 = [double]$m.Groups[4].Value; max = [double]$m.Groups[5].Value } }
    $m = [regex]::Match($so, $MissRx)
    if ($m.Success) { $meta.misses_dist = [ordered]@{ mean = [double]$m.Groups[1].Value; p50 = [double]$m.Groups[2].Value; p90 = [double]$m.Groups[3].Value; p99 = [double]$m.Groups[4].Value; max = [double]$m.Groups[5].Value } }
    $line = $head
    if (Test-Path -LiteralPath $json) {
        $jt = [IO.File]::ReadAllText($json, $Utf8)
        Remove-Item -LiteralPath $json -Force
        Write-Utf8 (Join-Path $RunsDir ($x.id + '.run.json')) (Protect-Text $jt)
        $meta.report = $true
        try {
            $rj = $jt | ConvertFrom-Json
            $line += (' gen {0:n2} tok/s ({5}/{6} tokens, {7}), prefill {1:n1} tok/s ({2} prompt tokens), ttft {3:n2} s, load {4:n1} s' -f $rj.gen_tps, $rj.prefill_tps, $rj.prompt_tokens, $rj.ttft_s, $rj.load_s, $rj.generated_tokens, $x.tokens, $rj.stop_reason)
            if ($res.peak_working_set_gb) { $line += (', peak RAM {0:n1} GB, read {1:n1} GB' -f $res.peak_working_set_gb, $res.process_read_gb) }
            if ($rj.status -ne 'ok') { $line += ' [' + $rj.status + ']' }
        } catch { $meta.flags += 'run report unreadable' }
    } else {
        $meta.flags += 'no run report'
        $tail = @($se -split "`n" | Where-Object { $_.Trim() }) | Select-Object -Last 1
        $script:LastError = (Protect-Text ([string]$tail)).Trim()
        $line += ' FAILED: ' + $script:LastError
    }
    if ($meta.report -and $proc.ExitCode -eq 0) { $script:Succeeded++ } else { $script:Failed++ }
    if ($x.session_role -eq 'save' -and (Test-Path -LiteralPath $ses)) { $script:SessionFiles[$x.session_pair] = $ses; $meta.session_file_mb = [math]::Round((Get-Item -LiteralPath $ses).Length / 1MB, 1) }
    if ($x.session_role -eq 'load' -and (Test-Path -LiteralPath $ses)) { Remove-Item -LiteralPath $ses -Force }     # our own scratch file
    Write-Meta $x $meta
    if ($meta.flags.Count) { $line += ' | flags: ' + ($meta.flags -join '; ') }
    Write-Host $line
}

# ------------------------------------------------------------------ run everything, one job per lock acquisition
$t00 = Get-Date
$script:Succeeded = 0; $script:Failed = 0; $script:LastError = ''; $script:WarmSha = $null
for ($ji = 1; $ji -le $Jobs.Count; $ji++) {
    $runs = @($Plan | Where-Object { $_.job -eq $ji })
    if ($runs.Count -eq 0) { continue }
    if ($script:Succeeded -eq 0 -and $script:Failed -ge 2) {
        # a setup problem (missing DLL, wrong model folder, ...) fails every run the same way: stop instead of repeating it
        Stop-Bench ("the first {0} runs failed, the remaining ones are not started. Last error: {1}" -f $script:Failed, $script:LastError)
    }
    Invoke-Guarded ('nc bench ' + $runs[0].id) { foreach ($x in $runs) { Invoke-Run $x } }
}
# coldwarm: what the warm statistics were learnt from, and the check that the measured prompt was never part of it
if ($Scenarios -contains 'coldwarm') {
    $teachList = @($Plan | Where-Object { $_.kind -eq 'teach' })
    $learn = Join-Path $Work 'usage_learn.bin'
    $cwRec = [ordered]@{
        schema = 'nc-bench-coldwarm/1'
        measured_prompt = $ColdWarmPrompt
        measured_prompt_sha256 = (Get-FileHash -LiteralPath (Join-Path $BenchDir ('prompts\' + $PromptById[$ColdWarmPrompt].file)) -Algorithm SHA256).Hash.ToLowerInvariant()
        teach = @($teachList | ForEach-Object { [ordered]@{ id = $_.id; prompt = $_.prompt; seed = $_.seed; tokens = $_.tokens
                                                            prompt_sha256 = (Get-FileHash -LiteralPath (Join-Path $BenchDir ('prompts\' + $PromptById[$_.prompt].file)) -Algorithm SHA256).Hash.ToLowerInvariant() } })
        warm_file_sha256 = $script:WarmSha
        learn_file_sha256_end = $(if (Test-Path -LiteralPath $learn) { (Get-FileHash -LiteralPath $learn -Algorithm SHA256).Hash.ToLowerInvariant() } else { $null })
        guarantee = 'the warm statistics are learnt only by the teaching runs (standard prompts, none of them the measured prompt: checked by id, set and SHA-256 before the plan); every teaching run comes before the first warm run; every measured run starts from its own copy of the frozen file, so what it learns is thrown away'
    }
    $cwRec.measured_prompt_in_teaching = [bool](@($cwRec.teach | Where-Object { $_.prompt -eq $ColdWarmPrompt -or $_.prompt_sha256 -eq $cwRec.measured_prompt_sha256 }).Count)
    $cwRec.learn_file_unchanged_after_freeze = $(if ($script:WarmSha -and $cwRec.learn_file_sha256_end) { $script:WarmSha -eq $cwRec.learn_file_sha256_end } else { $null })
    Write-Utf8 (Join-Path $OutDir 'coldwarm.json') (Protect-Text (ConvertTo-JsonText $cwRec))
}
$shown = $OutDir
if ($OutDir.StartsWith($BenchDir, [StringComparison]::OrdinalIgnoreCase)) { $shown = 'bench' + $OutDir.Substring($BenchDir.Length) }
Write-Host ("all runs done in {0:n1} min; results in {1}" -f ((Get-Date) - $t00).TotalMinutes, $shown)

# ------------------------------------------------------------------ summary
if ($PyExe) {
    $r = Invoke-Capture $PyExe ($PyPre + @('-I', (Join-Path $BenchDir 'summarize.py'), $OutDir, '--busy-cores', [string]$BusyCores))
    Write-Host $r.Out.TrimEnd()
    if ($r.Code -ne 0) { Write-Host ('summarize.py failed: ' + $r.Err.Trim()) -ForegroundColor Red; exit 1 }
} else {
    Write-Host 'Python not found: run   python -I bench\summarize.py <output folder>   to make the tables.'
}
exit 0
