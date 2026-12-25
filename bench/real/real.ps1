#requires -Version 5.1
<#
.SYNOPSIS
  Runs the benchmarks of real use (bench\README.md, "Real use"), step by step. Started by bench\run_bench.ps1 -Profile real.

.DESCRIPTION
  A step is one start of the engine (real.py, make_plan). Finished steps are not repeated: start the same command again after an
  interruption. The engine is never killed; it is asked to stop and waited for.
  Exit code: 0 everything asked for is done, 2 wrong input, 3 -MaxMinutes was used up: start it again, 4 steps were not started
  for lack of RAM or because another program uses the card, 5 a step was given up after three attempts, 6 an engine still runs,
  7 the first start, which is not recorded, failed.
#>
[CmdletBinding()]
param([string]$Engine = '', [string]$Checkpoint = '', [string]$ExpertFile = 'auto', [string]$ExpertFile2 = 'auto', [string]$OutDir = '', [string[]]$Scenarios = @(),
      [string]$UsageFile = '', [string]$Python = '', [double]$BusyCores = 1.0, [string]$GpuLockScript = '', [string]$FreeRamScript = '', [double]$MaxMinutes = 0, [switch]$DryRun, [switch]$NoChecks)
$ErrorActionPreference = 'Stop'
$Inv = [Globalization.CultureInfo]::InvariantCulture
$Real = Join-Path $PSScriptRoot 'real.py'
$Clock = [Diagnostics.Stopwatch]::StartNew()
function Stop-Real([string]$Msg, [int]$Code = 2) { Write-Host "real: $Msg" -ForegroundColor Red; exit $Code }
function Get-Full([string]$Path) { return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path) }

$Py = @()
foreach ($c in $(if ($Python) { $Python } else { 'python', 'py' })) {
    $exe = Get-Command $c -ErrorAction SilentlyContinue
    if (-not $exe) { continue }
    $rest = @(if ($c -eq 'py') { '-3' })
    $v = & $exe.Source @rest -I -c 'import sys; print(sys.version_info >= (3, 8))'
    if ("$v".Trim() -eq 'True') { $Py = @($exe.Source) + $rest; break }
}
if (-not $Py.Count) { Stop-Real 'Python 3.8 or later was not found: give -Python path\to\python.exe' }
$PyRest = @($Py | Select-Object -Skip 1)

if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot '..\results\real' }
$OutDir = [IO.Path]::GetFullPath((Get-Full $OutDir))
$Only = @($Scenarios | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ -and $_ -ne 'all' }) -join ','
$Usage = ''
if ($UsageFile -and @('auto', 'none') -notcontains $UsageFile) {          # never the usage.bin of the user without being told
    if (-not (Test-Path -LiteralPath $UsageFile -PathType Leaf)) { Stop-Real "usage file not found: $UsageFile" }
    $Usage = Get-Full $UsageFile
}
$Common = @('--out', $OutDir); if ($Usage) { $Common += @('--usage', $Usage) }
function Get-Plan {
    $a = @('-I', $Real, 'plan') + $Common; if ($Only) { $a += @('--only', $Only) }
    $l = @(& $Py[0] @PyRest @a)
    if ($LASTEXITCODE) { Stop-Real 'the plan could not be made (see above)' }
    return @($l | ForEach-Object { $_ | ConvertFrom-Json })
}
$Plan = Get-Plan
$todo = @($Plan | Where-Object { $_.state -eq 'to do' })
$sec = 0; foreach ($s in $todo) { $sec += $s.est_s + 12 }
Write-Host ([string]::Format($Inv, 'real use: {0} steps, {1} to do, about {2:0} min on the reference machine', $Plan.Count, $todo.Count, $sec / 60))
if ($DryRun) {
    foreach ($s in $Plan) { Write-Host ([string]::Format($Inv, '  {0,-44} {1,4} s  {2,4:0.0} GiB  {3,-7} {4,-45} {5}', $s.id, $s.est_s, $s.need_gib, $s.start, $(if ($s.ram -ne 'default') { "--ram-gb $($s.ram) $($s.opts)" } else { $s.opts }), $s.state)) }
    Write-Host 'dry run: nothing was run or written'
    exit 0
}

# ------------------------------------------------------------------ the engine and the model
if (-not $Engine) { $Engine = @('..\..\dist\nc.exe', '..\..\build\nc.exe' | ForEach-Object { Join-Path $PSScriptRoot $_ } | Where-Object { Test-Path -LiteralPath $_ }) | Select-Object -First 1 }
if (-not $Engine -or -not (Test-Path -LiteralPath $Engine -PathType Leaf)) { Stop-Real "engine not found: '$Engine' (give -Engine path\to\nc.exe)" }
if (-not $Checkpoint) { $Checkpoint = $env:NC_CKPT }
if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Container)) { Stop-Real "model folder not found: '$Checkpoint' (give -Checkpoint or set NC_CKPT)" }
$Engine = Get-Full $Engine; $Checkpoint = Get-Full $Checkpoint
foreach ($v in 'ExpertFile', 'ExpertFile2') {
    $p = Get-Variable $v -ValueOnly
    if (@('auto', 'off') -contains $p) { continue }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { Stop-Real "expert file not found: $p" }
    Set-Variable $v (Get-Full $p)
}
$Common += @('--engine', $Engine, '--ckpt', $Checkpoint, '--expfile', $ExpertFile, '--expfile2', $ExpertFile2, '--busy-cores', $BusyCores.ToString($Inv)); if ($NoChecks) { $Common += '--no-checks' }
if ($GpuLockScript) { . (Get-Full $GpuLockScript); if (-not (Get-Command Invoke-WithGpuLock -ErrorAction SilentlyContinue)) { Stop-Real 'the lock script does not define Invoke-WithGpuLock' } }
if ($FreeRamScript) { . (Get-Full $FreeRamScript); if (-not (Get-Command Invoke-FreeRam -ErrorAction SilentlyContinue)) { Stop-Real 'the RAM script does not define Invoke-FreeRam' } }
function Invoke-Locked([string]$Name, [scriptblock]$Body) { if ($GpuLockScript) { Invoke-WithGpuLock -Name $Name $Body } else { & $Body } }

# An engine that outlived its real.py (a closed window) ends by itself, because its input is gone. Nothing starts before that.
$PidFile = Join-Path $OutDir 'work\engine.pid'
function Wait-OldEngine {
    if (-not (Test-Path -LiteralPath $PidFile)) { return $true }
    $old = Get-Process -Id ([int](Get-Content -LiteralPath $PidFile)) -ErrorAction SilentlyContinue
    if ($old -and $old.ProcessName -ne [IO.Path]::GetFileNameWithoutExtension($Engine)) { $old = $null }       # the number belongs to another program now
    for ($i = 0; $old -and $i -lt 300 -and -not $old.HasExited; $i++) { Start-Sleep 1 }
    if ($old -and -not $old.HasExited) { Write-Host "real: the engine with process id $($old.Id) still runs"; return $false }
    Remove-Item -LiteralPath $PidFile -Force
    return $true
}
$boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('yyyyMMddHHmmss', $Inv)
$Warm = Join-Path $OutDir ('work\warm-' + $boot)

$script:Code = 0
function Test-Time([double]$Est) { return ($MaxMinutes -le 0 -or $Clock.Elapsed.TotalSeconds + $Est * 1.15 + 20 -le $MaxMinutes * 60) }
function Invoke-Step([string]$Id) {
    $a = @('-I', $Real, 'step', '--id', $Id) + $Common
    & $Py[0] @PyRest @a | Out-Host
    return $LASTEXITCODE
}
$first = $true; $short = @()
foreach ($turn in 1..6) {                                        # phase 1 three times (a run that was left out is made again), then phase 2
    if ($script:Code) { break }
    $phase = [math]::Ceiling($turn / 3)
    $todo = @(Get-Plan | Where-Object { $_.state -eq 'to do' -and $_.phase -eq $phase -and $short -notcontains $_.id })
    foreach ($s in $todo) {
        if (-not $first -and -not (Test-Time $s.est_s)) { $script:Code = 3; break }
        $script:Rc = 0
        Invoke-Locked "nc realbench $($s.id)" {
            if (-not (Wait-OldEngine)) { $script:Rc = 6; return }
            if ((-not $first -or $Clock.Elapsed.TotalSeconds -gt 60) -and -not (Test-Time $s.est_s)) { $script:Rc = 3; return }       # the lock took too long
            if (-not (Test-Path -LiteralPath $Warm)) {
                $script:Rc = Invoke-Step 'warmup'
                if ($script:Rc -eq 5) { $script:Rc = 7 }                                                     # it does not work at all: stop
                if ($script:Rc) { return }
                Set-Content -LiteralPath $Warm -Value 'ok' -Encoding ascii
                if (-not (Test-Time $s.est_s)) { $script:Rc = 3; return }
            }
            # RAM is freed only for a fixed arena. Default settings are measured on the PC as it is.
            if ($s.ram -ne 'default' -and $FreeRamScript -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB -lt $s.need_gib) { Invoke-FreeRam | Out-Host }
            $script:Rc = Invoke-Step $s.id
        }
        $first = $false
        if ($script:Rc -eq 4) { $short += $s.id }
        elseif (@(0, 5) -notcontains $script:Rc) { $script:Code = $script:Rc; break }
    }
}
if (Test-Path -LiteralPath (Join-Path $OutDir 'env.json')) { & $Py[0] @PyRest $Real report --out $OutDir | Out-Host }          # without -I: numpy may be installed for this user only
if ($script:Code -eq 0) {
    $end = @(Get-Plan)
    if ($short.Count) { $script:Code = 4; Write-Host "real: not started (see above): $($short -join ', ')" }
    elseif (@($end | Where-Object { @('given up', 'to do') -contains $_.state }).Count) { $script:Code = 5 }
} elseif ($script:Code -eq 3) { Write-Host 'real: the time of this call is used up; start the same command again to go on' }
exit $script:Code
