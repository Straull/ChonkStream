# Responsiveness guard: keeps Windows usable while agents build, test and benchmark on this machine.
# Runs for the whole work session (started once, in the background). It only ever touches processes whose executable
# lives under the project folder or under the project's toolchain folder (compiler, venv python, built test programs).
#
#   1. Priority   every such process is put at BelowNormal, so the desktop always wins the CPU.
#   2. RAM        if available physical memory falls under -MinRamGb, or the commit charge comes within -MinCommitGb of
#                 the limit, the largest such process is stopped.
#   3. VRAM       if free VRAM stays under -MinVramMb for 3 samples in a row, the most recently started built program
#                 is stopped (VRAM oversubscription is what froze the desktop on 18 Dec: LiveKernelEvent 141).
# Every action is appended to build\guard.log. A run that dies for no visible reason: read that log first.
param([double]$MinRamGb = 1.5, [double]$MinCommitGb = 2.0, [int]$MinVramMb = 150, [int]$PeriodMs = 2000)

$root = Split-Path $PSScriptRoot
$tc = $env:NC_TC
if (-not $tc) { throw 'set NC_TC (the toolchain directory, see env.ps1) before starting the guard' }
$log = Join-Path $root 'build\guard.log'
function Write-Guard([string]$m) { Add-Content -Path $log -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m) }

$cAvail = New-Object System.Diagnostics.PerformanceCounter('Memory', 'Available MBytes')
$cCommit = New-Object System.Diagnostics.PerformanceCounter('Memory', 'Committed Bytes')
$cLimit = New-Object System.Diagnostics.PerformanceCounter('Memory', 'Commit Limit')
$lowVram = 0; $tick = 0
Write-Guard "guard started pid=$PID (ram>=$MinRamGb GB, commit margin>=$MinCommitGb GB, vram>=$MinVramMb MB)"

while ($true) {
    $tick++
    $mine = @(Get-Process | Where-Object { $_.Path -and ($_.Path.StartsWith($root, 'OrdinalIgnoreCase') -or $_.Path.StartsWith($tc, 'OrdinalIgnoreCase')) })
    # The venv's python.exe is only a launcher: the interpreter that does the work is the system one, started as its
    # child (or with a project path on its command line). Take those in too.
    $ids = @{}; foreach ($p in $mine) { $ids[[int]$p.Id] = 1 }
    foreach ($c in @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue)) {
        if ($ids.ContainsKey([int]$c.ProcessId)) { continue }
        if ($ids.ContainsKey([int]$c.ParentProcessId) -or ($c.CommandLine -and $c.CommandLine.IndexOf($root, [StringComparison]::OrdinalIgnoreCase) -ge 0)) {
            $q = Get-Process -Id $c.ProcessId -ErrorAction SilentlyContinue
            if ($q) { $mine += $q; $ids[[int]$q.Id] = 1 }
        }
    }
    foreach ($p in $mine) { try { if ($p.PriorityClass -ne 'BelowNormal' -and $p.PriorityClass -ne 'Idle') { $p.PriorityClass = 'BelowNormal' } } catch {} }

    $availGb = $cAvail.NextValue() / 1024.0
    $marginGb = ($cLimit.NextValue() - $cCommit.NextValue()) / 1GB
    if (($availGb -lt $MinRamGb -or $marginGb -lt $MinCommitGb) -and $mine.Count -gt 0) {
        $v = $mine | Sort-Object WorkingSet64 -Descending | Select-Object -First 1
        Write-Guard ("RAM: available {0:N1} GB, commit margin {1:N1} GB -> stopping {2} pid={3} ({4:N1} GB)" -f $availGb, $marginGb, $v.ProcessName, $v.Id, ($v.WorkingSet64 / 1GB))
        try { Stop-Process -Id $v.Id -Force -ErrorAction Stop } catch { Write-Guard "  stop failed: $_" }
        Start-Sleep -Seconds 3
        continue
    }

    $smi = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($smi -match '(\d+)\s*,\s*(\d+)') {
        $free = [int]$Matches[2] - [int]$Matches[1]
        if ($free -lt $MinVramMb) { $lowVram++ } else { $lowVram = 0 }
        if ($lowVram -ge 3) {
            $built = @($mine | Where-Object { $_.Path.StartsWith((Join-Path $root 'build'), 'OrdinalIgnoreCase') } | Sort-Object StartTime -Descending)
            if ($built.Count -gt 0) {
                $v = $built[0]
                Write-Guard ("VRAM: {0} MB free for 3 samples, {1} built programs running -> stopping the newest, {2} pid={3}" -f $free, $built.Count, $v.ProcessName, $v.Id)
                try { Stop-Process -Id $v.Id -Force -ErrorAction Stop } catch { Write-Guard "  stop failed: $_" }
            }
            $lowVram = 0
        }
    }
    if ($tick % 150 -eq 0) { Write-Guard ("alive: {0} project processes, RAM available {1:N1} GB" -f $mine.Count, $availGb) }
    Start-Sleep -Milliseconds $PeriodMs
}
