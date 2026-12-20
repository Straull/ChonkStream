# Cooperative lock for every HEAVY run on the one GPU / one CPU of this machine (v2.1, after the 18 Dec freeze).
#
# Several agents work at the same time. Two engine processes do not fit in the VRAM together, and when the VRAM is
# oversubscribed Windows pages it, the display driver stops answering and the whole desktop freezes (that happened:
# LiveKernelEvent 141, hard reboot). So EVERY run that is one of these must be wrapped:
#   * the engine on the real model (nc.exe or any copy), any benchmark, any GPU test longer than a few seconds,
#   * anything that allocates more than ~1 GB of VRAM or more than ~4 GB of RAM.
#
#     . "<root>\tools\gpu_lock.ps1"
#     Invoke-WithGpuLock -Name 'mv bench' { & "$env:NC_ROOT\build\my.exe" ... }     # waits, runs, releases
#
# What changed in v2:
#   * The lock is NEVER taken over because it is old. It is taken over only when the PowerShell process that owns it
#     is dead. (v1 stole a lock after 20 minutes while its owner was still running the engine: two VRAM-filling
#     processes at once.)
#   * The holder runs at BelowNormal priority and its children inherit it, so the desktop stays responsive.
#   * Keep one locked section under ~15 minutes when you can (the others wait), but a longer one is no longer unsafe.
# Never start a heavy run detached from the PowerShell that holds the lock (no Start-Process without -Wait, no '&' in
# bash around it): the lock would be released, or look dead, while the run is still going.
$script:NcGpuLock = Join-Path (Split-Path $PSScriptRoot) 'build\gpu.lock'

function Test-GpuLockOwnerAlive {
    $f = Join-Path $script:NcGpuLock 'owner.txt'
    $txt = Get-Content $f -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $txt) {                                        # being created right now, or left by a crash: give it 15 s
        $d = Get-Item $script:NcGpuLock -ErrorAction SilentlyContinue
        return ($d -and ((Get-Date) - $d.CreationTime).TotalSeconds -lt 15)
    }
    if ($txt -notmatch 'pid=(\d+)') { return $false }
    $p = Get-Process -Id ([int]$Matches[1]) -ErrorAction SilentlyContinue
    if (-not $p) { return $false }
    if ($txt -match 'start=(\d+)') { try { return ($p.StartTime.ToFileTimeUtc() -eq [long]$Matches[1]) } catch { return $true } }
    return $true
}

function Enter-GpuLock {
    param([string]$Name = 'run', [int]$TimeoutSec = 7200)
    $t0 = Get-Date
    $me = Get-Process -Id $PID
    while ($true) {
        try {
            New-Item -ItemType Directory -Path $script:NcGpuLock -ErrorAction Stop | Out-Null
            # v2.1: the owner file MUST exist before we return, because a lock directory without it is taken over after
            # 15 s. Set-Content failed here (non-terminating error "stream was not readable") whenever a waiting process
            # read the file at the same instant: the lock was then held without owner and a second GPU program started
            # while the first was still running (seen twice on 18 Dec around 18:10). So: write with retries, read back,
            # give the directory back if the owner cannot be published, and check once more after a short pause that
            # the lock is still ours (two waiters that take over a dead lock at the same moment).
            $f = Join-Path $script:NcGpuLock 'owner.txt'
            $line = "$Name pid=$PID start=$($me.StartTime.ToFileTimeUtc()) $(Get-Date -Format o)"
            $published = $false
            for ($k = 0; $k -lt 60 -and -not $published; $k++) {
                try {
                    [System.IO.File]::WriteAllText($f, $line + "`r`n")
                    if ([System.IO.File]::ReadAllText($f) -match "pid=$PID\b") { $published = $true }
                } catch { Start-Sleep -Milliseconds 50 }
            }
            if (-not $published) {
                Remove-Item -Recurse -Force $script:NcGpuLock -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 300
                continue
            }
            Start-Sleep -Milliseconds 250
            $still = $false
            for ($k = 0; $k -lt 20 -and -not $still; $k++) {
                try { $still = ([System.IO.File]::ReadAllText($f) -match "pid=$PID\b"); break } catch { Start-Sleep -Milliseconds 50 }
            }
            if (-not $still) { Start-Sleep -Milliseconds 300; continue }      # somebody else's lock now: wait for it
            try { $me.PriorityClass = 'BelowNormal' } catch {}
            return
        } catch {
            if (-not (Test-GpuLockOwnerAlive)) {
                Remove-Item -Recurse -Force $script:NcGpuLock -ErrorAction SilentlyContinue      # owner is dead
                continue
            }
            if (((Get-Date) - $t0).TotalSeconds -gt $TimeoutSec) { throw "gpu lock: timeout after $TimeoutSec s (owner: $(Get-Content (Join-Path $script:NcGpuLock 'owner.txt') -ErrorAction SilentlyContinue))" }
            Start-Sleep -Milliseconds 700
        }
    }
}

function Exit-GpuLock {
    $txt = $null
    for ($k = 0; $k -lt 20 -and -not $txt; $k++) {
        $txt = Get-Content (Join-Path $script:NcGpuLock 'owner.txt') -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $txt) { if (-not (Test-Path $script:NcGpuLock)) { break }; Start-Sleep -Milliseconds 50 }
    }
    if ($txt -and $txt -match "pid=$PID\b") {
        # the removal fails while a waiting process has owner.txt open: retry (v2.1)
        for ($k = 0; $k -lt 40 -and (Test-Path $script:NcGpuLock); $k++) {
            Remove-Item -Recurse -Force $script:NcGpuLock -ErrorAction SilentlyContinue
            if (Test-Path $script:NcGpuLock) { Start-Sleep -Milliseconds 50 }
        }
        # fairness (v2.1): waiters poll every 0.7 s; without this pause a process that runs a SERIES of locked sections
        # takes the lock again within milliseconds and the others starve (seen: a 20-minute wait behind one series)
        Start-Sleep -Milliseconds 1100
    }
}

function Invoke-WithGpuLock {
    param([Parameter(Mandatory = $true, Position = 0)][scriptblock]$Body, [string]$Name = 'run')
    Enter-GpuLock -Name $Name
    try { & $Body } finally { Exit-GpuLock }
}
