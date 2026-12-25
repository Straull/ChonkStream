# storage.ps1 - ChonkStream: what it keeps on disk, what can be regenerated, integrity checks, reclaiming space and
# moving the large data files to another drive. Nothing is downloaded and nothing is sent anywhere.
#
#   powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1                       report (changes nothing)
#   powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -Verify               check the model and expert files
#   powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -Reclaim Safe -WhatIf show what would be deleted
#   powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -Reclaim KernelCache,Logs
#   powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1 -MoveData -Destination D:\nc-data [-IncludeModel]
#
# -Verify       SHA-256 of the model shards and of the two expert files, at low CPU and disk priority. Resumable: stop
#               it at any time (Ctrl+C) and run it again, it goes on where it stopped (per shard for the model, per
#               1 GiB block for the expert files). Model shards of the released size are compared with the digests
#               pinned in install.ps1; the expert files are built on this PC, so their first complete check records a
#               baseline and every later check compares with it (a rebuilt file starts a new baseline).
#               Hash lists: data\model.sha256.json for the model (nothing is written into the model folder) and
#               <expert file>.sha256.json beside each expert file. -Only Model|Experts limits the check; -Restart
#               starts a new pass; -Rebaseline forgets the expert-file baselines.
# -Reclaim      deletes regenerable parts: KernelCache, Logs, BenchResults (these three = Safe), SmallPython, Build, ExpertFile2,
#               ExpertFile, Toolchain. Never the model, usage.bin, session files or the remembered settings.
# -MoveData     moves the expert files (and their hash lists) to -Destination, and with -IncludeModel the model files to
#               <Destination>\model (only the model: other files of that folder stay and are named); then updates start.settings.json. Another drive: copied, checked, then the
#               original is deleted. -Copy does the same on one drive (keeps the original until the copy is checked).
# Every deletion and move asks first (answer Y / A / N); -WhatIf shows what would happen and does nothing;
# -Yes skips the questions (scripts). The engine must not be running for -Reclaim and -MoveData.
# Other options: -ModelDir, -ExpertFile, -ExpertFile2, -ToolchainDir (as for doctor.ps1), -Root DIR (advanced).
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High', DefaultParameterSetName = 'Report')]
param(
    [Parameter(ParameterSetName = 'Verify', Mandatory = $true)][switch]$Verify,
    [Parameter(ParameterSetName = 'Verify')][ValidateSet('All', 'Model', 'Experts')][string]$Only = 'All',
    [Parameter(ParameterSetName = 'Verify')][switch]$Restart,
    [Parameter(ParameterSetName = 'Verify')][switch]$Rebaseline,
    [Parameter(ParameterSetName = 'Reclaim', Mandatory = $true)]
    [string[]]$Reclaim,
    [Parameter(ParameterSetName = 'Move', Mandatory = $true)][switch]$MoveData,
    [Parameter(ParameterSetName = 'Move', Mandatory = $true)][string]$Destination,
    [Parameter(ParameterSetName = 'Move')][switch]$IncludeModel,
    [Parameter(ParameterSetName = 'Move')][switch]$Copy,
    [string]$ModelDir = '',
    [string]$ExpertFile = '',
    [string]$ExpertFile2 = '',
    [string]$ToolchainDir = '',
    [switch]$Yes,
    [string]$Root = ''
)
if ($Yes) { $ConfirmPreference = 'None' }      # -Yes: no questions (scripts; -Confirm:`$false cannot pass through powershell -File)

$ErrorActionPreference = 'Continue'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
if (-not $Root) { $Root = Split-Path $PSScriptRoot }      # the repository root (this script lives in tools\)
# a relative path is meant from the current folder of PowerShell, which .NET does not know
function Get-FullPath([string]$p) { if (-not $p) { return $p }; try { $p = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) } catch { }; try { return [IO.Path]::GetFullPath($p) } catch { return $p } }
$Root = Get-FullPath $Root
$SettingsFile = Join-Path $Root 'start.settings.json'
$ChunkBytes = [long]1GB

# ---------------------------------------------------------------------------------------------- settings (read only here)
$saved = $null
if (Test-Path -LiteralPath $SettingsFile) { try { $saved = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $saved = $null } }
function Select-First([string[]]$Values) { foreach ($v in $Values) { if ($v) { return $v } }; return '' }
$ModelDir = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT)
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$e1 = if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $env:NC_EXPFILE } else { '' }
$e2 = if ($env:NC_EXPFILE2 -and $env:NC_EXPFILE2 -ne 'off') { $env:NC_EXPFILE2 } else { '' }
$ExpertFile = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $e1, (Join-Path $Root 'data\experts.ncx'))
$ExpertFile2 = Select-First @($ExpertFile2, $(if ($saved) { $saved.ExpertFile2 }), $e2, (Join-Path $Root 'data\experts2.ncx'))
$ModelDir = Get-FullPath $ModelDir; $ToolchainDir = Get-FullPath $ToolchainDir; $ExpertFile = Get-FullPath $ExpertFile; $ExpertFile2 = Get-FullPath $ExpertFile2
$ModelHashList = Join-Path $Root 'data\model.sha256.json'

# the model files as released, with their pinned SHA-256 (read from install.ps1, so that both stay in step)
$Pinned = [ordered]@{}
$inst = Join-Path $Root 'install.ps1'
if (Test-Path -LiteralPath $inst) {
    foreach ($m in [regex]::Matches((Get-Content -LiteralPath $inst -Raw), "Name = '([^']+)';\s*Size = \[long\](\d+);\s*Sha256 = '([0-9a-f]{64})'")) {
        $Pinned[$m.Groups[1].Value] = @{ Size = [long]$m.Groups[2].Value; Sha256 = $m.Groups[3].Value }
    }
}

function Format-Size([double]$b) {
    if ($b -ge 1e9) { return ('{0:N1} GB' -f ($b / 1e9)) }
    if ($b -ge 1e6) { return ('{0:N1} MB' -f ($b / 1e6)) }
    if ($b -ge 1e3) { return ('{0:N0} KB' -f ($b / 1e3)) }
    return ('{0:N0} B' -f $b)
}
function Get-Bytes([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return [double]-1 }
    $it = Get-Item -LiteralPath $Path -Force
    if (-not $it.PSIsContainer) { return [double]$it.Length }
    $s = [double]0
    try { foreach ($f in [IO.Directory]::EnumerateFiles($it.FullName, '*', [IO.SearchOption]::AllDirectories)) { try { $s += (New-Object IO.FileInfo $f).Length } catch {} } } catch {}
    return $s
}
function Get-ModelFiles {
    if (-not $ModelDir -or -not (Test-Path -LiteralPath $ModelDir -PathType Container)) { return @() }
    $names = @($Pinned.Keys) + @(Get-ChildItem -LiteralPath $ModelDir -File -Filter 'consolidated-*.safetensors' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    return @($names | Sort-Object -Unique | ForEach-Object { Join-Path $ModelDir $_ } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
}
function Test-EngineRunning {
    $r = @(Get-Process -Name nc -ErrorAction SilentlyContinue)
    if ($r.Count) {
        Write-Host ("The engine is running (nc.exe, process {0}). Stop it first (Ctrl+C in its window), then run this again." -f (($r | ForEach-Object { $_.Id }) -join ', ')) -ForegroundColor Red
        return $true
    }
    return $false
}

# What of a folder is ChonkStream's (the same rules as in uninstall.ps1; tests\test_scripts.py compares the functions).
# The project folder and the toolchain folder may hold other things: those are never deleted, links are not followed.
$CacheFile = '(index|\.[a-z]+|([0-9a-f]{1,2}\\)+[0-9a-f]{8,}(\.\w+)*)'                                     # files of the NVIDIA driver
function Test-Link([string]$Path) { try { return [bool]([IO.File]::GetAttributes($Path) -band [IO.FileAttributes]::ReparsePoint) } catch { return $true } }
function Get-TreeFiles([string]$Dir, $Dirs) {
    if ((Test-Link $Dir) -or -not [IO.Directory]::Exists($Dir)) { return }
    $Dirs.Add($Dir)
    try { $sub = [IO.Directory]::GetDirectories($Dir); $here = [IO.Directory]::GetFiles($Dir) } catch { return }
    foreach ($f in $here) { if (-not (Test-Link $f)) { $f } }
    foreach ($d in $sub) { Get-TreeFiles $d $Dirs }
}
function Get-ToolchainParts([string]$Dir) {
    $files = New-Object System.Collections.Generic.List[string]; $dirs = New-Object System.Collections.Generic.List[string]; $left = New-Object System.Collections.Generic.List[string]
    foreach ($e in @([IO.Directory]::GetFileSystemEntries("$Dir\"))) {
        $n = Split-Path $e -Leaf
        if (Test-Link $e) { $left.Add($e); continue }
        if ([IO.File]::Exists($e)) { if ($n -match '^llvm-mingw-\d{8}-ucrt-x86_64\.zip(\.part)?$') { $files.Add($e) } else { $left.Add($e) }; continue }
        if ($n -match '^llvm-mingw(-\d{8}-ucrt-x86_64(\.part)?)?$') {
            $dirs.Add($e)
            foreach ($x in @([IO.Directory]::GetFileSystemEntries($e))) {
                if ((Split-Path $x -Leaf) -notmatch '^(LICENSE\.TXT|bin|include|lib|share|python|busybox|[a-z0-9_]+-w64-mingw32(uwp)?)$' -or (Test-Link $x)) { $left.Add($x) }
                elseif ([IO.File]::Exists($x)) { $files.Add($x) } else { foreach ($f in @(Get-TreeFiles $x $dirs)) { $files.Add($f) } }
            }
        } elseif ($n -ieq 'nvrtc') {
            $dirs.Add($e)
            foreach ($x in @([IO.Directory]::GetFileSystemEntries($e))) {
                if ((Split-Path $x -Leaf) -match '^((nvrtc64_|nvrtc-builtins).*\.dll|NVIDIA-NVRTC-License\.txt|nvidia_cuda_nvrtc_.+\.whl\.part)$' -and [IO.File]::Exists($x) -and -not (Test-Link $x)) { $files.Add($x) } else { $left.Add($x) }
            }
        } elseif ($n -ieq 'venv' -and [IO.File]::Exists((Join-Path $e 'pyvenv.cfg'))) {
            # ours holds NVRTC and numpy; a package more, and somebody works with it
            $pk = @(Get-ChildItem -LiteralPath (Join-Path $e 'Lib\site-packages') -Directory -Filter '*.dist-info' -ErrorAction SilentlyContinue | ForEach-Object { ($_.Name -split '-')[0] })
            if ($pk -contains 'nvidia_cuda_nvrtc_cu12' -and -not @($pk | Where-Object { $_ -notin 'nvidia_cuda_nvrtc_cu12', 'numpy', 'pip', 'setuptools', 'wheel' }).Count) { foreach ($f in @(Get-TreeFiles $e $dirs)) { $files.Add($f) } } else { $left.Add($e) }
        } else { $left.Add($e) }
    }
    return [pscustomobject]@{ Files = $files; Dirs = $dirs; Left = $left }
}
function Get-OwnFiles([string]$Key, [string]$Path, $Dirs) {
    if ([IO.File]::Exists($Path)) { if (-not (Test-Link $Path)) { $Path }; return }
    $rx = switch ($Key) {
        'KernelCache' { "^$CacheFile$" }
        'SmallPython' { '^[0-9a-f]{16}(\.part-[0-9a-f]{8}(-old)?)?\\(python\.exe|[^\\]+\.(dll|pyd)|python3\d+\.(zip|_pth))$' }
        'Logs' { '^(engine|relay|install)(\.prev)?\.log$' }
        'BenchResults' { '^(\d{8}-\d{6}|\d{4}-\d{2}-\d{2}-\w+)\\.' }
        'Build' { '^((src|tests|tools|probe)_[^\\]+\.o(\.d|\.log)?|flags\.txt|buildid\.txt)$' }
        'Toolchain' { '^' }                                       # Get-ToolchainParts has chosen the files
        default { return }
    }
    foreach ($f in @(Get-TreeFiles $Path $Dirs)) { if ($f.Substring($Path.Length + 1) -match $rx) { $f } }
}

# ---------------------------------------------------------------------------------------------- what is where
function Get-Inventory {
    $kc = @((Join-Path $Root 'dist\kernel-cache'), (Join-Path $Root 'build\kernel-cache'))
    if ($env:LOCALAPPDATA) { $kc += (Join-Path $env:LOCALAPPDATA 'ChonkStream\kernel-cache') }
    $items = New-Object System.Collections.Generic.List[object]
    function Add-Inv($Name, $Paths, $Regen, $How, $Key = '') { $items.Add([pscustomobject]@{ Name = $Name; Paths = @($Paths | Where-Object { $_ }); Regen = $Regen; How = $How; Key = $Key }) }
    Add-Inv 'Model files' (Get-ModelFiles) 'no' 'download again with install.ps1 (63.3 GB, hours on a slow connection); never deleted here'
    Add-Inv 'Expert file' @($ExpertFile, "$ExpertFile.sha256.json") 'yes' 'install.ps1 -FastFiles builds it again from the model (49.6 GB; about 8.5 min on the development NVMe, write-bound); the engine runs without it, slower' 'ExpertFile'
    Add-Inv 'Second expert file' @($ExpertFile2, "$ExpertFile2.sha256.json") 'yes' 'install.ps1 -FastFiles builds it again from the first expert file (46.5 GB, several minutes, write-bound); the engine runs without it, slower' 'ExpertFile2'
    Add-Inv 'Kernel cache' $kc 'yes' 'compiled again by the next start (a few seconds once; the first long prompt after it is slower)' 'KernelCache'
    if ($env:LOCALAPPDATA) { Add-Inv 'Small Python' @((Join-Path $env:LOCALAPPDATA 'Programs\ChonkStream Python')) 'yes' 'copied again from the installed Python by the next program of "Calculate with Python" (a second)' 'SmallPython' }
    Add-Inv 'Logs' @((Join-Path $Root 'logs')) 'yes' 'written again by the next start (only needed for a bug report)' 'Logs'
    Add-Inv 'Benchmark results' @((Join-Path $Root 'bench\results'), (Join-Path $Root 'bench\fidelity\results')) 'yes' 'written again by the next benchmark' 'BenchResults'
    # only programs that build.ps1 knows, and only in a folder with the sources: a build\ folder may be somebody else's
    $build = @(); $bs = Join-Path $Root 'build.ps1'
    if ((Test-Path -LiteralPath $bs) -and (Test-Path -LiteralPath (Join-Path $Root 'src\common\version.h'))) {
        $progs = @([regex]::Matches([string](Get-Content -LiteralPath $bs -Raw), "(?m)^\s*'([\w-]+)'\s*=\s*'(src|tools|probe)\\") | ForEach-Object { $_.Groups[1].Value })
        $build = @((Join-Path $Root 'build\obj')) + @(Get-ChildItem -LiteralPath (Join-Path $Root 'build') -Filter '*.exe' -File -ErrorAction SilentlyContinue | Where-Object { $_.BaseName -in $progs -or $_.BaseName -like 't_*' } | ForEach-Object { $_.FullName })
    }
    $script:TcParts = $null; $tc = @()
    if ($ToolchainDir -and (Test-Path -LiteralPath $ToolchainDir -PathType Container)) {
        $script:TcParts = Get-ToolchainParts $ToolchainDir
        $n = $ToolchainDir.TrimEnd('\').Length + 1
        $tc = @($TcParts.Files | ForEach-Object { ($_.Substring($n) -split '\\')[0] } | Select-Object -Unique | ForEach-Object { Join-Path $ToolchainDir $_ })
    }
    Add-Inv 'Engine build' $build 'yes' 'start.ps1 -Rebuild (about 30 s with the toolchain)' 'Build'
    Add-Inv 'Engine (dist)' @((Join-Path $Root 'dist')) 'partly' 'part of the release zip, or tools\make_dist.ps1 after a build; not deleted here'
    Add-Inv 'Toolchain' $tc 'yes' 'tools\setup_toolchain.ps1 -NoPython downloads it again (about 1 GB); only needed to build the engine' 'Toolchain'
    $us = @((Join-Path $Root 'dist\usage.bin'), (Join-Path $Root 'build\usage.bin'))
    Add-Inv 'Usage statistics' $us 'by use only' 'relearned over many conversations (slower until then); never deleted here'
    $ses = @()
    foreach ($d in @($Root, (Join-Path $Root 'sessions'))) {
        if (Test-Path -LiteralPath $d) { $ses += @(Get-ChildItem -LiteralPath $d -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.ses', '.nses' } | ForEach-Object { $_.FullName }) }
    }
    $own = @()
    foreach ($d in @((Join-Path $Root 'data'), (Join-Path $Root 'dist\data'))) {
        foreach ($n in @('workspace', 'sessions', 'prompt-cache', 'runs', 'agent', 'internals', 'tools', 'retrieval', 'logs', 'run', 'mcp')) { $x = Join-Path $d $n; if (Test-Path -LiteralPath $x) { $own += $x } }
    }
    Add-Inv 'Chats and their data' $own 'no' 'chats, attachments, snapshots, recorded runs, jobs, tasks of the agent with their copies, recordings, indexes, logs; delete them in the chat page (the cross of a chat, retention rules, Runs, Agent); never deleted here'
    Add-Inv 'Session files' $ses 'no' 'your saved conversations (in the project folder; others are where you saved them); never deleted here'
    Add-Inv 'Hash list (model)' @($ModelHashList) 'yes' 'tools\storage.ps1 -Verify'
    return $items
}

function Show-Report {
    $inv = Get-Inventory
    Write-Host ''; Write-Host 'ChonkStream storage' -ForegroundColor Cyan; Write-Host ''
    $total = [double]0; $regen = [double]0
    foreach ($it in $inv) {
        $b = [double]0; $where = @()
        foreach ($p in $it.Paths) { $x = Get-Bytes $p; if ($x -ge 0) { $b += $x; $where += $p } }
        if ($where.Count -eq 0) { continue }
        $total += $b; if ($it.Regen -eq 'yes') { $regen += $b }
        $loc = if ($it.Name -eq 'Model files') { $ModelDir } elseif ($where.Count -gt 3) { "$($where.Count) files" } else { $where -join '; ' }
        Write-Host ('  {0,-20} {1,10}  regenerable: {2}' -f $it.Name, (Format-Size $b), $it.Regen) -ForegroundColor $(if ($it.Regen -eq 'yes') { 'Gray' } else { 'White' })
        Write-Host ('  {0,-20} {1}' -f '', $loc) -ForegroundColor DarkGray
        Write-Host ('  {0,-20} {1}{2}' -f '', $it.How, $(if ($it.Key) { "  [-Reclaim $($it.Key)]" } else { '' })) -ForegroundColor DarkGray
    }
    Write-Host ''
    Write-Host ('  Total {0}, of which {1} can be regenerated.' -f (Format-Size $total), (Format-Size $regen))
    $drives = @{}
    foreach ($p in @($Root, $ModelDir, $ExpertFile, $ExpertFile2, $ToolchainDir)) {
        if (-not $p) { continue }
        try { $r = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($p)); if (-not $drives[$r]) { $drives[$r] = (New-Object IO.DriveInfo $r).AvailableFreeSpace } } catch {}
    }
    foreach ($r in $drives.Keys) { Write-Host ('  Drive {0} {1} free.' -f $r, (Format-Size $drives[$r])) }
    Write-Host ''
    Write-Host '  Check the files:   .\tools\storage.ps1 -Verify          (low priority, resumable)' -ForegroundColor Cyan
    Write-Host '  Free space:        .\tools\storage.ps1 -Reclaim Safe -WhatIf' -ForegroundColor Cyan
    Write-Host '  Another drive:     .\tools\storage.ps1 -MoveData -Destination D:\nc-data -WhatIf' -ForegroundColor Cyan
}

# ---------------------------------------------------------------------------------------------- verification
function Enter-Background {
    # low CPU, disk and memory priority for this process (Windows "background mode"), undone at the end
    try {
        if (-not ('NcStorage.Prio' -as [type])) {
            Add-Type -Namespace NcStorage -Name Prio -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern System.IntPtr GetCurrentProcess();
[DllImport("kernel32.dll")] public static extern bool SetPriorityClass(System.IntPtr h, uint c);
'@ -ErrorAction Stop
        }
        [void][NcStorage.Prio]::SetPriorityClass([NcStorage.Prio]::GetCurrentProcess(), 0x00100000)   # PROCESS_MODE_BACKGROUND_BEGIN
        return $true
    } catch {
        try { (Get-Process -Id $PID).PriorityClass = 'Idle' } catch {}
        return $false
    }
}
function Exit-Background { try { [void][NcStorage.Prio]::SetPriorityClass([NcStorage.Prio]::GetCurrentProcess(), 0x00200000) } catch {} }   # PROCESS_MODE_BACKGROUND_END

function Read-HashList([string]$Path) {
    $o = @{ format = 'chonkstream-hashes 1'; pass = @{ started = ''; complete = $true }; files = @{} }
    if (Test-Path -LiteralPath $Path) {
        try {
            $j = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
            if ($j.pass) { $o.pass = @{ started = [string]$j.pass.started; complete = [bool]$j.pass.complete } }
            foreach ($p in @($j.files.PSObject.Properties)) {
                $v = $p.Value
                $o.files[$p.Name] = @{ size = [long]$v.size; mtime = $(if ($v.mtime -is [datetime]) { $v.mtime.ToUniversalTime().ToString('o') } else { [string]$v.mtime }); mode = [string]$v.mode; sha256 = [string]$v.sha256
                                       baseline = @($v.baseline | Where-Object { $_ }); progress = @($v.progress | Where-Object { $_ })
                                       result = [string]$v.result; checked = [string]$v.checked; bad = @($v.bad | Where-Object { $_ -ne $null }) }
            }
        } catch { Write-Host "warning: $Path is not readable; a new hash list is started." -ForegroundColor Yellow }
    }
    return $o
}
function Save-HashList([string]$Path, $List) {
    $dir = Split-Path $Path
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }
    $tmp = "$Path.tmp"
    [IO.File]::WriteAllText($tmp, ($List | ConvertTo-Json -Depth 6), (New-Object Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}
function Get-Hex([byte[]]$b) { return ([BitConverter]::ToString($b) -replace '-', '').ToLowerInvariant() }

# Hashes one file. Mode 'pinned' = whole-file SHA-256 compared with the release digest (resumes per file); mode
# 'chunks' = SHA-256 of each 1 GiB block, compared with the recorded baseline (resumes per block).
function Test-OneFile([string]$Path, [string]$ListPath, $List, [string]$Key, [string]$PinnedSha) {
    $fi = Get-Item -LiteralPath $Path
    $mtime = $fi.LastWriteTimeUtc.ToString('o')
    $mode = if ($PinnedSha) { 'pinned' } else { 'chunks' }
    $e = $List.files[$Key]
    if ($e -and ($e.size -ne $fi.Length -or $e.mtime -ne $mtime -or $e.mode -ne $mode)) {
        if ($e.mode -eq 'chunks' -and $e.baseline.Count) { Write-Host "  $Key changed since its baseline was recorded (size or date): a new baseline is recorded." -ForegroundColor Yellow }
        $e = $null
    }
    if ($e -and $Rebaseline -and $mode -eq 'chunks') { $e.baseline = @(); $e.progress = @(); $e.bad = @() }
    if ($e -and $Restart) { $e.progress = @(); $e.bad = @() }
    if (-not $e) { $e = @{ size = $fi.Length; mtime = $mtime; mode = $mode; sha256 = ''; baseline = @(); progress = @(); result = ''; checked = ''; bad = @() } }
    $List.files[$Key] = $e
    if ($e.checked -and $List.pass.started -and $e.checked -ge $List.pass.started -and $e.progress.Count -eq 0) {
        Write-Host ("  {0}: already checked in this pass ({1})" -f $Key, $e.result) -ForegroundColor DarkGray
        return $e.result
    }
    $buf = New-Object byte[] (8MB)
    $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 4096, [IO.FileOptions]::SequentialScan)
    try {
        $t0 = Get-Date
        if ($mode -eq 'pinned') {
            $sha = [Security.Cryptography.SHA256]::Create()
            $done = [long]0
            while (($n = $fs.Read($buf, 0, $buf.Length)) -gt 0) {
                [void]$sha.TransformBlock($buf, 0, $n, $null, 0); $done += $n
                Write-Progress -Activity "Checking $Key" -Status ('{0} of {1}' -f (Format-Size $done), (Format-Size $fi.Length)) -PercentComplete ([int](100 * $done / [math]::Max(1, $fi.Length)))
            }
            [void]$sha.TransformFinalBlock($buf, 0, 0)
            $e.sha256 = Get-Hex $sha.Hash
            $e.result = if ($e.sha256 -eq $PinnedSha) { 'ok' } else { 'MISMATCH' }
        } else {
            $nChunks = [long][math]::Ceiling($fi.Length / [double]$ChunkBytes)
            $i = [long]$e.progress.Count
            $prog = New-Object System.Collections.Generic.List[string]; foreach ($x in $e.progress) { $prog.Add($x) }
            $bad = New-Object System.Collections.Generic.List[long]; foreach ($x in $e.bad) { $bad.Add([long]$x) }
            if ($i -gt 0) { Write-Host ("  {0}: resuming at block {1} of {2}" -f $Key, ($i + 1), $nChunks) -ForegroundColor DarkGray }
            while ($i -lt $nChunks) {
                [void]$fs.Seek($i * $ChunkBytes, [IO.SeekOrigin]::Begin)
                $left = [math]::Min($ChunkBytes, $fi.Length - $i * $ChunkBytes)
                $sha = [Security.Cryptography.SHA256]::Create()
                while ($left -gt 0) {
                    $n = $fs.Read($buf, 0, [int][math]::Min($buf.Length, $left))
                    if ($n -le 0) { break }
                    [void]$sha.TransformBlock($buf, 0, $n, $null, 0); $left -= $n
                }
                [void]$sha.TransformFinalBlock($buf, 0, 0)
                $hx = Get-Hex $sha.Hash
                if ($e.baseline.Count -gt $i -and $e.baseline[$i] -ne $hx) {
                    $bad.Add($i)
                    Write-Host ("  {0}: block {1} (bytes {2} to {3}) differs from the baseline" -f $Key, ($i + 1), ($i * $ChunkBytes), ([math]::Min(($i + 1) * $ChunkBytes, $fi.Length) - 1)) -ForegroundColor Red
                }
                $prog.Add($hx); $i++
                $e.progress = $prog.ToArray(); $e.bad = $bad.ToArray()
                Save-HashList $ListPath $List                                   # resumable after every block
                Write-Progress -Activity "Checking $Key" -Status ('block {0} of {1}' -f $i, $nChunks) -PercentComplete ([int](100 * $i / [math]::Max(1, $nChunks)))
            }
            if ($e.baseline.Count -eq 0) { $e.baseline = $prog.ToArray(); $e.result = 'baseline recorded' }
            elseif ($bad.Count -gt 0) { $e.result = "MISMATCH in $($bad.Count) block(s)" }
            else { $e.result = 'ok' }
            $e.progress = @(); $e.bad = @()
        }
        $e.checked = (Get-Date).ToUniversalTime().ToString('o')
        Write-Progress -Activity "Checking $Key" -Completed
        $sec = ((Get-Date) - $t0).TotalSeconds
        Write-Host ('  {0}: {1}  ({2} in {3:N0} s)' -f $Key, $e.result, (Format-Size $fi.Length), $sec) -ForegroundColor $(if ($e.result -match 'MISMATCH') { 'Red' } else { 'Green' })
    } finally { $fs.Dispose() }
    Save-HashList $ListPath $List
    return $e.result
}
function Invoke-VerifyGroup([string]$ListPath, [object[]]$Files) {
    $list = Read-HashList $ListPath
    if ($Restart -or $list.pass.complete -or -not $list.pass.started) { $list.pass = @{ started = (Get-Date).ToUniversalTime().ToString('o'); complete = $false } }
    $results = @()
    foreach ($f in $Files) { $results += (Test-OneFile $f.Path $ListPath $list $f.Key $f.Sha) }
    $list.pass.complete = $true
    Save-HashList $ListPath $list
    return $results
}
function Invoke-Verify {
    $bg = Enter-Background
    Write-Host ''; Write-Host ('Checking the files at low priority{0}. Ctrl+C stops; run the same command again to resume.' -f $(if ($bg) { ' (background mode)' } else { '' })) -ForegroundColor Cyan
    if (@(Get-Process -Name nc -ErrorAction SilentlyContinue).Count) { Write-Host 'Note: the engine is running; the check slows its expert reads a little.' -ForegroundColor Yellow }
    $all = @()
    try {
        if ($Only -ne 'Experts') {
            $mf = @(Get-ModelFiles)
            if ($mf.Count -eq 0) { Write-Host '  no model folder found (give -ModelDir)' -ForegroundColor Yellow }
            else {
                Write-Host "Model files ($ModelDir):"
                $group = @()
                foreach ($p in $mf) {
                    $n = Split-Path $p -Leaf
                    $sha = ''
                    if ($Pinned.Contains($n) -and (Get-Item -LiteralPath $p).Length -eq $Pinned[$n].Size) { $sha = $Pinned[$n].Sha256 }
                    elseif ($Pinned.Contains($n)) { Write-Host "  $n has not the released size: compared with a baseline of this PC instead" -ForegroundColor Yellow }
                    $group += [pscustomobject]@{ Path = $p; Key = $n; Sha = $sha }
                }
                $all += Invoke-VerifyGroup $ModelHashList $group
            }
        }
        if ($Only -ne 'Model') {
            foreach ($x in @($ExpertFile, $ExpertFile2)) {
                if (-not (Test-Path -LiteralPath $x -PathType Leaf)) { continue }
                Write-Host "Expert file ($x):"
                $all += Invoke-VerifyGroup "$x.sha256.json" @([pscustomobject]@{ Path = $x; Key = (Split-Path $x -Leaf); Sha = '' })
            }
        }
    } finally { Exit-Background }
    $badN = @($all | Where-Object { $_ -match 'MISMATCH' }).Count
    Write-Host ''
    if ($badN) {
        Write-Host "$badN file(s) differ. A model shard: download it again with install.ps1 (it re-checks every file). An expert file: delete it and run install.ps1 -FastFiles to build it again." -ForegroundColor Red
        exit 1
    }
    Write-Host 'All checked files are intact (or their baseline was recorded now).' -ForegroundColor Green
    exit 0
}

# ---------------------------------------------------------------------------------------------- reclaim
function Invoke-Reclaim {
    if (Test-EngineRunning) { exit 1 }
    $want = @()
    $known = @('Safe', 'KernelCache', 'Logs', 'BenchResults', 'SmallPython', 'Build', 'ExpertFile2', 'ExpertFile', 'Toolchain')
    foreach ($r in @($Reclaim | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })) {      # "A,B" arrives as one string with -File
        $k = $known | Where-Object { $_ -ieq $r } | Select-Object -First 1
        if (-not $k) { Write-Host "Unknown -Reclaim item '$r'. Known: $($known -join ', ')." -ForegroundColor Red; exit 1 }
        if ($k -eq 'Safe') { $want += @('KernelCache', 'Logs', 'BenchResults') } else { $want += $k }
    }
    $want = @($want | Select-Object -Unique)
    $inv = Get-Inventory
    $distEngine = Test-Path -LiteralPath (Join-Path $Root 'dist\nc.exe')
    $haveClang = Test-Path -LiteralPath (Join-Path $ToolchainDir 'llvm-mingw\bin\clang++.exe')
    $freed = [double]0
    $expert = @('ExpertFile', 'ExpertFile2' | Where-Object { $want -contains $_ } | ForEach-Object { $p = Get-Variable $_ -ValueOnly; [pscustomobject]@{ Key = $_; Path = $p; Was = (Test-Path -LiteralPath $p) } })
    foreach ($k in $want) {
        $it = $inv | Where-Object { $_.Key -eq $k } | Select-Object -First 1
        if (-not $it) { continue }
        if ($k -eq 'Toolchain' -and -not $distEngine) { Write-Host 'Toolchain kept: there is no dist\nc.exe, so the toolchain is what builds and runs the engine.' -ForegroundColor Yellow; continue }
        if ($k -eq 'Build' -and -not $distEngine -and -not $haveClang) { Write-Host 'Engine build kept: there is no dist\nc.exe and no toolchain to build it again.' -ForegroundColor Yellow; continue }
        if ($k -eq 'ExpertFile' -and (Test-Path -LiteralPath $ExpertFile2)) { Write-Host 'Note: the second expert file is built from the first one; rebuilding it later needs the first file again.' -ForegroundColor Yellow }
        foreach ($p in $it.Paths) {
            if (-not (Test-Path -LiteralPath $p)) { continue }
            $dirs = New-Object System.Collections.Generic.List[string]
            $own = if ($k -eq 'Toolchain') { foreach ($d in $TcParts.Dirs) { if ($d -ieq $p -or $d.StartsWith("$p\", [StringComparison]::OrdinalIgnoreCase)) { $dirs.Add($d) } }; @($TcParts.Files | Where-Object { $_ -ieq $p -or $_.StartsWith("$p\", [StringComparison]::OrdinalIgnoreCase) }) }
                   elseif ($k -like 'ExpertFile*') { @($p) } else { @(Get-OwnFiles $k $p $dirs) }
            $own = @($own)
            if (-not $own.Count) { Write-Host "  nothing of ChonkStream's in $p" -ForegroundColor DarkGray; continue }
            $b = [double]0; foreach ($f in $own) { $b += Get-Bytes $f }
            if ($PSCmdlet.ShouldProcess($p, ('Delete {0} ({1}; {2})' -f $it.Name, (Format-Size $b), $it.How))) {
                foreach ($f in $own) { Remove-Item -LiteralPath $f -Force -ErrorAction Continue }
                foreach ($d in @($dirs | Sort-Object Length -Descending)) { try { [IO.Directory]::Delete($d, $false) } catch { } }        # empty ones only
                $still = @($own | Where-Object { Test-Path -LiteralPath $_ })
                foreach ($f in $still) { $b -= Get-Bytes $f }
                $freed += $b
                if ($still.Count) { Write-Host "  could not delete $($still.Count) file(s) of $p (in use?)" -ForegroundColor Red }
                else { Write-Host ('  deleted {0} ({1}){2}' -f $p, (Format-Size $b), $(if (Test-Path -LiteralPath $p) { "; what is not ChonkStream's stays in it" } else { '' })) -ForegroundColor Green }
            }
        }
    }
    # an expert file given up here is not begun again by a later install.ps1 (only -FastFiles asks for it), and start.ps1 does not
    # look for it any more. One that you kept (No to the question) stays asked for and remembered.
    $gone = @($expert | Where-Object { -not (Test-Path -LiteralPath $_.Path) })
    if (-not $WhatIfPreference -and $gone.Count -and (Test-Path -LiteralPath $SettingsFile)) {
        try {
            $now = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json
            if ($now.BuildFastFiles -eq $true) { $now.BuildFastFiles = $false }
            foreach ($x in $gone) { if ($x.Was -and $now.($x.Key) -and (Get-FullPath $now.($x.Key)) -ieq $x.Path) { $now.($x.Key) = '' } }
            ($now | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8 -Confirm:$false
        } catch { }
    }
    Write-Host ('Freed {0}.' -f (Format-Size $freed))
    exit 0
}

# ---------------------------------------------------------------------------------------------- move
function Copy-Checked([string]$Src, [string]$Dst) {
    # copies to Dst.part with progress, checks length, the first 4 KB and 32 sampled 1 MiB blocks, keeps the date,
    # renames to Dst. Returns $true when the copy is identical in those checks.
    $part = "$Dst.part"
    $len = (Get-Item -LiteralPath $Src).Length
    $buf = New-Object byte[] (8MB)
    $in = New-Object IO.FileStream($Src, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 4096, [IO.FileOptions]::SequentialScan)
    $out = New-Object IO.FileStream($part, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $done = [long]0
        while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {
            $out.Write($buf, 0, $n); $done += $n
            Write-Progress -Activity "Copying $(Split-Path $Src -Leaf)" -Status ('{0} of {1}' -f (Format-Size $done), (Format-Size $len)) -PercentComplete ([int](100 * $done / [math]::Max(1, $len)))
        }
        $out.Flush($true)
    } finally { $in.Dispose(); $out.Dispose(); Write-Progress -Activity "Copying $(Split-Path $Src -Leaf)" -Completed }
    $ok = ((Get-Item -LiteralPath $part).Length -eq $len)
    if ($ok) {
        $a = New-Object IO.FileStream($Src, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        $b = New-Object IO.FileStream($part, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        try {
            $blk = [long][math]::Min(1MB, $len)
            $ba = New-Object byte[] $blk; $bb = New-Object byte[] $blk
            $offs = @([long]0) + @(1..32 | ForEach-Object { [long](($len - $blk) * $_ / 32) })
            foreach ($o in $offs) {
                [void]$a.Seek($o, 'Begin'); [void]$b.Seek($o, 'Begin')
                $na = $a.Read($ba, 0, $blk); $nb = $b.Read($bb, 0, $blk)
                if ($na -ne $nb -or [Convert]::ToBase64String($ba, 0, $na) -ne [Convert]::ToBase64String($bb, 0, $nb)) { $ok = $false; break }
            }
        } finally { $a.Dispose(); $b.Dispose() }
    }
    if (-not $ok) { Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue; return $false }
    (Get-Item -LiteralPath $part).LastWriteTimeUtc = (Get-Item -LiteralPath $Src).LastWriteTimeUtc   # keeps the hash lists valid
    Move-Item -LiteralPath $part -Destination $Dst
    return $true
}
function Move-OneFile([string]$Src, [string]$Dst) {
    $sameDrive = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Src)) -ieq [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Dst))
    if ($sameDrive -and -not $Copy) { [IO.File]::Move($Src, $Dst); return $true }
    if (-not (Copy-Checked $Src $Dst)) { Write-Host "  the copy of $Src did not check out; the original is kept." -ForegroundColor Red; return $false }
    Remove-Item -LiteralPath $Src -Force
    return $true
}
# The remembered settings follow each file as soon as it has moved: every other key stays as it is.
function Save-MovedSettings([hashtable]$Moved, [string]$NewModel) {
    if ($WhatIfPreference -or (-not $Moved.Count -and -not $NewModel)) { return }
    $now = $null
    if (Test-Path -LiteralPath $SettingsFile) { try { $now = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $now = $null } }
    $o = [ordered]@{ ModelDir = ''; ExpertFile = ''; ExpertFile2 = ''; ToolchainDir = ''; SkipExpertFile2 = $false }
    if ($now) { foreach ($pp in $now.PSObject.Properties) { $o[$pp.Name] = $pp.Value } }
    foreach ($k in $Moved.Keys) { $o[$k] = $Moved[$k] }
    if ($NewModel) { $o['ModelDir'] = $NewModel }
    ($o | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8 -Confirm:$false
}
function Test-ExpertHeader([string]$Path, [string]$Setting) {
    # a finished expert file: its magic word and the state COMP
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try { $h = New-Object byte[] 28; $n = $fs.Read($h, 0, 28) } finally { $fs.Dispose() }
        $m = if ($Setting -eq 'ExpertFile') { 'NCEXPREC' } else { 'NCEXPRC2' }
        return ($n -eq 28 -and [Text.Encoding]::ASCII.GetString($h, 0, 8) -ceq $m -and [Text.Encoding]::ASCII.GetString($h, 24, 4) -ceq 'COMP')
    } catch { return $false }
}
function Invoke-Move {
    if (Test-EngineRunning) { exit 1 }
    $dest = Get-FullPath $Destination
    $moved = @{}
    $plan = New-Object System.Collections.Generic.List[object]
    foreach ($pair in @(@('ExpertFile', $ExpertFile), @('ExpertFile2', $ExpertFile2))) {
        $src = $pair[1]
        $full = [IO.Path]::GetFullPath($src)
        $to = Join-Path $dest (Split-Path $full -Leaf)
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
            # moved by an earlier run that was stopped before the settings were written
            if (Test-ExpertHeader $to $pair[0]) { Write-Host "  $to is already there (moved earlier)." -ForegroundColor DarkGray; $moved[$pair[0]] = $to
                if ((Test-Path -LiteralPath "$full.sha256.json") -and -not (Test-Path -LiteralPath "$to.sha256.json")) { $plan.Add([pscustomobject]@{ Src = "$full.sha256.json"; Dst = "$to.sha256.json"; Setting = '' }) } }
            continue
        }
        if ($full -ieq $to) { Write-Host "  $full is already there." -ForegroundColor DarkGray; continue }
        $plan.Add([pscustomobject]@{ Src = $full; Dst = $to; Setting = $pair[0] })
        if (Test-Path -LiteralPath "$full.sha256.json") { $plan.Add([pscustomobject]@{ Src = "$full.sha256.json"; Dst = "$to.sha256.json"; Setting = '' }) }
    }
    $newModel = ''
    if ($IncludeModel) {
        if (-not $ModelDir -or -not (Test-Path -LiteralPath $ModelDir -PathType Container)) { Write-Host 'No model folder to move (give -ModelDir).' -ForegroundColor Red; exit 1 }
        $md = [IO.Path]::GetFullPath($ModelDir).TrimEnd('\')
        $newModel = Join-Path $dest 'model'
        if ($md -ieq $newModel) { $newModel = '' }
        else {
            # only the model and its unfinished downloads: the folder may hold models of other programs
            $mine = @(Get-ModelFiles) + @($Pinned.Keys | ForEach-Object { Join-Path $md "$_.part" } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
            foreach ($f in $mine) { $plan.Add([pscustomobject]@{ Src = [IO.Path]::GetFullPath($f); Dst = (Join-Path $newModel (Split-Path $f -Leaf)); Setting = '' }) }
            $names = @($mine | ForEach-Object { Split-Path $_ -Leaf })
            $stay = @(Get-ChildItem -LiteralPath $md -Force -ErrorAction SilentlyContinue | Where-Object { $names -notcontains $_.Name } | ForEach-Object { $_.Name })
            if ($stay.Count) { Write-Host ('  Not part of the model, stays in {0}: {1}{2}' -f $md, (($stay | Select-Object -First 10) -join ', '), $(if ($stay.Count -gt 10) { " and $($stay.Count - 10) more" } else { '' })) -ForegroundColor Cyan }
        }
    }
    if ($plan.Count -eq 0) { Save-MovedSettings $moved ''; if (-not $moved.Count) { Write-Host 'Nothing to move.' }; exit 0 }
    foreach ($p in $plan) { if (Test-Path -LiteralPath $p.Dst) { Write-Host "$($p.Dst) already exists; nothing was moved." -ForegroundColor Red; exit 1 } }
    # free space on the destination for what is copied across drives
    $need = [double]0
    foreach ($p in $plan) {
        $same = [IO.Path]::GetPathRoot($p.Src) -ieq [IO.Path]::GetPathRoot($p.Dst)
        if ($Copy -or -not $same) { $need += (Get-Item -LiteralPath $p.Src).Length }
    }
    $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($dest))).AvailableFreeSpace
    Write-Host ('Moving {0} file(s) to {1}: {2} to copy, {3} free there.' -f $plan.Count, $dest, (Format-Size $need), (Format-Size $free)) -ForegroundColor Cyan
    if ($need + 1e9 -gt $free) { Write-Host 'Not enough free space on the destination (1 GB margin); nothing was moved.' -ForegroundColor Red; exit 1 }
    Save-MovedSettings $moved ''
    $failed = $false
    foreach ($p in $plan) {
        $len = (Get-Item -LiteralPath $p.Src).Length
        if (-not $PSCmdlet.ShouldProcess($p.Src, ('Move to {0} ({1})' -f $p.Dst, (Format-Size $len)))) { continue }
        $dd = Split-Path $p.Dst
        if (-not (Test-Path -LiteralPath $dd)) { New-Item -ItemType Directory -Force $dd | Out-Null }
        if (Move-OneFile $p.Src $p.Dst) { Write-Host "  moved $($p.Src) -> $($p.Dst)" -ForegroundColor Green; if ($p.Setting) { $moved[$p.Setting] = $p.Dst; Save-MovedSettings @{ $p.Setting = $p.Dst } '' } }      # at once: a stop during the next copy must not lose this one
        else { $failed = $true }
    }
    $modelDone = $false
    if ($newModel -and -not $failed) {
        $left = @($plan | Where-Object { $_.Dst -like "$newModel\*" -and (Test-Path -LiteralPath $_.Src) })
        $modelDone = ($left.Count -eq 0 -and (Test-Path -LiteralPath (Join-Path $newModel 'params.json')))
    }
    if ($modelDone) { Save-MovedSettings @{} $newModel }
    if ($moved.Count -or $modelDone) { Write-Host "Updated $SettingsFile (start.ps1 and doctor.ps1 use the new places)." -ForegroundColor Green }
    if ($newModel -and -not $modelDone -and -not $WhatIfPreference) { Write-Host "The model folder was not moved completely; start.settings.json still names $ModelDir." -ForegroundColor Yellow }
    if ($env:NC_EXPFILE -or $env:NC_EXPFILE2 -or $env:NC_CKPT) { Write-Host 'Note: NC_CKPT / NC_EXPFILE / NC_EXPFILE2 are set in this environment; update them too if they name the old places.' -ForegroundColor Yellow }
    exit $(if ($failed) { 1 } else { 0 })
}

switch ($PSCmdlet.ParameterSetName) {
    'Verify' { Invoke-Verify }
    'Reclaim' { Invoke-Reclaim }
    'Move' { Invoke-Move }
    default { Show-Report; exit 0 }
}
