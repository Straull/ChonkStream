# install.ps1 - ChonkStream single-command installer (Windows PowerShell 5.1, no admin rights, no Python required).
#
# Chains every step from an empty checkout or prebuilt release zip to the open chat page, resumes where it stopped,
# verifies pinned SHA-256 digests for every downloaded file, and never downloads silently.
#
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -FastFiles
#
# The normal run is the small start: the model (63.3 GB), the engine, the first answer. The two expert files, which make
# generation faster and take 96 GB more, are built only when you ask with -FastFiles, at once or on any later day. A run
# without it never begins them; it goes on with a build that you asked for and that was interrupted.
#
# Options:
#   -ModelDir DIR        Where to store the 7 Mistral 5 Nano files (63.3 GB). Defaults to start.settings.json,
#                        $env:NC_CKPT, or .\models\nano.
#   -ToolchainDir DIR    Where to install llvm-mingw if building from source (default C:\nc-tc). Not downloaded
#                        when prebuilt dist\nc.exe is already present.
#   -FastFiles           Also build the two expert files below, one after the other. On one drive about 160 GB must be free
#                        when it starts (after the model); 96 GB stay used. If it is interrupted, the next run goes on.
#   -ExpertFile PATH     Where to build data\experts.ncx (49.6 GB, optional; default .\data\experts.ncx). Naming a place
#                        for a file that is not there asks for it, as -FastFiles does.
#   -SkipExpertFile      Do not build or use the expert files in this run, and give up an unfinished build (its file stays:
#                        delete it, or finish it with -FastFiles). Not needed for the small start.
#   -ExpertFile2 PATH    Where to build data\experts2.ncx (46.5 GB more, optional; default .\data\experts2.ncx): the
#                        same experts as compact records, built from the first file. The engine runs without it, slower.
#                        Compact records need the AVX-512 CPU kernel: on a processor without it the engine never uses
#                        this file, so it is skipped by default there; give -ExpertFile2 PATH to build it anyway.
#   -SkipExpertFile2     With -FastFiles: build only the first expert file. Remembered in start.settings.json;
#                        run again with -FastFiles or -ExpertFile2 PATH to build it later.
#   -NoStart            Finish after installation without launching start.ps1 / the browser.
#   -DryRun              Print the complete plan (URLs, sizes, SHA-256 digests, disk space, actions) without
#                        downloading or modifying anything.
#   -Yes                 Accept the upfront confirmation prompt non-interactively (after reviewing -DryRun).
#   -HfToken TOKEN       Optional Hugging Face access token (fallback: $env:HF_TOKEN). Only sent to huggingface.co
#                        if provided; not required for the public checkpoint.
[CmdletBinding()]
param(
    [string]$ModelDir = '',
    [string]$ToolchainDir = '',
    [switch]$FastFiles,
    [string]$ExpertFile = '',
    [switch]$SkipExpertFile,
    [string]$ExpertFile2 = '',
    [switch]$SkipExpertFile2,
    [switch]$NoStart,
    [switch]$DryRun,
    [switch]$Yes,
    [string]$HfToken = ''
)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Root         = $PSScriptRoot
$SettingsFile = Join-Path $Root 'start.settings.json'
$StateFile    = Join-Path $Root 'install.state.json'
$DistDir      = Join-Path $Root 'dist'
$BuildDir     = Join-Path $Root 'build'

# ---------------------------------------------------------------------------------------------- pinned sources & hashes
# Verified directly against Hugging Face revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07,
# PyPI nvidia-cuda-nvrtc-cu12==12.9.86, and GitHub mstorsjo/llvm-mingw release 20261215.
$HfRepo = 'mistralai/NemoChonk-Nano-95B-A7B-Preview'
$HfRev  = '8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07'
$HfPage = "https://huggingface.co/$HfRepo"
$HfBase = "https://huggingface.co/$HfRepo/resolve/$HfRev"

$ModelFiles = @(
    @{ Name = 'consolidated-00001-of-00004.safetensors'; Size = [long]19998636842; Sha256 = 'f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e' },
    @{ Name = 'consolidated-00002-of-00004.safetensors'; Size = [long]19978548978; Sha256 = '6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e' },
    @{ Name = 'consolidated-00003-of-00004.safetensors'; Size = [long]19998712196; Sha256 = 'c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5' },
    @{ Name = 'consolidated-00004-of-00004.safetensors'; Size = [long]3314684526;  Sha256 = '259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54' },
    @{ Name = 'consolidated.safetensors.index.json';     Size = [long]5169469;     Sha256 = '9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c' },
    @{ Name = 'params.json';                             Size = [long]3908;        Sha256 = '71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297' },
    @{ Name = 'tekken.json';                             Size = [long]33528416;    Sha256 = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c' }
)

$NvrtcVersion = '12.9.86'
$NvrtcUrl     = 'https://files.pythonhosted.org/packages/52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl'
$NvrtcSize    = [long]76408187
$NvrtcSha256  = '72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349'
$NvrtcDlls    = @('nvrtc64_120_0.dll', 'nvrtc-builtins64_129.dll')

$LlvmTag      = '20261215'
$LlvmName     = "llvm-mingw-$LlvmTag-ucrt-x86_64"
$LlvmUrl      = "https://github.com/mstorsjo/llvm-mingw/releases/download/$LlvmTag/$LlvmName.zip"
$LlvmSize     = [long]190743735
$LlvmSha256   = '3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797'

$ExpBytes     = [double]49628053504
$ExpNeedFree  = $ExpBytes + 60e9
# Second expert file (compact records): 46.5 GB when complete. Its builder reserves the largest possible size while it
# works (1 MiB head + 14,848 slots of 3,346,432 bytes = 49.69 GB) and refuses to start with less than that + 60 GB free.
$Exp2Bytes    = [double]46511308800
$Exp2Reserve  = [double]49688870912
$Exp2NeedFree = $Exp2Reserve + 60e9

# ---------------------------------------------------------------------------------------------- helpers
function Format-Size([double]$b) {
    if ($b -ge 1e9) { return ('{0:N2} GB' -f ($b / 1e9)) }
    if ($b -ge 1e6) { return ('{0:N1} MB' -f ($b / 1e6)) }
    if ($b -ge 1e3) { return ('{0:N1} KB' -f ($b / 1e3)) }
    return ('{0:N0} B' -f $b)
}
function Select-First([string[]]$Values) { foreach ($v in $Values) { if ($v) { return $v } }; return '' }

function Read-JsonFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    try { return (Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json) } catch { return $null }
}

function Load-State {
    $map = @{}
    $j = Read-JsonFile $StateFile
    if ($j -and $j.verified) {
        foreach ($p in $j.verified.PSObject.Properties) {
            if ($p.Value.mtime -is [datetime]) { $p.Value.mtime = $p.Value.mtime.ToUniversalTime().ToString('o') }      # PowerShell 7 reads dates as dates
            $map[$p.Name] = $p.Value
        }
    }
    return $map
}
function Save-State([hashtable]$Verified) {
    $obj = [ordered]@{ revision = $HfRev; verified = $Verified; unchecked = @($script:Unchecked) }
    ($obj | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $StateFile -Encoding UTF8
}

# Expert files built here and not verified to the end yet: a run that was stopped in between checks them again.
$script:Unchecked = @()
$stateNow = Read-JsonFile $StateFile
if ($stateNow -and $stateNow.unchecked) { $script:Unchecked = @($stateNow.unchecked | Where-Object { $_ }) }
function Set-Unchecked([string]$Path, [bool]$On) {
    $script:Unchecked = @(@($script:Unchecked | Where-Object { $_ -ine $Path }) + $(if ($On) { $Path }))
    Save-State $verified
}

# First expert file: 'COMPLETE', 'BUILDING' (an unfinished build, resumable, whose space is already reserved), 'NONE' (no
# file) or 'OTHER' (neither, as far as the header shows).
function Get-ExpertFileState([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return 'NONE' }
    try {
        $len = (Get-Item -LiteralPath $Path).Length
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $h = New-Object byte[] 4096
            if ($fs.Read($h, 0, 4096) -lt 4096) { return 'OTHER' }
            if ([Text.Encoding]::ASCII.GetString($h, 0, 8) -ne 'NCEXPREC') { return 'OTHER' }
            if ([BitConverter]::ToUInt32($h, 8) -ne 1) { return 'OTHER' }
            if ([BitConverter]::ToUInt64($h, 128) -ne [uint64]$len) { return 'OTHER' }
            $st = [Text.Encoding]::ASCII.GetString($h, 24, 4)
            if ($st -eq 'COMP') { return 'COMPLETE' }
            if ($st -eq 'BUIL') { return 'BUILDING' }
            return 'OTHER'
        } finally { $fs.Dispose() }
    } catch { return 'OTHER' }
}

# Second expert file (format version 2): 'COMPLETE', 'BUILDING' (an unfinished build the builder resumes), 'NONE' (no
# file) or 'OTHER' (not a complete version-2 file and not resumable as far as the header shows).
function Get-ExpertFile2State([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return 'NONE' }
    try {
        $len = (Get-Item -LiteralPath $Path).Length
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $h = New-Object byte[] 4096
            if ($fs.Read($h, 0, 4096) -lt 4096) { return 'OTHER' }
            if ([Text.Encoding]::ASCII.GetString($h, 0, 8) -ne 'NCEXPRC2') { return 'OTHER' }
            if ([BitConverter]::ToUInt32($h, 8) -ne 2) { return 'OTHER' }
            if ([BitConverter]::ToUInt32($h, 20) -ne 1) { return 'OTHER' }                 # kind FULL
            $st = [Text.Encoding]::ASCII.GetString($h, 24, 4)
            if ($st -eq 'BUIL') { return 'BUILDING' }
            if ($st -ne 'COMP') { return 'OTHER' }
            if ([BitConverter]::ToUInt64($h, 120) -ne [uint64]$len) { return 'OTHER' }      # file_bytes
            return 'COMPLETE'
        } finally { $fs.Dispose() }
    } catch { return 'OTHER' }
}

# Can the engine use the compact records of the second expert file on this processor? They need the AVX-512 CPU
# kernel (AVX-512 F, BW, VL, VBMI and VNNI, with AVX-512 registers saved by the operating system); with the AVX2
# fallback kernel the engine never opens the second file. Returns @{ State = 'yes' | 'no' | 'unknown'; Why = text }.
#  1. Windows' own flag for AVX-512 F, read exactly as doctor.ps1 does: no AVX-512 F means no AVX-512 kernel.
#  2. If an engine binary is present, its own start-up CPU check (NC_CPUCHECK_TEST=report, set for that child process
#     only; `nc help` does nothing else) names the CPU kernel it selects. That covers the other four sets, which
#     Windows does not report.
function Get-CompactKernelSupport([string[]]$Engines) {
    $avx512f = $null
    try {
        if (-not ('NcDoctor.Cpu' -as [type])) {
            Add-Type -Namespace NcDoctor -Name Cpu -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint f);' -ErrorAction Stop
        }
        $avx512f = [NcDoctor.Cpu]::IsProcessorFeaturePresent(41)      # PF_AVX512F_INSTRUCTIONS_AVAILABLE
    } catch { $avx512f = $null }
    if ($avx512f -eq $false) { return @{ State = 'no'; Why = 'this processor has no AVX-512' } }
    foreach ($eng in $Engines) {
        if (-not $eng -or -not (Test-Path -LiteralPath $eng -PathType Leaf)) { continue }
        try {
            $psi = New-Object Diagnostics.ProcessStartInfo
            $psi.FileName = $eng
            $psi.Arguments = 'help'
            $psi.WorkingDirectory = $Root
            $psi.UseShellExecute = $false
            $psi.CreateNoWindow = $true
            $psi.RedirectStandardOutput = $true
            $psi.RedirectStandardError = $true
            $psi.EnvironmentVariables['NC_CPUCHECK_TEST'] = 'report'
            $p = [Diagnostics.Process]::Start($psi)
            $outTask = $p.StandardOutput.ReadToEndAsync()
            $err = $p.StandardError.ReadToEnd()
            if (-not $p.WaitForExit(20000)) { try { $p.Kill() } catch { }; continue }
            [void]$outTask.Wait(2000)
            if ($err -match 'CPU kernel: AVX-512' -or $err -match 'CPU kernel: AVX2 \(forced') {
                return @{ State = 'yes'; Why = 'the engine selects the AVX-512 CPU kernel on this processor' }
            }
            if ($err -match 'CPU kernel: AVX2') {
                return @{ State = 'no'; Why = 'this processor lacks part of the AVX-512 set the CPU kernel needs (F, BW, VL, VBMI, VNNI)' }
            }
        } catch { }
    }
    if ($avx512f -eq $true) { return @{ State = 'unknown'; Why = 'AVX-512 present; the engine checks VBMI and VNNI when it starts' } }
    return @{ State = 'unknown'; Why = 'the processor features could not be read' }
}

function Test-NvrtcIn([string]$Dir) {
    foreach ($d in $NvrtcDlls) { if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($Dir, $d)) -PathType Leaf)) { return $false } }
    return $true
}

# Is the drive of this path there? (a network path counts as there: only trying tells)
function Test-DriveThere([string]$Path) {
    try { $r = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Path)) } catch { return $false }
    return ($r -notmatch '^[A-Za-z]:\\$' -or (Test-Path -LiteralPath $r))
}
# A free name for a file that makes room for another one: x.old, x.old2, ... This script deletes no file it did not write.
function Get-OldName([string]$Path) {
    $n = "$Path.old"
    for ($i = 2; Test-Path -LiteralPath $n; $i++) { $n = "$Path.old$i" }
    return $n
}
function Get-DriveFree([string]$Path) {
    try {
        $full = [IO.Path]::GetFullPath($Path)
        $di = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($full))
        if (-not $di.IsReady) { return -1.0 }
        return [double]$di.AvailableFreeSpace
    } catch { return -1.0 }
}

# The log: logs\install.log. Steps, file names, sizes, attempts and errors; folders, the account and PC names and the
# token are replaced (tools\bugreport.ps1 copies its lines). It never stops the installation.
$InstallLog = Join-Path $Root 'logs\install.log'
function Write-Log([string]$Text) {
    if ($DryRun) { return }
    try {
        if ($HfToken) { $Text = $Text.Replace($HfToken, '<token>') }
        $dirs = @(@($ModelDir, '<model>'), @($ExpertFile, '<expert file>'), @($ExpertFile2, '<expert file 2>'), @($ToolchainDir, '<toolchain>'), @($Root, '<root>'), @($env:USERPROFILE, '<home>'))
        foreach ($d in ($dirs | Where-Object { $_[0] -and $_[0].TrimEnd('\').Length -gt 3 } | Sort-Object { $_[0].Length } -Descending)) {
            $Text = [regex]::Replace($Text, [regex]::Escape($d[0].TrimEnd('\')).Replace('\\', '[\\/]+'), $d[1], 'IgnoreCase')
        }
        foreach ($n in @($env:USERNAME, $env:COMPUTERNAME)) { if ($n -and $n.Length -ge 3) { $Text = [regex]::Replace($Text, '(?<![A-Za-z0-9])' + [regex]::Escape($n) + '(?![A-Za-z0-9])', '<name>', 'IgnoreCase') } }
        New-Item -ItemType Directory -Force (Split-Path $InstallLog) | Out-Null
        if ((Test-Path -LiteralPath $InstallLog) -and (Get-Item -LiteralPath $InstallLog).Length -gt 1MB) { Move-Item -LiteralPath $InstallLog -Destination ($InstallLog -replace '\.log$', '.prev.log') -Force }
        [IO.File]::AppendAllText($InstallLog, ('install: {0:yyyy-MM-dd HH:mm:ss}  {1}' -f (Get-Date), ($Text -replace '\s*\r?\n\s*', ' ')) + "`r`n", (New-Object Text.UTF8Encoding $false))
    } catch { }
}

# Keeps Windows from going to sleep while the installer works (the screen may switch off). A request of this thread only,
# not a setting: Set-KeepAwake $false, or the end of the window, takes it back.
function Set-KeepAwake([bool]$On) {
    try {
        if (-not ('NcInstall.Power' -as [type])) {
            Add-Type -Namespace NcInstall -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);' -ErrorAction Stop
        }
        [void][NcInstall.Power]::SetThreadExecutionState([uint32]$(if ($On) { 2147483649 } else { 2147483648 }))      # ES_CONTINUOUS, with ES_SYSTEM_REQUIRED
    } catch { }
}

function Invoke-ResumableDownload([string]$Url, [string]$PartPath, [long]$ExpectedBytes, [string]$BearerHost = '', [string]$BearerToken = '') {
    # A cut is not a failure: an attempt that brought new bytes starts the count again. It gives up after $maxTries attempts
    # in a row without any (about half an hour: the pauses grow to 60 s), or at an answer that will not change.
    $maxTries = 30
    $best = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
    for ($try = 1; $try -le $maxTries; $try++) {
        $have = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
        if ($have -eq $ExpectedBytes) { return }
        if ($have -gt $ExpectedBytes) { Remove-Item -LiteralPath $PartPath -Force; $have = [long]0 }
        $why = 'the connection ended early'
        try {
            $req = [Net.HttpWebRequest]::Create($Url)
            $req.Method = 'GET'
            $req.UserAgent = 'ChonkStream-Installer/1.0'
            $req.Timeout = 30000
            $req.ReadWriteTimeout = 120000
            if ($BearerToken -and $BearerHost -and ([Uri]$Url).Host -ieq $BearerHost) {
                $req.Headers['Authorization'] = "Bearer $BearerToken"
            }
            if ($have -gt 0) { $req.AddRange([long]$have) }
            $resp = $req.GetResponse()
            try {
                $status = [int]$resp.StatusCode
                $mode = if ($have -gt 0 -and $status -eq 206) { [IO.FileMode]::Append } else { $have = [long]0; [IO.FileMode]::Create }
                $inStream = $resp.GetResponseStream()
                $outStream = New-Object IO.FileStream($PartPath, $mode, [IO.FileAccess]::Write, [IO.FileShare]::None)
                try {
                    $buf = New-Object byte[] (1024 * 1024)
                    $written = $have
                    $t0 = Get-Date
                    $lastPrint = [datetime]::MinValue
                    while (($n = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {
                        $outStream.Write($buf, 0, $n)
                        $written += $n
                        $now = Get-Date
                        if (($now - $lastPrint).TotalMilliseconds -ge 500 -or $written -ge $ExpectedBytes) {
                            $lastPrint = $now
                            $el = [math]::Max(0.001, ($now - $t0).TotalSeconds)
                            $mbps = (($written - $have) / 1MB) / $el
                            $pct = if ($ExpectedBytes -gt 0) { 100.0 * $written / $ExpectedBytes } else { 0.0 }
                            Write-Host ("`r    {0} / {1} ({2,5:N1} %, {3:N1} MB/s)   " -f (Format-Size $written), (Format-Size $ExpectedBytes), $pct, $mbps) -NoNewline
                        }
                    }
                    Write-Host ''
                } finally { $outStream.Dispose() }
            } finally { $resp.Close() }
            if ((Get-Item -LiteralPath $PartPath).Length -eq $ExpectedBytes) { return }
        } catch [Net.WebException] {
            $why = $_.Exception.Message
            Write-Host ''
            $r = $_.Exception.Response
            if ($r -and [int]$r.StatusCode -eq 416 -and (Test-Path -LiteralPath $PartPath) -and (Get-Item -LiteralPath $PartPath).Length -eq $ExpectedBytes) { return }
            if ($r -and ([int]$r.StatusCode -eq 401 -or [int]$r.StatusCode -eq 403)) {
                throw "HTTP $([int]$r.StatusCode) accessing $Url. If the repository requires authentication, pass -HfToken or set `$env:HF_TOKEN."
            }
            if ($r -and [int]$r.StatusCode -ge 400 -and [int]$r.StatusCode -lt 500 -and @(408, 416, 429) -notcontains [int]$r.StatusCode) { throw }
        } catch [IO.DirectoryNotFoundException], [UnauthorizedAccessException] {
            Write-Host ''
            throw "cannot write $PartPath ($($_.Exception.GetBaseException().Message))"          # the disk, not the connection
        } catch {
            Write-Host ''
            $why = $_.Exception.Message
        }
        $now = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
        if ($now -gt $best) { $best = $now; $try = 1 }
        if ($try -eq $maxTries) { break }
        $pause = [int][math]::Min(60, 5 * [math]::Pow(2, $try - 1))
        Write-Host ("    interrupted at {0} (attempt {1}/{2} without progress): {3}; resuming in {4} s..." -f (Format-Size $now), $try, $maxTries, $why, $pause) -ForegroundColor Yellow
        Write-Log ("download of {0} interrupted at {1} of {2} bytes (attempt {3}/{4} without progress): {5}" -f (Split-Path -Leaf $PartPath), $now, $ExpectedBytes, $try, $maxTries, $why)
        Start-Sleep -Seconds $pause
    }
    throw "download of $Url stopped: $maxTries attempts in a row brought nothing (last: $why). Run install.ps1 again: it goes on where it stopped."
}

# ---------------------------------------------------------------------------------------------- resolve folders
$saved = Read-JsonFile $SettingsFile
# -ModelDir "D:\my models\" -DryRun: Windows reads \" as a quote inside the name and swallows the options behind it
foreach ($p in @(@('-ModelDir', $ModelDir), @('-ToolchainDir', $ToolchainDir), @('-ExpertFile', $ExpertFile), @('-ExpertFile2', $ExpertFile2))) {
    if ($p[1].Contains('"')) {
        Write-Host ("The path given with {0} holds a double quote: {1}" -f $p[0], $p[1]) -ForegroundColor Red
        Write-Host ('Write it without a backslash before the closing quote, for example {0} "D:\my models". Nothing was done.' -f $p[0]) -ForegroundColor Yellow
        exit 1
    }
}
$ModelDir     = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT, (Join-Path $Root 'models\nano'))
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$ExpertFile   = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $(if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $env:NC_EXPFILE }), (Join-Path $Root 'data\experts.ncx'))
$ExpertFile2  = Select-First @($ExpertFile2, $(if ($saved) { $saved.ExpertFile2 }), $(if ($env:NC_EXPFILE2 -and $env:NC_EXPFILE2 -ne 'off') { $env:NC_EXPFILE2 }), (Join-Path $Root 'data\experts2.ncx'))
# full paths: the .NET calls below do not know the current folder of PowerShell (cd)
function Get-FullPath([string]$p) { try { return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) } catch { return $p } }
$ModelDir = Get-FullPath $ModelDir; $ToolchainDir = Get-FullPath $ToolchainDir; $ExpertFile = Get-FullPath $ExpertFile; $ExpertFile2 = Get-FullPath $ExpertFile2
# the second file is built from the first one: the same name would write over what it reads
if ($ExpertFile -ieq $ExpertFile2) {
    Write-Host "The two expert files need two different names: both are $ExpertFile. Nothing was done." -ForegroundColor Red
    exit 1
}
# no final backslash (PowerShell 5.1 passes a folder with a space and a final backslash to a program as a broken line)
if ($ModelDir.Length -gt 3) { $ModelDir = $ModelDir.TrimEnd('\', '/') }
if ($ToolchainDir.Length -gt 3) { $ToolchainDir = $ToolchainDir.TrimEnd('\', '/') }
# -SkipExpertFile2 is remembered in start.settings.json; giving -ExpertFile2 on the command line asks for the file again
$SkipFromSaved = $false
$SkipAsked2 = [bool]$SkipExpertFile2
$Exp2Explicit = $PSBoundParameters.ContainsKey('ExpertFile2')
if (-not $SkipExpertFile2 -and -not $FastFiles -and -not $Exp2Explicit -and $saved -and $saved.SkipExpertFile2 -eq $true) {
    $SkipExpertFile2 = $true; $SkipFromSaved = $true
}
if ($SkipExpertFile -and $FastFiles) {
    Write-Host '-FastFiles builds the expert files and -SkipExpertFile leaves them out: give one of the two. Nothing was done.' -ForegroundColor Red
    exit 1
}
# The two expert files are built when they are asked for: -FastFiles, or a place for one of them, now or in an earlier run that
# did not finish (BuildFastFiles in start.settings.json; before 1.5 there was no such entry, and an unfinished file says the same).
$exp1State = Get-ExpertFileState $ExpertFile
$exp2State = Get-ExpertFile2State $ExpertFile2
$FastSaved = if ($saved -and $null -ne $saved.BuildFastFiles) { [bool]$saved.BuildFastFiles } else { $exp1State -eq 'BUILDING' -or $exp2State -eq 'BUILDING' }
# (a build that began and whose file is gone: you deleted it, so it is given up)
if (($exp1State -eq 'NONE' -and $script:Unchecked -contains $ExpertFile) -or ($exp2State -eq 'NONE' -and $script:Unchecked -contains $ExpertFile2)) { $FastSaved = $false }
# (naming a file that is complete only says where it is)
$placeNamed = ($PSBoundParameters.ContainsKey('ExpertFile') -and $exp1State -ne 'COMPLETE') -or ($Exp2Explicit -and $exp2State -ne 'COMPLETE')
$FastWanted = (-not $SkipExpertFile) -and ($FastFiles -or $placeNamed -or $FastSaved)
$Skip1Why = '-SkipExpertFile'
$Skip2Why = if ($SkipExpertFile) { '-SkipExpertFile: it is built from the first expert file' } elseif ($SkipFromSaved) { 'remembered from an earlier -SkipExpertFile2; give -ExpertFile2 PATH to build it' } else { '-SkipExpertFile2' }
$SkipAll = [bool]$SkipExpertFile
if ($SkipAll) { $SkipExpertFile2 = $true }      # the second file is built from the first one
elseif (-not $FastWanted) {                     # the small start; a file that is there stays in use
    if ($exp1State -ne 'COMPLETE') { $SkipExpertFile = $true; $Skip1Why = 'small start; -FastFiles builds it' }
    if ($exp2State -ne 'COMPLETE' -and -not $SkipExpertFile2) { $SkipExpertFile2 = $true; $Skip2Why = 'small start; -FastFiles builds it' }
}
if (-not $HfToken -and $env:HF_TOKEN) { $HfToken = $env:HF_TOKEN }

# ---------------------------------------------------------------------------------------------- inspect current state
if ((-not (Test-Path -LiteralPath (Join-Path $DistDir 'nc.exe') -PathType Leaf)) -and $Root -match '[\[\]]') { throw "the engine cannot be built in a folder whose path has a square bracket: rename or move $Root, then run install.ps1 again" }
$verified = Load-State
$distNc   = Join-Path $DistDir 'nc.exe'
$buildNc  = Join-Path $BuildDir 'nc.exe'
$distXf   = Join-Path $DistDir 'xf_expfile.exe'
$buildXf  = Join-Path $BuildDir 'xf_expfile.exe'
$clangExe = [IO.Path]::Combine($ToolchainDir, 'llvm-mingw\bin\clang++.exe')
$hasSrc   = Test-Path -LiteralPath (Join-Path $Root 'build.ps1') -PathType Leaf

$haveNc      = (Test-Path -LiteralPath $distNc -PathType Leaf)
$needBuildNc = (-not $haveNc) -and (-not (Test-Path -LiteralPath $buildNc -PathType Leaf))
$haveXf      = (Test-Path -LiteralPath $distXf -PathType Leaf) -or (Test-Path -LiteralPath $buildXf -PathType Leaf)
$expDone     = $exp1State -eq 'COMPLETE'
$needBuildXf = $hasSrc -and (-not $SkipExpertFile) -and (-not $expDone) -and (-not $haveXf)
# second expert file: builder dist\xf_expfile2.exe (prebuilt zip) or build\xf_expfile2.exe (built here if build.ps1 knows it)
$distXf2  = Join-Path $DistDir 'xf_expfile2.exe'
$buildXf2 = Join-Path $BuildDir 'xf_expfile2.exe'
$haveXf2  = (Test-Path -LiteralPath $distXf2 -PathType Leaf) -or (Test-Path -LiteralPath $buildXf2 -PathType Leaf)
$canBuildXf2 = $hasSrc -and ((Get-Content -LiteralPath (Join-Path $Root 'build.ps1') -Raw) -match "'xf_expfile2'")
$exp2Done  = $exp2State -eq 'COMPLETE'
# Without the AVX-512 CPU kernel the engine never uses the second file: skip it by default (an explicit -ExpertFile2
# still builds it, for example for another PC). A file that is already complete is kept and reported as such.
$cxSupport = Get-CompactKernelSupport @($distNc, $buildNc)
$Skip2Cpu  = (-not $SkipExpertFile2) -and (-not $exp2Done) -and (-not $Exp2Explicit) -and ($cxSupport.State -eq 'no')
$needBuildXf2 = $canBuildXf2 -and (-not $SkipExpertFile2) -and (-not $Skip2Cpu) -and (-not $exp2Done) -and (-not $haveXf2)
$needCompiler = $hasSrc -and ($needBuildNc -or $needBuildXf -or $needBuildXf2) -and (-not (Test-Path -LiteralPath $clangExe -PathType Leaf))
$destLlvm = [IO.Path]::Combine($ToolchainDir, 'llvm-mingw')

# What would stop this installation later, after hours of download: named in the plan, and it ends there.
$stops = @()
if ($needBuildNc -and -not $hasSrc) { $stops += "dist\nc.exe is missing from this release folder. Unpack the ZIP again into $Root, and look into the quarantine of your antivirus: it may have taken the file." }
if ($needCompiler -and (Test-Path -LiteralPath $destLlvm)) { $stops += "$destLlvm exists, but it is not the compiler this script installs (no bin\clang++.exe in it). It is left as it is: choose another folder with -ToolchainDir, or rename that one." }
if ($needCompiler -and -not (Test-DriveThere $ToolchainDir)) { $stops += "the drive of -ToolchainDir $ToolchainDir is not there" }

$haveNvrtc = (Test-NvrtcIn $DistDir)
$tcNvrtcDir = ''
foreach ($cand in @([IO.Path]::Combine($ToolchainDir, 'nvrtc'), [IO.Path]::Combine($ToolchainDir, 'venv\Lib\site-packages\nvidia\cuda_nvrtc\bin'))) {
    if (Test-NvrtcIn $cand) { $tcNvrtcDir = $cand; break }
}
$needNvrtcDownload = (-not $haveNvrtc) -and (-not $tcNvrtcDir)

# Inspect each model file
$modelPlan = @()
$modelDownloadBytes = [double]0
foreach ($mf in $ModelFiles) {
    $dst  = [IO.Path]::Combine($ModelDir, $mf.Name)
    $part = $dst + '.part'
    $st = 'DOWNLOAD'; $rem = [double]$mf.Size
    if (Test-Path -LiteralPath $dst -PathType Leaf) {
        $item = Get-Item -LiteralPath $dst
        $vrec = $verified[$dst]
        if ($item.Length -eq $mf.Size -and $vrec -and $vrec.sha256 -eq $mf.Sha256 -and $vrec.mtime -eq $item.LastWriteTimeUtc.ToString('o')) {
            $st = 'OK (verified)'; $rem = 0
        } elseif ($item.Length -eq $mf.Size) {
            $st = "VERIFY SHA-256; if it is another file: kept as $(Split-Path -Leaf (Get-OldName $dst)), then DOWNLOAD"; $rem = 0
        } else {
            $st = "DOWNLOAD (yours has another size: kept as $(Split-Path -Leaf (Get-OldName $dst)))"; $rem = [double]$mf.Size
        }
    } elseif (Test-Path -LiteralPath $part -PathType Leaf) {
        $plen = (Get-Item -LiteralPath $part).Length
        if ($plen -gt 0 -and $plen -lt $mf.Size) {
            $st = ('RESUME from {0}' -f (Format-Size $plen))
            $rem = [double]($mf.Size - $plen)
        } elseif ($plen -eq $mf.Size) {
            $st = 'VERIFY .part SHA-256'; $rem = 0
        }
    }
    $modelDownloadBytes += $rem
    $modelPlan += [pscustomobject]@{ File = $mf; Dst = $dst; Part = $part; Status = $st; Remaining = $rem }
}

# The engine reads every .safetensors file of the folder and stops when the same tensor is in two of them
$extraWeights = @()
if (Test-Path -LiteralPath $ModelDir -PathType Container) { $extraWeights = @(Get-ChildItem -LiteralPath $ModelDir -File -Filter '*.safetensors' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name } | Where-Object { $_ -like '*.safetensors' -and @($ModelFiles | ForEach-Object { $_.Name }) -notcontains $_ }) }
if ($modelDownloadBytes -gt 0 -and -not (Test-DriveThere $ModelDir)) { $stops += "the drive of -ModelDir $ModelDir is not there" }
if (-not $SkipExpertFile -and -not $expDone -and ($haveXf -or $needBuildXf) -and -not (Test-DriveThere $ExpertFile)) { $stops += "the drive of -ExpertFile $ExpertFile is not there (give another place, or -SkipExpertFile)" }
if (-not $SkipExpertFile2 -and -not $Skip2Cpu -and -not $exp2Done -and ($haveXf2 -or $needBuildXf2) -and -not (Test-DriveThere $ExpertFile2)) { $stops += "the drive of -ExpertFile2 $ExpertFile2 is not there (give another place, or -SkipExpertFile2)" }

foreach ($x in @(@('-ExpertFile', $ExpertFile, $SkipExpertFile, 'experts.ncx'), @('-ExpertFile2', $ExpertFile2, $SkipExpertFile2, 'experts2.ncx'))) {
    if (-not $x[2] -and (Test-Path -LiteralPath $x[1] -PathType Container)) { $stops += ('{0} {1} is a folder: give the name of the file too, for example {0} "{2}"' -f $x[0], $x[1], (Join-Path $x[1] $x[3])) }
}

$totalDownloadBytes = $modelDownloadBytes + $(if ($needNvrtcDownload) { [double]$NvrtcSize } else { 0 }) + $(if ($needCompiler) { [double]$LlvmSize } else { 0 })

# ---------------------------------------------------------------------------------------------- display plan
Write-Host ''
Write-Host 'ChonkStream Installer' -ForegroundColor Cyan
Write-Host ('  Mode         : {0}' -f $(if ($DryRun) { 'DRY RUN (no downloads, no writes)' } else { 'install / resume' }))
Write-Host ('  Project root : {0}' -f $Root)
Write-Host ('  Model folder : {0}' -f $ModelDir)
Write-Host ('  Expert file  : {0}{1}' -f $ExpertFile, $(if ($SkipExpertFile) { " (not built: $Skip1Why)" } elseif ($expDone) { ' (already complete)' } elseif ($exp1State -eq 'BUILDING') { ' (unfinished build: will resume)' } elseif ($exp1State -eq 'OTHER') { ' (not a complete or resumable expert file: left as it is)' } else { ' (49.6 GB, optional)' }))
Write-Host ('  Expert file 2: {0}{1}' -f $ExpertFile2, $(if ($SkipExpertFile2) { " (not built: $Skip2Why)" } elseif ($Skip2Cpu) { ' (skipped: no AVX-512 CPU kernel on this processor)' } elseif ($exp2Done) { ' (already complete)' } elseif ($exp2State -eq 'BUILDING') { ' (unfinished build: will resume)' } elseif ($exp2State -eq 'OTHER') { ' (not a complete or resumable second expert file: left as it is)' } else { ' (46.5 GB more, optional)' }))
if ($needBuildNc -or $needBuildXf -or $needBuildXf2) {
    Write-Host ('  Toolchain    : {0}' -f $ToolchainDir)
} else {
    Write-Host ('  Engine       : {0} found (no compiler needed)' -f $(if ($haveNc) { 'prebuilt dist\nc.exe' } else { 'build\nc.exe' })) -ForegroundColor Green
}
Write-Host ''

Write-Host 'Plan & external sources (nothing is downloaded without your confirmation; no user data is sent):' -ForegroundColor Cyan
Write-Host ''
Write-Host ("  1. Model weights — Hugging Face: {0}" -f $HfPage)
Write-Host ("     Pinned revision: {0}" -f $HfRev)
Write-Host '     Licence: Mistral 5 Ecosystem Open-Weight License (read it on the model page; weights are never redistributed by ChonkStream).'
foreach ($mp in $modelPlan) {
    Write-Host ("     - {0,-42} {1,9}  [{2}]" -f $mp.File.Name, (Format-Size $mp.File.Size), $mp.Status)
    Write-Host ("       SHA-256: {0}" -f $mp.File.Sha256) -ForegroundColor DarkGray
}
function Show-ExtraWeights {
    if (-not $extraWeights.Count) { return }
    Write-Host ("     WARNING: the folder also holds {0}." -f (($extraWeights | Select-Object -First 5) -join ', ') + $(if ($extraWeights.Count -gt 5) { " (and $($extraWeights.Count - 5) more)" } else { '' })) -ForegroundColor Yellow
    Write-Host '       The engine reads every .safetensors file there and stops when a tensor appears twice: move the other weights out.' -ForegroundColor Yellow
}
Show-ExtraWeights
Write-Host ''

Write-Host ("  2. NVIDIA NVRTC {0} (runtime CUDA kernel compiler; Python-free wheel extraction)" -f $NvrtcVersion)
if ($haveNvrtc) {
    Write-Host ("     - Already present in {0} [OK]" -f $DistDir) -ForegroundColor Green
} elseif ($tcNvrtcDir) {
    Write-Host ("     - Already present in {0}; will copy into {1} [COPY]" -f $tcNvrtcDir, $DistDir)
} else {
    Write-Host ("     - Source : {0}" -f $NvrtcUrl)
    Write-Host ("       Size   : {0}  SHA-256: {1}" -f (Format-Size $NvrtcSize), $NvrtcSha256) -ForegroundColor DarkGray
    Write-Host '       Licence: NVIDIA proprietary licence (extracted locally from NVIDIA''s PyPI wheel; never redistributed by ChonkStream).'
}
Write-Host ''

Write-Host '  3. Engine binary (dist\nc.exe)'
if ($haveNc -and -not $needBuildXf -and -not $needBuildXf2) {
    Write-Host ("     - Prebuilt {0} already present [OK]" -f $distNc) -ForegroundColor Green
} elseif (-not $needBuildNc -and -not $needBuildXf -and -not $needBuildXf2) {
    Write-Host ("     - {0} already built; will copy to dist\ [COPY]" -f $buildNc)
} else {
    if (-not $needBuildNc) {
        $xfList = @(); if ($needBuildXf) { $xfList += 'xf_expfile.exe' }; if ($needBuildXf2) { $xfList += 'xf_expfile2.exe' }
        Write-Host ('     - nc.exe already present; only the expert-file builder(s) {0} are built' -f ($xfList -join ', '))
    }
    if (-not $hasSrc) {
        Write-Host '     - MISSING: neither dist\nc.exe nor the sources are in this folder (see below).' -ForegroundColor Red
    } elseif ($needCompiler -and (Test-Path -LiteralPath $destLlvm)) {
        Write-Host ("     - The compiler cannot go to {0}: that folder is there and holds something else (see below)." -f $destLlvm) -ForegroundColor Red
    } elseif ($needCompiler) {
        Write-Host ("     - Download compiler {0}.zip ({1}) -> {2}" -f $LlvmName, (Format-Size $LlvmSize), $ToolchainDir)
        Write-Host ("       Source : {0}" -f $LlvmUrl) -ForegroundColor DarkGray
        Write-Host ("       SHA-256: {0}" -f $LlvmSha256) -ForegroundColor DarkGray
        Write-Host '     - Build the missing programs with clang++ (no Python needed) and assemble dist\'
    } else {
        Write-Host ("     - Build the missing programs using the compiler in {0} and assemble dist\" -f $ToolchainDir)
    }
}
Write-Host ''

# The free space on the drive of a file as it will be when its step starts: the rest of the model comes first
function Get-FreeLater([string]$Path) {
    $f = Get-DriveFree ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($Path)))
    if ($f -lt 0) { return $f }
    if ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Path)) -ieq [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($ModelDir))) { $f -= $modelDownloadBytes }
    return [math]::Max(0.0, $f)
}
# An unfinished file that this run does not go on with: said in the plan and in the step
function Show-LeftBuild([string]$State, [string]$Path, [string]$Margin) {
    if ($State -eq 'BUILDING') { Write-Host ("{0}The unfinished build {1} keeps its {2} of disk: -FastFiles finishes it, or delete the file." -f $Margin, $Path, (Format-Size (Get-Item -LiteralPath $Path).Length)) -ForegroundColor Yellow }
}
Write-Host '  4. Expert file (data\experts.ncx, optional, ~8.5 min, 49.6 GB; needs ~110 GB free while building)'
if ($SkipExpertFile) {
    Write-Host "     - Not built ($Skip1Why)." -ForegroundColor DarkGray
    Show-LeftBuild $exp1State $ExpertFile '       '
} elseif ($expDone) {
    Write-Host ("     - Already complete: {0} [OK]" -f $ExpertFile) -ForegroundColor Green
} elseif ($exp1State -eq 'OTHER') {
    Write-Host ("     - {0} exists but is not a complete or resumable expert file: skipped (delete it to build it again)." -f $ExpertFile) -ForegroundColor Yellow
} elseif (-not $haveXf -and -not $needBuildXf) {
    Write-Host '     - xf_expfile.exe not found and no source to build it: skipped (the engine runs from the checkpoint).' -ForegroundColor Yellow
} elseif ($exp1State -eq 'BUILDING') {
    Write-Host ("     - Resume the unfinished build of {0} (its space is already reserved) and verify checksums." -f $ExpertFile)
} else {
    $efFree = Get-FreeLater $ExpertFile
    if ($efFree -ge 0 -and $efFree -lt $ExpNeedFree) {
        Write-Host ("     - Insufficient free space ({0} free when this step starts, needs {1}): will skip and run from checkpoint shards instead." -f (Format-Size $efFree), (Format-Size $ExpNeedFree)) -ForegroundColor Yellow
    } else {
        Write-Host ("     - Build {0} (resumable) and verify checksums." -f $ExpertFile)
    }
}
Write-Host ''

# Will the first expert file exist when step 5 starts? (the second one is built from it)
$exp1Planned = $expDone
if (-not $SkipExpertFile -and $exp1State -in 'NONE', 'BUILDING' -and ($haveXf -or $needBuildXf)) {
    $f1 = Get-FreeLater $ExpertFile
    $exp1Planned = $exp1State -eq 'BUILDING' -or -not ($f1 -ge 0 -and $f1 -lt $ExpNeedFree)
}
# The free space the second file needs, as it will be when its step starts: a first file still to be built on the same
# drive takes its 49.6 GB first.
function Get-Exp2FreeAtStart {
    $f2 = Get-FreeLater $ExpertFile2
    if ($f2 -lt 0) { return $f2 }
    $sameDrive = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($ExpertFile2)) -ieq [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($ExpertFile))
    if ($sameDrive -and $exp1State -eq 'NONE' -and -not $SkipExpertFile) { $f2 = [math]::Max(0.0, $f2 - $ExpBytes) }
    return $f2
}
Write-Host '  5. Second expert file (data\experts2.ncx, optional, 46.5 GB; built from the first file, then every record verified)'
Write-Host '     The same experts as compact records: more of them fit in the RAM given to the engine, so fewer are read from' -ForegroundColor DarkGray
Write-Host '     the disk while generating and generation is faster. Used only with the AVX-512 CPU kernel.' -ForegroundColor DarkGray
Write-Host '     It costs 46.5 GB more on top of the 49.6 GB first file and the 63 GB of model files; the engine runs without it, slower.' -ForegroundColor DarkGray
if ($cxSupport.State -eq 'no') {
    Write-Host ("     CPU check: {0}." -f $cxSupport.Why) -ForegroundColor DarkGray
}
if ($SkipExpertFile2) {
    Write-Host "     - Not built ($Skip2Why)." -ForegroundColor DarkGray
    Show-LeftBuild $exp2State $ExpertFile2 '       '
} elseif ($Skip2Cpu) {
    Write-Host '     - Skipped: the engine uses compact records only with the AVX-512 CPU kernel, which this processor cannot run, so' -ForegroundColor Yellow
    Write-Host '       it would never read this file (46.5 GB saved). Give -ExpertFile2 PATH to build it anyway, for example for another PC.' -ForegroundColor Yellow
    if ($exp2State -eq 'BUILDING') { Write-Host ("       The unfinished build {0} is left as it is; delete it to free its space." -f $ExpertFile2) -ForegroundColor Yellow }
} elseif ($exp2Done) {
    Write-Host ("     - Already complete: {0} [OK]" -f $ExpertFile2) -ForegroundColor Green
} elseif (-not $haveXf2 -and -not $needBuildXf2) {
    Write-Host '     - xf_expfile2.exe not found and no source to build it: skipped (the engine runs without this file).' -ForegroundColor Yellow
} elseif (-not $exp1Planned) {
    Write-Host '     - Skipped: it is built from the first expert file, which this plan does not produce (see step 4).' -ForegroundColor Yellow
} elseif ($exp2State -eq 'OTHER') {
    Write-Host ("     - {0} exists but is not a complete or resumable second expert file: skipped (delete it to build it again)." -f $ExpertFile2) -ForegroundColor Yellow
} elseif ($exp2State -eq 'BUILDING') {
    Write-Host ("     - Resume the unfinished build of {0} (its space is already reserved) and verify every record." -f $ExpertFile2)
} else {
    $e2Free = Get-Exp2FreeAtStart
    if ($e2Free -ge 0 -and $e2Free -lt $Exp2NeedFree) {
        Write-Host ("     - Insufficient free space ({0} free when this step starts, needs {1} while building): will skip (the engine runs without it)." -f (Format-Size $e2Free), (Format-Size $Exp2NeedFree)) -ForegroundColor Yellow
    } else {
        Write-Host ("     - Build {0} from the first expert file (resumable; needs {1} free while building) and verify every record." -f $ExpertFile2, (Format-Size $Exp2NeedFree))
    }
}
Write-Host ''

Write-Host '  6. Start ChonkStream'
if ($NoStart) {
    Write-Host '     - Save start.settings.json and exit (-NoStart).' -ForegroundColor DarkGray
} else {
    Write-Host '     - Save start.settings.json, launch start.ps1, and open http://127.0.0.1:8080/ in your browser.'
}
Write-Host ''
Write-Host ("Total remaining download: {0}" -f (Format-Size $totalDownloadBytes)) -ForegroundColor Cyan

# What each drive needs: the steps that write there, in their order, each with the free space it asks for when it starts
function Get-DiskNeed([bool]$WithModel, [bool]$With1, [bool]$With2) {
    $steps = @()
    if ($WithModel -and $modelDownloadBytes -gt 0) { $steps += , @($ModelDir, $modelDownloadBytes, ($modelDownloadBytes + 1e9)) }
    if ($With1 -and $exp1State -eq 'NONE') { $steps += , @($ExpertFile, $ExpBytes, $ExpNeedFree) }
    if ($With2 -and $exp2State -eq 'NONE') { $steps += , @($ExpertFile2, $Exp2Bytes, $Exp2NeedFree) }
    $o = [ordered]@{}
    foreach ($s in $steps) {
        $d = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($s[0])).ToUpperInvariant()
        if (-not $o.Contains($d)) { $o[$d] = @{ Free = [double]0; Kept = [double]0 } }
        $o[$d].Free = [math]::Max($o[$d].Free, $o[$d].Kept + $s[2]); $o[$d].Kept += $s[1]
    }
    return $o
}
# The files that would make this installation faster and that this run does not build ('' = none, or refused by you)
$want2 = (-not $exp2Done) -and $cxSupport.State -ne 'no' -and -not ($SkipFromSaved -or $SkipAsked2)
function Get-FastOffer {
    $m1 = $exp1State -ne 'COMPLETE'
    if (-not $m1 -and -not $want2) { return '' }
    $need = Get-DiskNeed $false $m1 $want2
    $kept = 0.0; foreach ($d in $need.Keys) { $kept += $need[$d].Kept }
    $free = (@($need.Keys) | ForEach-Object { '{0:N0} GB free on {1} when it starts' -f [math]::Ceiling($need[$_].Free / 1e9), $_ }) -join ', '
    return ('{0} faster generation{1}' -f $(if ($m1 -and $want2) { 'two more files for' } else { 'one more file for' }), $(if ($kept) { ' ({0:N0} GB of disk; {1})' -f ($kept / 1e9), $free } else { '' }))
}
$FastCommand = 'powershell -ExecutionPolicy Bypass -File .\install.ps1 -FastFiles'
$planNeed = Get-DiskNeed $true ($FastWanted -and -not $SkipExpertFile) ($FastWanted -and -not $SkipExpertFile2 -and -not $Skip2Cpu)
foreach ($d in $planNeed.Keys) {
    Write-Host ("Disk space for this plan: {0} free on {1} at the start, of which {2} stay used" -f (Format-Size $planNeed[$d].Free), $d, (Format-Size $planNeed[$d].Kept)) -ForegroundColor Cyan
}
if (-not $FastWanted) {
    $offer = Get-FastOffer
    if ($offer) { Write-Host "Small start: this plan is all you need to chat. Later, if you want: $offer" -ForegroundColor Cyan; Write-Host "  $FastCommand" -ForegroundColor Cyan }
}

# Disk space sanity check for remaining downloads
$mdFree = Get-DriveFree $ModelDir
$mdRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($ModelDir))
if ($modelDownloadBytes -gt 0) {
    if ($mdFree -lt 0) {
        Write-Host ("The free space on {0} cannot be read." -f $mdRoot) -ForegroundColor Yellow
    } else {
        $okSpace = $mdFree -ge ($modelDownloadBytes + 1e9)
        Write-Host ("Free space on {0}: {1} ({2})" -f $mdRoot, (Format-Size $mdFree), $(if ($okSpace) { 'OK for model download' } else { 'WARNING: may not fit remaining model files' })) -ForegroundColor $(if ($okSpace) { 'Green' } else { 'Yellow' })
    }
}

if ($stops.Count) {
    Write-Host ''
    Write-Host 'This installation cannot go through:' -ForegroundColor Red
    foreach ($s in $stops) { Write-Host "  - $s" -ForegroundColor Red }
    Write-Host 'Nothing was downloaded or modified.' -ForegroundColor Yellow
    exit 1
}
if ($DryRun) {
    Write-Host ''
    Write-Host 'Dry run complete. Nothing was downloaded or modified.' -ForegroundColor Green
    exit 0
}
# From here to the settings of step 6: errors go to the log, and the finally block lets the PC sleep again.
Write-Log ('started: Windows build {0}, PowerShell {1}; to download {2}; free on the model drive {3}; engine {4}' -f [Environment]::OSVersion.Version.Build, $PSVersionTable.PSVersion, (Format-Size $totalDownloadBytes), (Format-Size $mdFree), $(if ($needBuildNc) { 'to build' } else { 'present' }))
try {
if ($modelDownloadBytes -gt 0 -and $mdFree -ge 0 -and $mdFree -lt ($modelDownloadBytes + 1e9)) {
    throw ("Not enough free space on {0} for the remaining model files: {1} free, {2} needed (plus 1 GB margin). Free some space or choose another -ModelDir." -f $mdRoot, (Format-Size $mdFree), (Format-Size $modelDownloadBytes))
}

# ---------------------------------------------------------------------------------------------- hardware pre-check
$docScript = Join-Path $Root 'doctor.ps1'
if (Test-Path -LiteralPath $docScript -PathType Leaf) {
    Write-Host ''
    Write-Host 'Checking hardware (GPU, CPU, RAM)...' -ForegroundColor Cyan
    & $docScript -ModelDir $ModelDir -ToolchainDir $ToolchainDir -ExpertFile $ExpertFile -ExpertFile2 $ExpertFile2 -Installing
    Write-Log "hardware check: doctor.ps1 exit code $LASTEXITCODE"
    if ($LASTEXITCODE -eq 2) {
        throw 'This PC does not meet the hardware requirements shown above (doctor.ps1 exited with code 2).'
    }
}

# ---------------------------------------------------------------------------------------------- upfront confirmation
if (-not $Yes) {
    Write-Host ''
    Write-Host ("By continuing, you confirm that you have read and accept the model licence at {0}" -f $HfPage) -ForegroundColor Yellow
    if ($needNvrtcDownload) {
        Write-Host 'and NVIDIA''s licence for the NVRTC runtime compiler wheel.' -ForegroundColor Yellow
    }
    $ans = Read-Host 'Proceed with this installation plan? [y/N]'
    if ($ans -notmatch '^(y|yes)$') {
        Write-Host 'Installation cancelled.' -ForegroundColor Yellow
        Write-Log 'cancelled at the question'
        exit 0
    }
}
$engineRuns = @(Get-Process -Name nc -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith("$Root\", [StringComparison]::OrdinalIgnoreCase) }).Count -gt 0
Set-KeepAwake $true
Write-Host ''
Write-Host 'The PC stays awake until the installer ends (the screen may switch off). Log: logs\install.log' -ForegroundColor DarkGray

# The folders are remembered now, not only at the end: after a stop, install.ps1 without options, start.bat and
# uninstall.ps1 find the same ones. Step 6 writes the final settings.
$early = [ordered]@{ ModelDir = ''; ExpertFile = ''; ExpertFile2 = ''; SkipExpertFile2 = $false; ToolchainDir = '' }
if ($saved) { foreach ($p in $saved.PSObject.Properties) { $early[$p.Name] = $p.Value } }
$early.ModelDir = $ModelDir
if ($PSBoundParameters.ContainsKey('ExpertFile')) { $early.ExpertFile = $ExpertFile }
if ($Exp2Explicit) { $early.ExpertFile2 = $ExpertFile2 }
if ($PSBoundParameters.ContainsKey('ToolchainDir')) { $early.ToolchainDir = $ToolchainDir }
$early.SkipExpertFile2 = [bool]($SkipFromSaved -or $SkipAsked2)
$early.BuildFastFiles = [bool]$FastWanted                 # until the files are there: a plain run after a stop goes on with them
($early | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8
foreach ($p in @($script:Unchecked)) { if (-not (Test-Path -LiteralPath $p)) { Set-Unchecked $p $false } }

# ---------------------------------------------------------------------------------------------- step 1: model files
Write-Host ''
Write-Host '=== Step 1: Model files ===' -ForegroundColor Cyan
Write-Log 'step 1: model files'
New-Item -ItemType Directory -Force $ModelDir | Out-Null
foreach ($mp in $modelPlan) {
    $mf = $mp.File
    $dst = $mp.Dst
    $part = $mp.Part
    if ($mp.Status -eq 'OK (verified)') {
        Write-Host ("  [OK] {0}" -f $mf.Name) -ForegroundColor Green
        continue
    }
    if (Test-Path -LiteralPath $dst -PathType Leaf) {
        $len = (Get-Item -LiteralPath $dst).Length
        if ($len -eq $mf.Size) {
            Write-Host ("  verifying existing {0} ({1}) ..." -f $mf.Name, (Format-Size $mf.Size)) -NoNewline
            $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $dst).Hash.ToLowerInvariant()
            if ($h -eq $mf.Sha256) {
                Write-Host ' OK' -ForegroundColor Green
                $verified[$dst] = @{ sha256 = $h; size = $mf.Size; mtime = (Get-Item -LiteralPath $dst).LastWriteTimeUtc.ToString('o') }
                Save-State $verified
                continue
            }
            Write-Host ' DIFFERENT' -ForegroundColor Yellow
        }
        # damaged, or yours: a changed model has files of the same names, often of the same sizes. Kept, never deleted.
        $old = Get-OldName $dst
        Move-Item -LiteralPath $dst -Destination $old
        Write-Host ("  {0} has another {1}: it is kept as {2} (delete it yourself if you do not need it)" -f $mf.Name, $(if ($len -eq $mf.Size) { 'content' } else { 'size' }), (Split-Path -Leaf $old)) -ForegroundColor Yellow
        Write-Log ('{0} was another file: kept as {1}' -f $mf.Name, (Split-Path -Leaf $old))
    }
    $rest = $mf.Size - $(if (Test-Path -LiteralPath $part) { (Get-Item -LiteralPath $part).Length } else { 0 })
    $freeNow = Get-DriveFree $ModelDir
    if ($freeNow -ge 0 -and $rest -gt 0 -and $freeNow -lt $rest) { throw ("not enough free space for {0}: {1} free, {2} needed" -f $mf.Name, (Format-Size $freeNow), (Format-Size $rest)) }
    $url = "$HfBase/$($mf.Name)"
    Write-Host ("  downloading {0} ({1}) ..." -f $mf.Name, (Format-Size $mf.Size))
    Write-Log ('downloading {0} [{1}]' -f $mf.Name, $mp.Status)
    Invoke-ResumableDownload -Url $url -PartPath $part -ExpectedBytes $mf.Size -BearerHost 'huggingface.co' -BearerToken $HfToken
    Write-Host ("  verifying SHA-256 of {0} ..." -f $mf.Name) -NoNewline
    $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $part).Hash.ToLowerInvariant()
    if ($h -ne $mf.Sha256) {
        Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
        throw "SHA-256 mismatch for $($mf.Name): expected $($mf.Sha256), got $h"
    }
    Move-Item -LiteralPath $part -Destination $dst -Force
    $verified[$dst] = @{ sha256 = $h; size = $mf.Size; mtime = (Get-Item -LiteralPath $dst).LastWriteTimeUtc.ToString('o') }
    Save-State $verified
    Write-Host ' OK' -ForegroundColor Green
    Write-Log ('{0} complete, SHA-256 verified' -f $mf.Name)
}

# ---------------------------------------------------------------------------------------------- step 2: NVRTC DLLs
Write-Host ''
Write-Host '=== Step 2: NVIDIA NVRTC DLLs ===' -ForegroundColor Cyan
Write-Log 'step 2: NVRTC'
New-Item -ItemType Directory -Force $DistDir | Out-Null
if ($haveNvrtc) {
    Write-Host ("  [OK] NVRTC DLLs already in {0}" -f $DistDir) -ForegroundColor Green
} elseif ($tcNvrtcDir) {
    foreach ($d in $NvrtcDlls) { Copy-Item -LiteralPath (Join-Path $tcNvrtcDir $d) -Destination $DistDir -Force }
    Write-Host ("  copied NVRTC DLLs from {0} to {1}" -f $tcNvrtcDir, $DistDir) -ForegroundColor Green
} else {
    $getNvrtc = Join-Path $Root 'tools\get_nvrtc.ps1'
    if (-not (Test-Path -LiteralPath $getNvrtc -PathType Leaf)) { throw "missing $getNvrtc" }
    & $getNvrtc -OutDir $DistDir -Yes
    if ($LASTEXITCODE -ne 0) { throw 'failed to fetch NVRTC DLLs' }
}

# ---------------------------------------------------------------------------------------------- step 3: engine binary
Write-Host ''
Write-Host '=== Step 3: ChonkStream engine ===' -ForegroundColor Cyan
Write-Log 'step 3: engine'
if (-not $needBuildNc -and -not $needBuildXf -and -not $needBuildXf2) {
    if (-not $haveNc) {
        Copy-Item -LiteralPath $buildNc -Destination $distNc -Force
        Write-Host ("  copied {0} to {1}" -f $buildNc, $distNc) -ForegroundColor Green
    }
    Write-Host ("  [OK] {0} ready" -f $distNc) -ForegroundColor Green
} else {
    if (-not $hasSrc) { throw "neither $distNc nor build.ps1 exists in $Root" }
    if ($needCompiler) {
        New-Item -ItemType Directory -Force $ToolchainDir | Out-Null
        # What this script puts there ends in .part until it is in place, so that a later run can use it again. A .zip is
        # somebody else's (or of an earlier version of this script): used when it is the right file, never deleted.
        $zipPart = Join-Path $ToolchainDir "$LlvmName.zip.part"
        $zipFile = Join-Path $ToolchainDir "$LlvmName.zip"
        if ((Test-Path -LiteralPath $zipFile -PathType Leaf) -and (Get-FileHash -Algorithm SHA256 -LiteralPath $zipFile).Hash -ieq $LlvmSha256) {
            Write-Host ("  using {0} (SHA-256 OK)" -f $zipFile) -ForegroundColor Green
        } else {
        Write-Host ("  downloading {0}.zip ({1}) ..." -f $LlvmName, (Format-Size $LlvmSize))
        Invoke-ResumableDownload -Url $LlvmUrl -PartPath $zipPart -ExpectedBytes $LlvmSize
        Write-Host '  verifying SHA-256 of llvm-mingw ...' -NoNewline
        $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPart).Hash.ToLowerInvariant()
        if ($h -ne $LlvmSha256) {
            Remove-Item -LiteralPath $zipPart -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for $LlvmName.zip: expected $LlvmSha256, got $h"
        }
        Write-Host ' OK' -ForegroundColor Green
        $zipFile = $zipPart
        }
        Write-Host ("  extracting into {0} ..." -f $ToolchainDir)
        $unpacked = Join-Path $ToolchainDir "$LlvmName.part"
        New-Item -ItemType Directory -Force $unpacked | Out-Null
        # the tar of Windows, not the first one on the PATH: the one of Git reads C: as the name of a computer
        $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
        if (-not (Test-Path -LiteralPath $tar -PathType Leaf)) { $tar = 'tar' }
        & $tar -xf $zipFile -C $unpacked --strip-components 1
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $unpacked 'bin\clang++.exe') -PathType Leaf)) { throw "$tar could not unpack $zipFile (exit code $LASTEXITCODE)" }
        if (Test-Path -LiteralPath $destLlvm) { throw "$destLlvm exists: rename it, then run install.ps1 again" }
        Rename-Item -LiteralPath $unpacked -NewName 'llvm-mingw'
        if (Test-Path -LiteralPath $zipPart) { Remove-Item -LiteralPath $zipPart -Force }
    }
    # Put NVRTC DLLs into $ToolchainDir\nvrtc so env.ps1 / build.ps1 / make_dist.ps1 also find them without Python
    $tcNvrtcOut = Join-Path $ToolchainDir 'nvrtc'
    New-Item -ItemType Directory -Force $tcNvrtcOut | Out-Null
    foreach ($d in $NvrtcDlls) { if (-not (Test-Path -LiteralPath (Join-Path $tcNvrtcOut $d))) { Copy-Item -LiteralPath (Join-Path $DistDir $d) -Destination $tcNvrtcOut } }

    $targets = @()
    if ($needBuildNc) { $targets += 'nc' }
    if ($needBuildXf) { $targets += 'xf_expfile' }
    if ($needBuildXf2) { $targets += 'xf_expfile2' }
    if ($targets.Count -gt 0) {
        Write-Host ("  building {0} ..." -f ($targets -join ', '))
        $env:NC_TC = $ToolchainDir
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build.ps1') @targets
        if ($LASTEXITCODE -ne 0) { throw 'build.ps1 failed' }
    }
    if (-not $haveNc) {
        Copy-Item -LiteralPath $buildNc -Destination $distNc -Force
        foreach ($d in $NvrtcDlls) { Copy-Item -LiteralPath (Join-Path $DistDir $d) -Destination $BuildDir -Force }
    }
    Write-Host ("  assembled {0}" -f $distNc) -ForegroundColor Green
}

# nc.exe starts scripts and local MCP servers only through nc-sandbox.exe in its own folder. (Installations made from the
# sources before 1.3.1 lack it: this also repairs them.)
$buildSbx = Join-Path $BuildDir 'nc-sandbox.exe'; $distSbx = Join-Path $DistDir 'nc-sandbox.exe'
if ((Test-Path -LiteralPath $buildSbx -PathType Leaf) -and (-not $haveNc -or -not (Test-Path -LiteralPath $distSbx -PathType Leaf))) {
    Copy-Item -LiteralPath $buildSbx -Destination $distSbx -Force
    Write-Host ("  copied {0} to {1}" -f $buildSbx, $distSbx) -ForegroundColor Green
} elseif (-not (Test-Path -LiteralPath $distSbx -PathType Leaf)) {
    Write-Host '  warning: nc-sandbox.exe is missing next to nc.exe: scripts, local MCP servers and programs of the agent will be refused.' -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------------------------- step 4: expert file
Write-Host ''
Write-Host '=== Step 4: Expert file (optional) ===' -ForegroundColor Cyan
Write-Log 'step 4: expert file'
$expUsed = ''
if ($SkipExpertFile) {
    Write-Host "  not built ($Skip1Why)." -ForegroundColor DarkGray
    Show-LeftBuild $exp1State $ExpertFile '  '
} elseif ($exp1State -eq 'OTHER') {
    Write-Host ("  {0} exists but is not a complete or resumable expert file; skipping. Delete it and run install.ps1 -FastFiles to build it." -f $ExpertFile) -ForegroundColor Yellow
} elseif ($expDone -and $script:Unchecked -notcontains $ExpertFile) {
    Write-Host ("  [OK] {0} already complete" -f $ExpertFile) -ForegroundColor Green
    $expUsed = $ExpertFile
} else {
    $xfExe = if (Test-Path -LiteralPath $distXf -PathType Leaf) { $distXf } elseif (Test-Path -LiteralPath $buildXf -PathType Leaf) { $buildXf } else { '' }
    $efParent = Split-Path -Parent $ExpertFile
    if (-not $efParent) { $efParent = $Root }
    New-Item -ItemType Directory -Force $efParent | Out-Null
    $efFree = Get-DriveFree $efParent
    if (-not $xfExe) {
        Write-Host '  xf_expfile.exe not found; skipping expert file (the engine runs directly from the checkpoint).' -ForegroundColor Yellow
    } elseif ($exp1State -eq 'NONE' -and $efFree -ge 0 -and $efFree -lt $ExpNeedFree) {
        Write-Host ("  not enough free space for expert file ({0} free, needs {1}); skipping (the engine runs directly from the checkpoint)." -f (Format-Size $efFree), (Format-Size $ExpNeedFree)) -ForegroundColor Yellow
    } else {
        # xf_expfile reads the model folder from NC_CKPT only (it has no --ckpt option); selftest needs it too
        $env:NC_CKPT = (Resolve-Path -LiteralPath $ModelDir).Path
        Write-Host '  running xf_expfile selftest ...'
        & $xfExe selftest
        if ($LASTEXITCODE -ne 0) { throw "xf_expfile selftest failed (exit $LASTEXITCODE)" }
        Write-Host ("  {0} {1} (49.6 GB, resumable; ~8.5 min on NVMe with the check) ..." -f $(if ($exp1State -eq 'NONE') { 'building' } else { 'going on with' }), $ExpertFile)
        Set-Unchecked $ExpertFile $true
        & $xfExe build --out $ExpertFile
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            if (-not (Test-Path -LiteralPath $ExpertFile)) { Set-Unchecked $ExpertFile $false }      # it did not get as far as its file: still asked for, not given up by you
            throw "xf_expfile build exited with code $code (run install.ps1 again to resume)"
        }
        Write-Host '  verifying expert file checksums ...'
        & $xfExe verify --checksums --file $ExpertFile
        if ($LASTEXITCODE -ne 0) { throw "xf_expfile verify failed (exit $LASTEXITCODE): delete $ExpertFile and run install.ps1 -FastFiles to build it again" }
        Set-Unchecked $ExpertFile $false
        $expUsed = $ExpertFile
        Write-Host ("  [OK] {0} built and verified" -f $ExpertFile) -ForegroundColor Green
    }
}

# ---------------------------------------------------------------------------------------------- step 5: second expert file
Write-Host ''
Write-Host '=== Step 5: Second expert file (optional) ===' -ForegroundColor Cyan
Write-Log ('step 5: second expert file (first one: {0})' -f $(if ($expUsed) { 'in use' } else { 'not used' }))
$exp2Used = ''
$exp2State = Get-ExpertFile2State $ExpertFile2
# Check the processor again now that the engine binary of step 3 exists (its own CPU check is the authority).
$Skip2CpuNow = $false
if (-not $SkipExpertFile2 -and $exp2State -ne 'COMPLETE' -and -not $Exp2Explicit) {
    $cxSupport = Get-CompactKernelSupport @($distNc, $buildNc)
    $Skip2CpuNow = $cxSupport.State -eq 'no'
}
if ($SkipExpertFile2) {
    Write-Host "  not built ($Skip2Why)." -ForegroundColor DarkGray
    Show-LeftBuild $exp2State $ExpertFile2 '  '
} elseif ($Skip2CpuNow) {
    Write-Host ("  skipped: {0}. The engine uses compact records only with the AVX-512 CPU kernel, so it would never read" -f $cxSupport.Why) -ForegroundColor Yellow
    Write-Host '  this file (46.5 GB saved). Run install.ps1 again with -ExpertFile2 PATH to build it anyway, for example for another PC.' -ForegroundColor Yellow
} elseif ($exp2State -eq 'COMPLETE' -and -not ($expUsed -and $script:Unchecked -contains $ExpertFile2)) {
    Write-Host ("  [OK] {0} already complete" -f $ExpertFile2) -ForegroundColor Green
    $exp2Used = $ExpertFile2
} else {
    $xf2Exe = if (Test-Path -LiteralPath $distXf2 -PathType Leaf) { $distXf2 } elseif (Test-Path -LiteralPath $buildXf2 -PathType Leaf) { $buildXf2 } else { '' }
    $e2Parent = Split-Path -Parent $ExpertFile2
    if (-not $e2Parent) { $e2Parent = $Root }
    if (-not $expUsed) {
        Write-Host '  the first expert file is not available, and the second one is built from it: skipping (the engine runs without it).' -ForegroundColor Yellow
    } elseif (-not $xf2Exe) {
        Write-Host '  xf_expfile2.exe not found; skipping the second expert file (the engine runs without it, slower).' -ForegroundColor Yellow
    } elseif ($exp2State -eq 'OTHER') {
        Write-Host ("  {0} exists but is not a complete or resumable second expert file; skipping. Delete it and run install.ps1 -FastFiles to build it." -f $ExpertFile2) -ForegroundColor Yellow
    } else {
        New-Item -ItemType Directory -Force $e2Parent | Out-Null
        $e2Free = Get-DriveFree $e2Parent
        if ($exp2State -eq 'NONE' -and $e2Free -ge 0 -and $e2Free -lt $Exp2NeedFree) {
            Write-Host ("  not enough free space for the second expert file ({0} free, needs {1} while building); skipping (the engine runs without it, slower)." -f (Format-Size $e2Free), (Format-Size $Exp2NeedFree)) -ForegroundColor Yellow
        } else {
            # xf_expfile2 reads the model folder from NC_CKPT only (it checks the first file against the checkpoint)
            $env:NC_CKPT = (Resolve-Path -LiteralPath $ModelDir).Path
            $srcFull = (Resolve-Path -LiteralPath $expUsed).Path
            Write-Host '  running xf_expfile2 selftest ...'
            & $xf2Exe selftest
            if ($LASTEXITCODE -ne 0) { throw "xf_expfile2 selftest failed (exit $LASTEXITCODE)" }
            Write-Host ("  {0} {1} from {2} (46.5 GB, resumable) ..." -f $(if ($exp2State -eq 'NONE') { 'building' } else { 'going on with' }), $ExpertFile2, $srcFull)
            Set-Unchecked $ExpertFile2 $true
            # xf_expfile2 exit codes: 0 = complete, 3 = time budget reached, run again (resume until complete),
            # 4 = a difference was found or the file was refused, anything else = an error.
            $pass = 0
            while ($true) {
                $pass++
                & $xf2Exe build --out $ExpertFile2 --src $srcFull
                $code = $LASTEXITCODE
                if ($code -eq 0) { break }
                if (-not (Test-Path -LiteralPath $ExpertFile2)) { Set-Unchecked $ExpertFile2 $false }      # as for the first file
                if ($code -eq 3 -and $pass -lt 50) { continue }
                if ($code -eq 3) { throw "xf_expfile2 build is still not complete after $pass passes: run install.ps1 again to resume" }
                if ($code -eq 4) { throw "xf_expfile2 build refused $ExpertFile2 or found a difference (exit 4, see the lines above): delete $ExpertFile2 and run install.ps1 -FastFiles, or run with -SkipExpertFile2" }
                throw "xf_expfile2 build failed (exit $code, see the lines above); run install.ps1 again to resume, or run with -SkipExpertFile2"
            }
            Write-Host '  verifying every record of the second expert file against the first one ...'
            & $xf2Exe verify --file $ExpertFile2 --src $srcFull
            $code = $LASTEXITCODE
            if ($code -eq 3) { throw "xf_expfile2 verify: $ExpertFile2 is not complete (exit 3): run install.ps1 again to finish the build" }
            if ($code -eq 4) { throw "xf_expfile2 verify FAILED: $ExpertFile2 differs from the first expert file or was refused (exit 4, see the lines above). Do not use it: delete $ExpertFile2 and run install.ps1 -FastFiles, or run with -SkipExpertFile2" }
            if ($code -ne 0) { throw "xf_expfile2 verify failed (exit $code, see the lines above): delete $ExpertFile2 and run install.ps1 -FastFiles, or run with -SkipExpertFile2" }
            Set-Unchecked $ExpertFile2 $false
            $exp2Used = $ExpertFile2
            Write-Host ("  [OK] {0} built and verified" -f $ExpertFile2) -ForegroundColor Green
        }
    }
}

# ---------------------------------------------------------------------------------------------- step 6: save settings & launch
# A place that was chosen stays remembered when its file was not built (no room yet): the next run plans it there again.
$keep1 = $PSBoundParameters.ContainsKey('ExpertFile') -or ($saved -and $saved.ExpertFile)
$keep2 = $Exp2Explicit -or ($saved -and $saved.ExpertFile2)
$settingsObj = [ordered]@{
    ModelDir     = (Resolve-Path -LiteralPath $ModelDir).Path
    ExpertFile   = $(if ($expUsed) { (Resolve-Path -LiteralPath $expUsed).Path } elseif ($keep1) { $ExpertFile } else { '' })
    ExpertFile2  = $(if ($exp2Used) { (Resolve-Path -LiteralPath $exp2Used).Path } elseif ($keep2) { $ExpertFile2 } else { '' })
    SkipExpertFile2 = [bool]($SkipFromSaved -or $SkipAsked2)
    ExpertFile2NoUse = $cxSupport.State -eq 'no'      # start.ps1 then does not offer the second file
    BuildFastFiles = $false      # built, or skipped for a reason that was said: a later run without -FastFiles begins nothing
    ToolchainDir = $(if (Test-Path -LiteralPath $clangExe -PathType Leaf) { (Resolve-Path -LiteralPath $ToolchainDir).Path } else { '' })
}
($settingsObj | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8
Write-Log ('complete (second expert file: {0})' -f $(if ($exp2Used) { 'in use' } else { 'not used' }))
} catch {
    Write-Log "failed: $($_.Exception.Message)"
    Write-Host ''
    Write-Host 'The installation stopped (the reason is below). Run install.ps1 again with the same options to go on where it stopped; what is complete is kept.' -ForegroundColor Yellow
    Write-Host 'The log is logs\install.log. For a problem report: powershell -ExecutionPolicy Bypass -File .\tools\bugreport.ps1' -ForegroundColor Yellow
    throw
} finally {
    Set-KeepAwake $false
}

Write-Host ''
Write-Host 'Installation complete.' -ForegroundColor Green
Show-ExtraWeights
$exp1State = Get-ExpertFileState $ExpertFile; $exp2State = Get-ExpertFile2State $ExpertFile2
$want2 = $want2 -and $exp2State -ne 'COMPLETE'
$offer = Get-FastOffer
if ($offer) {
    Write-Host "Whenever you want: $offer. Your chats and the model stay as they are." -ForegroundColor Cyan
    Write-Host "  $FastCommand" -ForegroundColor Cyan
}
if ($engineRuns -and $FastWanted) { Write-Host 'ChonkStream is running from this folder: stop it (Ctrl+C in its window) and start it again, then it uses the new files.' -ForegroundColor Yellow }
if ($NoStart) {
    Write-Host 'Run .\start.bat (or .\start.ps1) whenever you want to chat.' -ForegroundColor Cyan
    exit 0
}

Write-Host 'Starting ChonkStream and opening the chat page...' -ForegroundColor Cyan
& (Join-Path $Root 'start.ps1') -ModelDir $settingsObj.ModelDir
exit $LASTEXITCODE
