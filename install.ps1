# install.ps1 - ChonkStream single-command installer (Windows PowerShell 5.1, no admin rights, no Python required).
#
# Chains every step from an empty checkout or prebuilt release zip to the open chat page, resumes where it stopped,
# verifies pinned SHA-256 digests for every downloaded file, and never downloads silently.
#
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano -SkipExpertFile -NoStart
#
# Options:
#   -ModelDir DIR        Where to store the 7 Mistral 5 Nano files (63.3 GB). Defaults to start.settings.json,
#                        $env:NC_CKPT, or .\models\nano.
#   -ToolchainDir DIR    Where to install llvm-mingw if building from source (default C:\nc-tc). Not downloaded
#                        when prebuilt dist\nc.exe is already present.
#   -ExpertFile PATH     Where to build data\experts.ncx (49.6 GB, optional; default .\data\experts.ncx).
#   -SkipExpertFile      Skip building the optional 49.6 GB expert file.
#   -NoStart             Finish after installation without launching start.ps1 / the browser.
#   -DryRun              Print the complete plan (URLs, sizes, SHA-256 digests, disk space, actions) without
#                        downloading or modifying anything.
#   -Yes                 Accept the upfront confirmation prompt non-interactively (after reviewing -DryRun).
#   -HfToken TOKEN       Optional Hugging Face access token (fallback: $env:HF_TOKEN). Only sent to huggingface.co
#                        if provided; not required for the public checkpoint.
[CmdletBinding()]
param(
    [string]$ModelDir = '',
    [string]$ToolchainDir = '',
    [string]$ExpertFile = '',
    [switch]$SkipExpertFile,
    [switch]$NoStart,
    [switch]$DryRun,
    [switch]$Yes,
    [string]$HfToken = ''
)
$ErrorActionPreference = 'Stop'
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
        foreach ($p in $j.verified.PSObject.Properties) { $map[$p.Name] = $p.Value }
    }
    return $map
}
function Save-State([hashtable]$Verified) {
    $obj = [ordered]@{ revision = $HfRev; verified = $Verified }
    ($obj | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $StateFile -Encoding UTF8
}

function Test-ExpertFileComplete([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        $len = (Get-Item -LiteralPath $Path).Length
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $h = New-Object byte[] 4096
            if ($fs.Read($h, 0, 4096) -lt 4096) { return $false }
            if ([Text.Encoding]::ASCII.GetString($h, 0, 8) -ne 'NCEXPREC') { return $false }
            if ([BitConverter]::ToUInt32($h, 8) -ne 1) { return $false }
            if ([Text.Encoding]::ASCII.GetString($h, 24, 4) -ne 'COMP') { return $false }
            if ([BitConverter]::ToUInt64($h, 128) -ne [uint64]$len) { return $false }
            return $true
        } finally { $fs.Dispose() }
    } catch { return $false }
}

function Test-NvrtcIn([string]$Dir) {
    foreach ($d in $NvrtcDlls) { if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($Dir, $d)) -PathType Leaf)) { return $false } }
    return $true
}

function Get-DriveFree([string]$Path) {
    try {
        $full = [IO.Path]::GetFullPath($Path)
        $di = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($full))
        if (-not $di.IsReady) { return -1.0 }
        return [double]$di.AvailableFreeSpace
    } catch { return -1.0 }
}

function Invoke-ResumableDownload([string]$Url, [string]$PartPath, [long]$ExpectedBytes, [string]$BearerHost = '', [string]$BearerToken = '') {
    $maxTries = 6
    for ($try = 1; $try -le $maxTries; $try++) {
        $have = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
        if ($have -eq $ExpectedBytes) { return }
        if ($have -gt $ExpectedBytes) { Remove-Item -LiteralPath $PartPath -Force; $have = [long]0 }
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
            Write-Host ''
            $r = $_.Exception.Response
            if ($r -and [int]$r.StatusCode -eq 416 -and (Test-Path -LiteralPath $PartPath) -and (Get-Item -LiteralPath $PartPath).Length -eq $ExpectedBytes) { return }
            if ($r -and ([int]$r.StatusCode -eq 401 -or [int]$r.StatusCode -eq 403)) {
                throw "HTTP $([int]$r.StatusCode) accessing $Url. If the repository requires authentication, pass -HfToken or set `$env:HF_TOKEN."
            }
            if ($try -eq $maxTries) { throw }
            Write-Host ("    interrupted (attempt {0}/{1}): {2}; resuming in {3} s..." -f $try, $maxTries, $_.Exception.Message, (2 * $try)) -ForegroundColor Yellow
            Start-Sleep -Seconds (2 * $try)
        } catch {
            Write-Host ''
            if ($try -eq $maxTries) { throw }
            Write-Host ("    interrupted (attempt {0}/{1}): {2}; resuming in {3} s..." -f $try, $maxTries, $_.Exception.Message, (2 * $try)) -ForegroundColor Yellow
            Start-Sleep -Seconds (2 * $try)
        }
    }
    throw "download of $Url did not reach expected size ($ExpectedBytes bytes)"
}

# ---------------------------------------------------------------------------------------------- resolve folders
$saved = Read-JsonFile $SettingsFile
$ModelDir     = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT, (Join-Path $Root 'models\nano'))
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$ExpertFile   = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $(if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $env:NC_EXPFILE }), (Join-Path $Root 'data\experts.ncx'))
if (-not $HfToken -and $env:HF_TOKEN) { $HfToken = $env:HF_TOKEN }

# ---------------------------------------------------------------------------------------------- inspect current state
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
$expDone     = Test-ExpertFileComplete $ExpertFile
$needBuildXf = $hasSrc -and (-not $SkipExpertFile) -and (-not $expDone) -and (-not $haveXf)
$needCompiler = ($needBuildNc -or $needBuildXf) -and (-not (Test-Path -LiteralPath $clangExe -PathType Leaf))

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
            $st = 'VERIFY SHA-256'; $rem = 0
        } else {
            $st = 'RE-DOWNLOAD (size mismatch)'; $rem = [double]$mf.Size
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

$totalDownloadBytes = $modelDownloadBytes + $(if ($needNvrtcDownload) { [double]$NvrtcSize } else { 0 }) + $(if ($needCompiler) { [double]$LlvmSize } else { 0 })

# ---------------------------------------------------------------------------------------------- display plan
Write-Host ''
Write-Host 'ChonkStream Installer' -ForegroundColor Cyan
Write-Host ('  Mode         : {0}' -f $(if ($DryRun) { 'DRY RUN (no downloads, no writes)' } else { 'install / resume' }))
Write-Host ('  Project root : {0}' -f $Root)
Write-Host ('  Model folder : {0}' -f $ModelDir)
Write-Host ('  Expert file  : {0}{1}' -f $ExpertFile, $(if ($SkipExpertFile) { ' (skipped by -SkipExpertFile)' } elseif ($expDone) { ' (already complete)' } else { ' (49.6 GB, optional)' }))
if ($needBuildNc -or $needBuildXf) {
    Write-Host ('  Toolchain    : {0}' -f $ToolchainDir)
} else {
    Write-Host '  Engine       : prebuilt dist\nc.exe found (no compiler needed)' -ForegroundColor Green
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
if ($haveNc -and -not $needBuildXf) {
    Write-Host ("     - Prebuilt {0} already present [OK]" -f $distNc) -ForegroundColor Green
} elseif (-not $needBuildNc -and -not $needBuildXf) {
    Write-Host ("     - {0} already built; will copy to dist\ [COPY]" -f $buildNc)
} else {
    if (-not $needBuildNc) { Write-Host '     - nc.exe already present; only xf_expfile.exe (expert-file builder) is built' }
    if (-not $hasSrc) {
        Write-Host '     - ERROR: neither dist\nc.exe nor build.ps1 found in this folder.' -ForegroundColor Red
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

Write-Host '  4. Expert file (data\experts.ncx, optional, ~5 min, 49.6 GB; needs ~110 GB free while building)'
if ($SkipExpertFile) {
    Write-Host '     - Skipped (-SkipExpertFile).' -ForegroundColor DarkGray
} elseif ($expDone) {
    Write-Host ("     - Already complete: {0} [OK]" -f $ExpertFile) -ForegroundColor Green
} elseif (-not $haveXf -and -not $needBuildXf) {
    Write-Host '     - xf_expfile.exe not found and no source to build it: skipped (the engine runs from the checkpoint).' -ForegroundColor Yellow
} else {
    $efFree = Get-DriveFree ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($ExpertFile)))
    if ($efFree -ge 0 -and $efFree -lt $ExpNeedFree) {
        Write-Host ("     - Insufficient free space ({0} free, needs {1}): will skip and run from checkpoint shards instead." -f (Format-Size $efFree), (Format-Size $ExpNeedFree)) -ForegroundColor Yellow
    } else {
        Write-Host ("     - Build {0} (resumable) and verify checksums." -f $ExpertFile)
    }
}
Write-Host ''

Write-Host '  5. Start ChonkStream'
if ($NoStart) {
    Write-Host '     - Save start.settings.json and exit (-NoStart).' -ForegroundColor DarkGray
} else {
    Write-Host '     - Save start.settings.json, launch start.ps1, and open http://127.0.0.1:8080/ in your browser.'
}
Write-Host ''
Write-Host ("Total remaining download: {0}" -f (Format-Size $totalDownloadBytes)) -ForegroundColor Cyan

# Disk space sanity check for remaining downloads
$mdFree = Get-DriveFree $ModelDir
$mdRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($ModelDir))
if ($modelDownloadBytes -gt 0) {
    if ($mdFree -lt 0) {
        Write-Host ("Drive {0} is not mounted or not ready (check -ModelDir before running without -DryRun)." -f $mdRoot) -ForegroundColor Yellow
    } else {
        $okSpace = $mdFree -ge ($modelDownloadBytes + 1e9)
        Write-Host ("Free space on {0}: {1} ({2})" -f $mdRoot, (Format-Size $mdFree), $(if ($okSpace) { 'OK for model download' } else { 'WARNING: may not fit remaining model files' })) -ForegroundColor $(if ($okSpace) { 'Green' } else { 'Yellow' })
    }
}

if ($DryRun) {
    Write-Host ''
    Write-Host 'Dry run complete. Nothing was downloaded or modified.' -ForegroundColor Green
    exit 0
}
if ($modelDownloadBytes -gt 0 -and $mdFree -ge 0 -and $mdFree -lt ($modelDownloadBytes + 1e9)) {
    throw ("Not enough free space on {0} for the remaining model files: {1} free, {2} needed (plus 1 GB margin). Free some space or choose another -ModelDir." -f $mdRoot, (Format-Size $mdFree), (Format-Size $modelDownloadBytes))
}

# ---------------------------------------------------------------------------------------------- hardware pre-check
$docScript = Join-Path $Root 'doctor.ps1'
if (Test-Path -LiteralPath $docScript -PathType Leaf) {
    Write-Host ''
    Write-Host 'Checking hardware (GPU, CPU, RAM)...' -ForegroundColor Cyan
    & $docScript -ModelDir $ModelDir -ToolchainDir $ToolchainDir -ExpertFile $ExpertFile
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
        exit 0
    }
}

# ---------------------------------------------------------------------------------------------- step 1: model files
Write-Host ''
Write-Host '=== Step 1: Model files ===' -ForegroundColor Cyan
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
            Write-Host ' MISMATCH (will re-download)' -ForegroundColor Yellow
            Remove-Item -LiteralPath $dst -Force
        } else {
            Remove-Item -LiteralPath $dst -Force
        }
    }
    $url = "$HfBase/$($mf.Name)"
    Write-Host ("  downloading {0} ({1}) ..." -f $mf.Name, (Format-Size $mf.Size))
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
}

# ---------------------------------------------------------------------------------------------- step 2: NVRTC DLLs
Write-Host ''
Write-Host '=== Step 2: NVIDIA NVRTC DLLs ===' -ForegroundColor Cyan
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
if (-not $needBuildNc -and -not $needBuildXf) {
    if (-not $haveNc) {
        Copy-Item -LiteralPath $buildNc -Destination $distNc -Force
        Write-Host ("  copied {0} to {1}" -f $buildNc, $distNc) -ForegroundColor Green
    }
    Write-Host ("  [OK] {0} ready" -f $distNc) -ForegroundColor Green
} else {
    if (-not $hasSrc) { throw "neither $distNc nor build.ps1 exists in $Root" }
    if ($needCompiler) {
        New-Item -ItemType Directory -Force $ToolchainDir | Out-Null
        $zipPart = Join-Path $ToolchainDir "$LlvmName.zip.part"
        Write-Host ("  downloading {0}.zip ({1}) ..." -f $LlvmName, (Format-Size $LlvmSize))
        Invoke-ResumableDownload -Url $LlvmUrl -PartPath $zipPart -ExpectedBytes $LlvmSize
        Write-Host '  verifying SHA-256 of llvm-mingw ...' -NoNewline
        $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPart).Hash.ToLowerInvariant()
        if ($h -ne $LlvmSha256) {
            Remove-Item -LiteralPath $zipPart -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for $LlvmName.zip: expected $LlvmSha256, got $h"
        }
        Write-Host ' OK' -ForegroundColor Green
        Write-Host ("  extracting into {0} ..." -f $ToolchainDir)
        $zipFile = Join-Path $ToolchainDir "$LlvmName.zip"
        Move-Item -LiteralPath $zipPart -Destination $zipFile -Force
        tar -xf $zipFile -C $ToolchainDir
        if ($LASTEXITCODE -ne 0) { throw 'tar extraction of llvm-mingw failed' }
        $unpacked = Join-Path $ToolchainDir $LlvmName
        $destLlvm = Join-Path $ToolchainDir 'llvm-mingw'
        if (Test-Path -LiteralPath $destLlvm) { Remove-Item -Recurse -Force $destLlvm }
        Rename-Item -LiteralPath $unpacked -NewName 'llvm-mingw'
        Remove-Item -LiteralPath $zipFile -Force
    }
    # Put NVRTC DLLs into $ToolchainDir\nvrtc so env.ps1 / build.ps1 / make_dist.ps1 also find them without Python
    $tcNvrtcOut = Join-Path $ToolchainDir 'nvrtc'
    New-Item -ItemType Directory -Force $tcNvrtcOut | Out-Null
    foreach ($d in $NvrtcDlls) { Copy-Item -LiteralPath (Join-Path $DistDir $d) -Destination $tcNvrtcOut -Force }

    $targets = @()
    if ($needBuildNc) { $targets += 'nc' }
    if ($needBuildXf) { $targets += 'xf_expfile' }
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

# ---------------------------------------------------------------------------------------------- step 4: expert file
Write-Host ''
Write-Host '=== Step 4: Expert file (optional) ===' -ForegroundColor Cyan
$expUsed = ''
if ($SkipExpertFile) {
    Write-Host '  skipped (-SkipExpertFile).' -ForegroundColor DarkGray
} elseif ($expDone) {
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
    } elseif ($efFree -ge 0 -and $efFree -lt $ExpNeedFree) {
        Write-Host ("  not enough free space for expert file ({0} free, needs {1}); skipping (the engine runs directly from the checkpoint)." -f (Format-Size $efFree), (Format-Size $ExpNeedFree)) -ForegroundColor Yellow
    } else {
        # xf_expfile reads the model folder from NC_CKPT only (it has no --ckpt option); selftest needs it too
        $env:NC_CKPT = (Resolve-Path -LiteralPath $ModelDir).Path
        Write-Host '  running xf_expfile selftest ...'
        & $xfExe selftest
        if ($LASTEXITCODE -ne 0) { throw "xf_expfile selftest failed (exit $LASTEXITCODE)" }
        Write-Host ("  building {0} (49.6 GB, resumable; ~5 min on NVMe) ..." -f $ExpertFile)
        & $xfExe build --out $ExpertFile
        if ($LASTEXITCODE -ne 0) {
            throw "xf_expfile build exited with code $LASTEXITCODE (run install.ps1 again to resume)"
        }
        Write-Host '  verifying expert file checksums ...'
        & $xfExe verify --checksums --file $ExpertFile
        if ($LASTEXITCODE -ne 0) { throw "xf_expfile verify failed (exit $LASTEXITCODE)" }
        $expUsed = $ExpertFile
        Write-Host ("  [OK] {0} built and verified" -f $ExpertFile) -ForegroundColor Green
    }
}

# ---------------------------------------------------------------------------------------------- step 5: save settings & launch
$settingsObj = [ordered]@{
    ModelDir     = (Resolve-Path -LiteralPath $ModelDir).Path
    ExpertFile   = $(if ($expUsed) { (Resolve-Path -LiteralPath $expUsed).Path } else { '' })
    ToolchainDir = $(if (Test-Path -LiteralPath $clangExe -PathType Leaf) { (Resolve-Path -LiteralPath $ToolchainDir).Path } else { '' })
}
($settingsObj | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8

Write-Host ''
Write-Host 'Installation complete.' -ForegroundColor Green
if ($NoStart) {
    Write-Host 'Run .\start.bat (or .\start.ps1) whenever you want to chat.' -ForegroundColor Cyan
    exit 0
}

Write-Host 'Starting ChonkStream and opening the chat page...' -ForegroundColor Cyan
& (Join-Path $Root 'start.ps1') -ModelDir $settingsObj.ModelDir
exit $LASTEXITCODE
