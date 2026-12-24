# tools\get_nvrtc.ps1 - Downloads NVIDIA's NVRTC wheel from PyPI (no Python required), verifies its pinned
# SHA-256 digest, and extracts nvrtc64_*.dll and nvrtc-builtins*.dll (plus NVIDIA's License.txt if present)
# into -OutDir.
#
#   powershell -ExecutionPolicy Bypass -File tools\get_nvrtc.ps1 -OutDir .\dist
#   powershell -ExecutionPolicy Bypass -File tools\get_nvrtc.ps1 -OutDir .\dist -DryRun
#
# Windows PowerShell 5.1, no administrator rights, no external dependencies.
# NVIDIA's NVRTC DLLs are proprietary (LicenseRef-NVIDIA-Proprietary) and are never redistributed by ChonkStream.
[CmdletBinding()]
param(
    [string]$OutDir = '',
    [string]$CacheDir = '',
    [switch]$DryRun,
    [switch]$Yes
)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$NvrtcVersion = '12.9.86'
$WheelName    = 'nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl'
$WheelUrl     = 'https://files.pythonhosted.org/packages/52/de/823919be3b9d0ccbf1f784035423c5f18f4267fb0123558d58b813c6ec86/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-win_amd64.whl'
$WheelBytes   = [long]76408187
$WheelSha256  = '72972ebdcf504d69462d3bcd67e7b81edd25d0fb85a2c46d3ea3517666636349'
$NeedDlls     = @('nvrtc64_120_0.dll', 'nvrtc-builtins64_129.dll')

$Root = Split-Path -Parent $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $Root 'dist' }
if (-not $CacheDir) { $CacheDir = $OutDir }
# full paths: the .NET calls below do not know the current folder of PowerShell (cd)
$OutDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir); $CacheDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($CacheDir)

function Test-NvrtcPresent([string]$Dir) {
    foreach ($d in $NeedDlls) {
        if (-not (Test-Path -LiteralPath ([IO.Path]::Combine($Dir, $d)) -PathType Leaf)) { return $false }
    }
    return $true
}

if (Test-NvrtcPresent $OutDir) {
    Write-Host ("NVRTC {0}: already present in {1}" -f $NvrtcVersion, $OutDir) -ForegroundColor Green
    exit 0
}

Write-Host ("NVIDIA NVRTC {0} (runtime CUDA kernel compiler; proprietary NVIDIA licence)" -f $NvrtcVersion)
Write-Host ("  Source : {0}" -f $WheelUrl)
Write-Host ("  Size   : {0:N1} MB ({1} bytes)" -f ($WheelBytes / 1e6), $WheelBytes)
Write-Host ("  SHA-256: {0}" -f $WheelSha256)
Write-Host ("  Target : {0} ({1})" -f $OutDir, ($NeedDlls -join ', '))

if ($DryRun) {
    Write-Host '  [DryRun] would download wheel, verify SHA-256, and extract the two NVRTC DLLs (no Python needed).' -ForegroundColor Cyan
    exit 0
}

if (-not $Yes) {
    $ans = Read-Host 'Download NVIDIA NVRTC wheel from PyPI under NVIDIA''s licence? [y/N]'
    if ($ans -notmatch '^(y|yes)$') {
        Write-Host 'Cancelled by user.' -ForegroundColor Yellow
        exit 1
    }
}

New-Item -ItemType Directory -Force $OutDir | Out-Null
New-Item -ItemType Directory -Force $CacheDir | Out-Null
$whlPart = Join-Path $CacheDir ($WheelName + '.part')

function Invoke-ResumableDownload([string]$Url, [string]$PartPath, [long]$ExpectedBytes) {
    # as in install.ps1: an attempt that brought new bytes starts the count again; it gives up after $maxTries in a row
    # without any (about half an hour), or at an answer that will not change
    $maxTries = 30
    $best = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
    for ($try = 1; $try -le $maxTries; $try++) {
        $why = 'the connection ended early'
        $have = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
        if ($have -eq $ExpectedBytes) { return }
        if ($have -gt $ExpectedBytes) { Remove-Item -LiteralPath $PartPath -Force; $have = [long]0 }
        try {
            $req = [Net.HttpWebRequest]::Create($Url)
            $req.Method = 'GET'
            $req.UserAgent = 'ChonkStream-Installer/1.0'
            $req.Timeout = 30000
            $req.ReadWriteTimeout = 60000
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
                            Write-Host ("`r  downloading {0:N1} / {1:N1} MB ({2,5:N1} %, {3:N1} MB/s)   " -f ($written / 1e6), ($ExpectedBytes / 1e6), $pct, $mbps) -NoNewline
                        }
                    }
                    Write-Host ''
                } finally { $outStream.Dispose() }
            } finally { $resp.Close() }
            $finalLen = (Get-Item -LiteralPath $PartPath).Length
            if ($finalLen -eq $ExpectedBytes) { return }
        } catch {
            Write-Host ''
            $why = $_.Exception.Message
            $r = if ($_.Exception -is [Net.WebException]) { $_.Exception.Response } else { $null }
            if ($r -and [int]$r.StatusCode -ge 400 -and [int]$r.StatusCode -lt 500 -and @(408, 416, 429) -notcontains [int]$r.StatusCode) { throw }
        }
        $now = if (Test-Path -LiteralPath $PartPath) { (Get-Item -LiteralPath $PartPath).Length } else { [long]0 }
        if ($now -gt $best) { $best = $now; $try = 1 }
        if ($try -eq $maxTries) { break }
        $pause = [int][math]::Min(60, 5 * [math]::Pow(2, $try - 1))
        Write-Host ("  download interrupted (attempt {0}/{1} without progress): {2}; resuming in {3} s..." -f $try, $maxTries, $why, $pause) -ForegroundColor Yellow
        Start-Sleep -Seconds $pause
    }
    throw "download of $Url stopped: $maxTries attempts in a row brought nothing (last: $why)"
}

Invoke-ResumableDownload -Url $WheelUrl -PartPath $whlPart -ExpectedBytes $WheelBytes

Write-Host '  verifying SHA-256 ...' -NoNewline
$gotHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $whlPart).Hash.ToLowerInvariant()
if ($gotHash -ne $WheelSha256) {
    Remove-Item -LiteralPath $whlPart -Force -ErrorAction SilentlyContinue
    throw "SHA-256 mismatch for $WheelName (expected $WheelSha256, got $gotHash)"
}
Write-Host ' OK' -ForegroundColor Green

Add-Type -AssemblyName System.IO.Compression.FileSystem
$extracted = @()
$zip = [System.IO.Compression.ZipFile]::OpenRead($whlPart)
try {
    foreach ($entry in $zip.Entries) {
        $name = [IO.Path]::GetFileName($entry.FullName)
        if (-not $name) { continue }
        $wantDll = ($entry.FullName -match '(^|/)nvrtc64_[^/]+\.dll$' -or $entry.FullName -match '(^|/)nvrtc-builtins[^/]+\.dll$') -and ($name -notmatch '\.alt\.')
        $wantLic = ($entry.FullName -match '\.dist-info/.*license' -or $name -ieq 'License.txt')
        if ($wantDll) {
            $dst = Join-Path $OutDir $name
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dst, $true)
            $extracted += $name
        } elseif ($wantLic) {
            $dst = Join-Path $OutDir 'NVIDIA-NVRTC-License.txt'
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dst, $true)
        }
    }
} finally {
    $zip.Dispose()
}
Remove-Item -LiteralPath $whlPart -Force -ErrorAction SilentlyContinue

if (-not (Test-NvrtcPresent $OutDir)) {
    throw "expected NVRTC DLLs ($($NeedDlls -join ', ')) were not found inside $WheelName"
}
Write-Host ("  extracted into {0}: {1}" -f $OutDir, ($extracted -join ', ')) -ForegroundColor Green
exit 0
