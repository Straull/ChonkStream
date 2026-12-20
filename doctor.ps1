# doctor.ps1 - ChonkStream: tells you whether this PC can run Mistral 5 Nano with ChonkStream (nc.exe) and what to do
# next. It changes NOTHING on the machine: it only reads system information, file sizes and the first 4 KB of the expert
# file.
#
#   powershell -ExecutionPolicy Bypass -File .\doctor.ps1
#   powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -ModelDir D:\models\nano -ToolchainDir C:\nc-tc
#
# Paths not given are taken from start.settings.json (written by start.ps1), then from the environment variables
# NC_CKPT / NC_EXPFILE / NC_TC, then from the default places of the project. Every line is OK, WARNING or MISSING,
# with the reason and the fix. The last line is the single command to run next.
# -Quick: only the checks start.ps1 needs before a start, and only the lines that are not OK (used by start.ps1).
param(
    [string]$ModelDir = '',
    [string]$ExpertFile = '',
    [string]$ToolchainDir = '',
    [string]$EnginePath = '',
    [switch]$Quick
)

# ---------------------------------------------------------------------------------------------- locations
$Root = $PSScriptRoot                                     # the repository root (this script lives there)
$SettingsFile = Join-Path $Root 'start.settings.json'
$Install = 'docs\INSTALL.md'

# The checkpoint as released (file name -> size in bytes). The engine reads the shard list from the folder itself;
# these sizes are those of the release this engine was developed and tested with.
$CkptFiles = [ordered]@{
    'consolidated-00001-of-00004.safetensors' = 19998636842
    'consolidated-00002-of-00004.safetensors' = 19978548978
    'consolidated-00003-of-00004.safetensors' = 19998712196
    'consolidated-00004-of-00004.safetensors' = 3314684526
    'consolidated.safetensors.index.json'     = 5169469
    'params.json'                             = 3908
    'tekken.json'                             = 33528416
}
$CkptBytes = [double]0; foreach ($v in $CkptFiles.Values) { $CkptBytes += $v }
$ExpBytes = [double]49628053504                           # docs/EXPFILE.md: 1 MiB head + 14,848 records of 3,342,336 bytes
$ExpBuildFree = $ExpBytes + 60e9                          # the builder refuses to start with less free space
$ToolchainBytes = [double]1.0e9                           # llvm-mingw + Python environment, about 0.95 GB unpacked
$BuildBytes = [double]0.3e9                               # build\ objects and programs (estimate)

$ErrorActionPreference = 'Continue'
$results = New-Object System.Collections.Generic.List[object]
function Add-Check([string]$Status, [string]$Item, [string]$Detail, [string]$Fix = '', [int]$Step = 0) {
    $results.Add([pscustomobject]@{ Status = $Status; Item = $Item; Detail = $Detail; Fix = $Fix; Step = $Step })
}
function Format-GB([double]$b) { return ('{0:N1} GB' -f ($b / 1e9)) }

# ---------------------------------------------------------------------------------------------- settings (read only)
$saved = $null
if (Test-Path -LiteralPath $SettingsFile) {
    try { $saved = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $saved = $null }
}
function Select-First([string[]]$Values) { foreach ($v in $Values) { if ($v) { return $v } }; return '' }
$ModelDir = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT)
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$expFromEnv = ''
if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $expFromEnv = $env:NC_EXPFILE }
$ExpertFile = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $expFromEnv, (Join-Path $Root 'data\experts.ncx'))

# ---------------------------------------------------------------------------------------------- Windows
if (-not $Quick) {
    try {
        $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
        $build = [int]$os.BuildNumber
        if ($build -ge 22000) { Add-Check 'OK' 'Windows' "$($os.Caption) (build $build)" }
        elseif ($build -ge 19041) { Add-Check 'WARNING' 'Windows' "$($os.Caption) (build $build): Windows 10 has never been tried" 'It may work; Windows 11 is the tested system.' }
        else { Add-Check 'MISSING' 'Windows' "$($os.Caption) (build $build) is too old" 'Windows 11 (64-bit) is required.' }
    } catch { Add-Check 'WARNING' 'Windows' 'cannot read the Windows version' }
}

# ---------------------------------------------------------------------------------------------- GPU
$smi = $null
$c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($c) { $smi = $c.Source } elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
$gpu = $null
if ($smi) {
    $out = & $smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $out) {
        $f = (@($out)[0] -split ',') | ForEach-Object { $_.Trim() }
        $gpu = [pscustomobject]@{ Name = $f[0]; TotalMiB = [double]$f[1]; UsedMiB = [double]$f[2]; FreeMiB = [double]$f[3]; Driver = $f[4]; Count = @($out).Count }
    }
}
if (-not $gpu) {
    $vc = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'NVIDIA' })
    if ($vc.Count -gt 0) {
        Add-Check 'WARNING' 'NVIDIA GPU' "$($vc[0].Name), driver $($vc[0].DriverVersion); nvidia-smi did not answer, so the VRAM cannot be read" 'Install the current NVIDIA driver from nvidia.com (it provides nvidia-smi), then run the doctor again.' 1
    } else {
        Add-Check 'MISSING' 'NVIDIA GPU' 'no NVIDIA graphics card found' 'ChonkStream needs an NVIDIA GPU with 16 GB of VRAM and its driver.' 0
    }
} else {
    $tot = $gpu.TotalMiB / 1024
    $line = '{0}, {1:N1} GB VRAM' -f $gpu.Name, $tot
    if ($gpu.Count -gt 1) { $line += " (first of $($gpu.Count) GPUs: the engine uses GPU 0)" }
    if ($tot -ge 15) { Add-Check 'OK' 'NVIDIA GPU' $line }
    elseif ($tot -ge 12) { Add-Check 'WARNING' 'NVIDIA GPU' "$line; only 16 GB cards were tried" 'It will probably fail with "GPU out of memory"; 16 GB is the tested size.' }
    else { Add-Check 'MISSING' 'NVIDIA GPU' "$line; less than 12 GB" 'ChonkStream needs a GPU with 16 GB of VRAM.' 0 }
    $usedGB = $gpu.UsedMiB / 1024
    if ($usedGB -gt 2.5) {
        Add-Check 'WARNING' 'VRAM in use now' ('{0:N1} GB used by other programs, {1:N1} GB free' -f $usedGB, ($gpu.FreeMiB / 1024)) 'Close games, video editors, other AI tools and browser tabs with heavy graphics before starting: the engine sizes its expert cache from the VRAM free at start-up.'
    } elseif (-not $Quick) { Add-Check 'OK' 'VRAM in use now' ('{0:N1} GB used, {1:N1} GB free' -f $usedGB, ($gpu.FreeMiB / 1024)) }
    if (-not $Quick) {
        $dv = 0.0; [void][double]::TryParse($gpu.Driver, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$dv)
        if ($dv -ge 576) { Add-Check 'OK' 'NVIDIA driver' $gpu.Driver }
        else { Add-Check 'WARNING' 'NVIDIA driver' "$($gpu.Driver) may be too old for the NVRTC 12.9 kernel compiler" 'Update the driver (version 576 or newer supports CUDA 12.9) from nvidia.com.' }
    }
}

# ---------------------------------------------------------------------------------------------- CPU
$cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
$cpuName = if ($cpu) { $cpu.Name.Trim() } else { 'unknown CPU' }
$avx512 = $null
try {
    if (-not ('NcDoctor.Cpu' -as [type])) {
        Add-Type -Namespace NcDoctor -Name Cpu -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint f);' -ErrorAction Stop
    }
    $avx512 = [NcDoctor.Cpu]::IsProcessorFeaturePresent(41)      # PF_AVX512F_INSTRUCTIONS_AVAILABLE
} catch { $avx512 = $null }
$cores = if ($cpu) { "$($cpu.NumberOfCores) cores" } else { '' }
if ($avx512 -eq $false) {
    Add-Check 'MISSING' 'CPU' "$cpuName ($cores): no AVX-512" 'The CPU expert kernel needs AVX-512 (F, BW, VL, VBMI, VNNI): AMD Zen 4 / Zen 5, or Intel Xeon / 11th-gen mobile with AVX-512. This PC cannot run ChonkStream as it is.' 0
} else {
    $zen5 = $cpuName -match 'Ryzen.*\b9\d{3}|Ryzen AI|EPYC.*9\d{2}5'
    $avxTxt = if ($avx512) { 'AVX-512 present' } else { 'AVX-512 not checked' }
    if ($zen5) { Add-Check 'OK' 'CPU' "$cpuName ($cores, $avxTxt)" }
    elseif (-not $Quick) {
        Add-Check 'WARNING' 'CPU' "$cpuName ($cores, $avxTxt); the default build targets AMD Zen 5" 'Before building, run  $env:NC_MARCH = ''native''  in the same PowerShell (untested on other CPUs). A Zen 5 build may not run on another CPU.' 4
    }
}

# ---------------------------------------------------------------------------------------------- RAM
$cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
$osm = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
if ($cs -and $osm) {
    $totGB = $cs.TotalPhysicalMemory / 1GB
    $freeGB = $osm.FreePhysicalMemory * 1KB / 1GB
    if ($totGB -ge 30) { if (-not $Quick) { Add-Check 'OK' 'RAM' ('{0:N1} GB' -f $totGB) } }
    elseif ($totGB -ge 15) { Add-Check 'WARNING' 'RAM' ('{0:N1} GB; only 32 GB machines were tried' -f $totGB) 'It should run, slower: fewer experts fit in RAM. Start with a smaller -RamGB if loading fails.' }
    else { Add-Check 'MISSING' 'RAM' ('{0:N1} GB is not enough' -f $totGB) 'ChonkStream needs 32 GB of RAM (16 GB at the very least, untested).' 0 }
    if ($freeGB -lt 8) {
        Add-Check 'WARNING' 'RAM free now' ('{0:N1} GB free' -f $freeGB) 'Close large programs (browsers with many tabs, games, virtual machines): the engine takes the free RAM minus 3 GB at start-up, and less RAM means lower speed.'
    } elseif (-not $Quick) { Add-Check 'OK' 'RAM free now' ('{0:N1} GB free (the engine will use about {1:N0} GB of it)' -f $freeGB, [math]::Max(0, $freeGB - 3)) }
}

# ---------------------------------------------------------------------------------------------- programs using the GPU / RAM now
$running = @(Get-Process -Name nc -ErrorAction SilentlyContinue)
if ($running.Count -gt 0) {
    Add-Check 'WARNING' 'Engine already running' ("nc.exe is running (process {0})" -f (($running | ForEach-Object { $_.Id }) -join ', ')) 'Two engines do not fit in memory. Use the running one (its window says the address) or stop it with Ctrl+C in its window.'
}
$big = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.WorkingSet64 -gt 2GB -and $_.ProcessName -ne 'nc' -and $_.ProcessName -ne 'Memory Compression' } | Sort-Object WorkingSet64 -Descending | Select-Object -First 3)
if ($big.Count -gt 0) {
    $names = ($big | ForEach-Object { '{0} ({1:N1} GB)' -f $_.ProcessName, ($_.WorkingSet64 / 1GB) }) -join ', '
    Add-Check 'WARNING' 'Large programs running' $names 'Close what you do not need while chatting: the RAM they hold is RAM the engine cannot use for experts.'
}

# ---------------------------------------------------------------------------------------------- disks
function Get-DriveInfo([string]$Path) {
    try {
        $full = [IO.Path]::GetFullPath($Path)
        $d = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($full))
        return $d
    } catch { return $null }
}
function Get-MediaType([string]$Letter) {
    try {
        $p = Get-Partition -DriveLetter $Letter -ErrorAction Stop | Select-Object -First 1
        $pd = Get-PhysicalDisk -ErrorAction Stop | Where-Object { $_.DeviceId -eq [string]$p.DiskNumber } | Select-Object -First 1
        if ($pd) { return [pscustomobject]@{ Media = [string]$pd.MediaType; Bus = [string]$pd.BusType; Name = $pd.FriendlyName } }
    } catch {}
    return $null
}
$sysLetter = $env:SystemDrive.TrimEnd(':')
if (-not $Quick) {
    $m = Get-MediaType $sysLetter
    if ($m -and $m.Media -eq 'HDD') { Add-Check 'WARNING' 'System drive' "$($env:SystemDrive) is a rotating disk ($($m.Name))" 'Windows itself will be slow to page; keep the model and the expert file on an NVMe SSD.' }
    elseif ($m) { Add-Check 'OK' 'System drive' "$($env:SystemDrive) $($m.Media) $($m.Bus) ($($m.Name))" }
}

# ---------------------------------------------------------------------------------------------- model folder
$ckptOk = $false
$ckptMissingBytes = $CkptBytes
if (-not $ModelDir) {
    Add-Check 'MISSING' 'Model files' 'no model folder given (start.ps1 asks for it once and remembers it)' 'Download the model files (63 GB) into one folder.' 2
} elseif (-not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    Add-Check 'MISSING' 'Model files' "folder not found: $ModelDir" 'Check the path, or download the model files into that folder.' 2
} else {
    $bad = @(); $warn = @(); $have = [double]0
    foreach ($k in $CkptFiles.Keys) {
        $p = Join-Path $ModelDir $k
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $bad += "$k is missing"; continue }
        $len = (Get-Item -LiteralPath $p).Length
        $have += [math]::Min($len, $CkptFiles[$k])
        if ($len -lt $CkptFiles[$k]) { $bad += ('{0} is incomplete ({1} of {2} bytes)' -f $k, $len, $CkptFiles[$k]) }
        elseif ($len -ne $CkptFiles[$k]) { $warn += ('{0} has {1} bytes, the tested release {2}' -f $k, $len, $CkptFiles[$k]) }
    }
    $ckptMissingBytes = $CkptBytes - $have
    if ($bad.Count -gt 0) {
        Add-Check 'MISSING' 'Model files' ("$ModelDir : " + ($bad -join '; ')) 'Download the missing or incomplete files again (same names, same folder).' 2
    } elseif ($warn.Count -gt 0) {
        Add-Check 'WARNING' 'Model files' ("$ModelDir : " + ($warn -join '; ')) 'A different release of the model: the engine checks the files when it loads them and stops with a clear message if they do not fit.'
        $ckptOk = $true
    } else {
        $md = Get-DriveInfo $ModelDir
        $mt = if ($md) { Get-MediaType $md.Name.Substring(0, 1) } else { $null }
        if ($mt -and $mt.Media -eq 'HDD') {
            Add-Check 'WARNING' 'Model files' "all 7 files present, but on a rotating disk ($($mt.Name))" 'Move the folder to an NVMe SSD: experts are read from it during generation.'
        } elseif (-not $Quick) { Add-Check 'OK' 'Model files' "all 7 files present with the expected sizes ($(Format-GB $CkptBytes)) in $ModelDir" }
        $ckptOk = $true
    }
}

# ---------------------------------------------------------------------------------------------- derived expert file
$expOk = $false
$expPresentBytes = [double]0
if (-not (Test-Path -LiteralPath $ExpertFile -PathType Leaf)) {
    Add-Check 'WARNING' 'Expert file' "not built yet ($ExpertFile)" 'Optional but recommended: about 6 % faster with plenty of RAM, 16 % with little. Build it once (49.6 GB, a few minutes).' 5
} else {
    $len = (Get-Item -LiteralPath $ExpertFile).Length
    $expPresentBytes = $len
    $why = ''
    try {
        $fs = New-Object IO.FileStream($ExpertFile, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $h = New-Object byte[] 4096
            $n = $fs.Read($h, 0, 4096)
            if ($n -lt 4096) { $why = 'shorter than its header' }
            elseif ([Text.Encoding]::ASCII.GetString($h, 0, 8) -ne 'NCEXPREC') { $why = 'not a ChonkStream expert file (wrong magic)' }
            elseif ([BitConverter]::ToUInt32($h, 8) -ne 1) { $why = "format version $([BitConverter]::ToUInt32($h, 8)), this engine reads version 1" }
            elseif ([Text.Encoding]::ASCII.GetString($h, 24, 4) -ne 'COMP') { $why = 'the build did not finish (run the build command again: it resumes)' }
            elseif ([BitConverter]::ToUInt64($h, 128) -ne [uint64]$len) { $why = ('the file has {0} bytes, its header says {1} (truncated copy?)' -f $len, [BitConverter]::ToUInt64($h, 128)) }
        } finally { $fs.Dispose() }
    } catch { $why = "cannot be read ($($_.Exception.Message))" }
    if ($why) { Add-Check 'MISSING' 'Expert file' "$ExpertFile : $why" 'Build it again (the build resumes an unfinished file; delete a foreign or damaged one first).' 5 }
    else {
        if (-not $Quick) { Add-Check 'OK' 'Expert file' "$ExpertFile (complete, $(Format-GB $len); the engine checks its identity and a few records at start-up)" }
        $expOk = $true
    }
}

# ---------------------------------------------------------------------------------------------- engine and toolchain
$engine = ''
foreach ($p in @($EnginePath, (Join-Path $Root 'dist\nc.exe'), (Join-Path $Root 'build\nc.exe'))) { if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) { $engine = $p; break } }
$clang = Join-Path $ToolchainDir 'llvm-mingw\bin\clang++.exe'
$tcPy = Join-Path $ToolchainDir 'venv\Scripts\python.exe'
$tcNvrtcDirect = Join-Path $ToolchainDir 'nvrtc\nvrtc64_120_0.dll'
$tcNvrtcVenv = Join-Path $ToolchainDir 'venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll'
$haveClang = Test-Path -LiteralPath $clang
$haveNvrtcTc = (Test-Path -LiteralPath $tcNvrtcDirect) -or (Test-Path -LiteralPath $tcNvrtcVenv)
if (-not $Quick) {
    if ($haveClang -and $haveNvrtcTc) {
        $tcDesc = if (Test-Path -LiteralPath $tcPy) { "$ToolchainDir (compiler, NVRTC, Python)" } else { "$ToolchainDir (compiler, NVRTC)" }
        Add-Check 'OK' 'Toolchain' $tcDesc
    }
    elseif ($engine) { Add-Check 'OK' 'Toolchain' "not needed (engine already present: $engine)" }
    else {
        $miss = @(); if (-not $haveClang) { $miss += 'compiler' }; if (-not $haveNvrtcTc) { $miss += 'NVRTC library' }
        Add-Check 'MISSING' 'Toolchain' ("{0} not found in {1}" -f ($miss -join ', '), $ToolchainDir) 'Run .\install.ps1, or set up the toolchain manually (tools\setup_toolchain.ps1).' 3
    }
    $py = $null
    foreach ($cand in @($tcPy)) { if (Test-Path -LiteralPath $cand) { $py = $cand } }
    if (-not $py -and (Get-Command py -ErrorAction SilentlyContinue)) { $py = 'py' }
    if ($py) { Add-Check 'OK' 'Python (optional: tests/benchmarks)' $py }
    else { Add-Check 'OK' 'Python (optional: tests/benchmarks)' 'not installed (not required to install or run ChonkStream)' }
}
if ($engine) {
    $dir = Split-Path $engine
    $dll = @(Get-ChildItem -LiteralPath $dir -Filter 'nvrtc64_*.dll' -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '\.alt\.' })
    if ($dll.Count -gt 0) { if (-not $Quick) { Add-Check 'OK' 'Engine' "$engine (with its NVRTC DLLs)" } }
    elseif ($haveNvrtcTc -or $env:NC_NVRTC) { if (-not $Quick) { Add-Check 'OK' 'Engine' "$engine (NVRTC from the toolchain)" } }
    else { Add-Check 'MISSING' 'Engine' "$engine has no NVRTC DLL next to it and no toolchain was found" 'Run .\install.ps1 (or tools\get_nvrtc.ps1 -OutDir dist) to fetch NVIDIA''s NVRTC DLLs.' 4 }
} elseif (-not $Quick) {
    Add-Check 'MISSING' 'Engine' 'not built yet (no dist\nc.exe or build\nc.exe)' 'Run .\install.ps1, or build it manually (start.ps1 also builds it if the toolchain is present).' 4
}

# ---------------------------------------------------------------------------------------------- free space
if (-not $Quick) {
    $need = @{}
    function Add-Need([string]$Path, [double]$Bytes, [string]$What) {
        if ($Bytes -le 0) { return }
        $d = Get-DriveInfo $Path
        if (-not $d) { return }
        $k = $d.Name
        if (-not $need.ContainsKey($k)) { $need[$k] = @{ Bytes = [double]0; What = @(); Free = [double]$d.AvailableFreeSpace } }
        $need[$k].Bytes += $Bytes; $need[$k].What += ('{0} {1}' -f $What, (Format-GB $Bytes))
    }
    $mdPath = if ($ModelDir) { $ModelDir } else { $Root }
    if (-not $ckptOk) { Add-Need $mdPath $ckptMissingBytes 'model files' }
    if (-not $expOk) { Add-Need $ExpertFile ($ExpBuildFree - $expPresentBytes) 'expert file (49.6 GB + the builder''s 60 GB margin)' }
    if (-not $haveClang -and -not $engine) { Add-Need $ToolchainDir $ToolchainBytes 'toolchain' }
    if (-not $engine) { Add-Need $Root $BuildBytes 'engine build' }
    if ($need.Count -eq 0) {
        Add-Check 'OK' 'Disk space' 'nothing large left to download or build'
    } else {
        foreach ($k in $need.Keys) {
            $n = $need[$k]
            $txt = '{0} {1} free, needs {2} for: {3}' -f $k, (Format-GB $n.Free), (Format-GB $n.Bytes), ($n.What -join ', ')
            if ($n.Free -ge $n.Bytes) { Add-Check 'OK' 'Disk space' $txt }
            else { Add-Check 'WARNING' 'Disk space' $txt 'Free some space on that drive, or choose folders on another NVMe drive.' }
        }
    }
}

# ---------------------------------------------------------------------------------------------- report
$colors = @{ 'OK' = 'Green'; 'WARNING' = 'Yellow'; 'MISSING' = 'Red' }
if (-not $Quick) { Write-Host ''; Write-Host 'ChonkStream doctor: can this PC run Mistral 5 Nano?' ; Write-Host '' }
foreach ($r in $results) {
    if ($Quick -and $r.Status -eq 'OK') { continue }
    Write-Host ('  {0,-8}' -f $r.Status) -ForegroundColor $colors[$r.Status] -NoNewline
    Write-Host (' {0}: {1}' -f $r.Item, $r.Detail)
    if ($r.Fix) {
        $s = if ($r.Step -gt 0) { " ($Install, step $($r.Step))" } else { '' }
        Write-Host ('           -> {0}{1}' -f $r.Fix, $s) -ForegroundColor DarkGray
    }
}
$blocking = @($results | Where-Object { $_.Status -eq 'MISSING' })
if ($Quick) { exit ($(if (@($blocking | Where-Object { $_.Step -eq 0 -or $_.Step -eq 2 }).Count -gt 0) { 2 } else { 0 })) }

Write-Host ''
$cannot = @($blocking | Where-Object { $_.Step -eq 0 })
$tcArg = if ($ToolchainDir) { $ToolchainDir } else { 'C:\nc-tc' }
if ($cannot.Count -gt 0) {
    Write-Host ('This PC cannot run ChonkStream: ' + (($cannot | ForEach-Object { $_.Item }) -join ', ') + '.') -ForegroundColor Red
    Write-Host 'Next step: none on this PC (see the MISSING lines above).'
    exit 2
}
$firstStep = 99
foreach ($r in $results) { if ($r.Status -eq 'MISSING' -and $r.Step -gt 0 -and $r.Step -lt $firstStep) { $firstStep = $r.Step } }
if ($firstStep -eq 99 -and -not $expOk -and $ckptOk) { $firstStep = 5 }
switch ($firstStep) {
    2 { $next = "powershell -ExecutionPolicy Bypass -File .\install.ps1 -DryRun      (single-command setup; $Install)" }
    3 { $next = "powershell -ExecutionPolicy Bypass -File .\install.ps1              (or tools\setup_toolchain.ps1 -Dir $tcArg)" }
    4 { $next = "powershell -ExecutionPolicy Bypass -File .\install.ps1              (or .\start.ps1)" }
    5 { $next = "powershell -ExecutionPolicy Bypass -File .\install.ps1              (builds data\experts.ncx; or run .\start.ps1 to skip it)" }
    default { $next = '.\start.ps1      (or double-click start.bat)' }
}
Write-Host "Next step: $next" -ForegroundColor Cyan
exit $(if ($blocking.Count -gt 0) { 1 } else { 0 })
