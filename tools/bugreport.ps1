# bugreport.ps1 - ChonkStream: gathers what a bug report needs into one folder (or one zip) on this PC.
# NOTHING is sent anywhere: the script only reads system information, file sizes, the first 4 KB of the expert files,
# the last lines of the engine logs and the remembered settings, and writes the report after you said yes.
#
#   powershell -ExecutionPolicy Bypass -File .\tools\bugreport.ps1            preview every file, then ask, then write
#   powershell -ExecutionPolicy Bypass -File .\tools\bugreport.ps1 -Zip       the same, as one .zip file
#   powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -Report             the same as the first line
#   Options: -OutDir DIR (default: bugreport-<date>-<time> next to start.ps1), -Yes (no question: for scripts),
#            -LogLines N (last N kept lines of each log, default 200), -NoDoctor, -NoPreview (with -Yes only),
#            -ModelDir / -ExpertFile / -ExpertFile2 / -ToolchainDir / -EnginePath (as for doctor.ps1), -Root DIR (advanced).
#
# What goes in (redaction by ALLOW-LIST: only what is listed here is ever copied):
#   versions.txt  engine identity line (nc help) and its CPU kernel, nc.exe size / date / SHA-256, source commit if this
#                 is a git checkout, Windows edition and build, GPU, driver, VRAM, CPU and its AVX2 / AVX-512 flags, RAM
#   doctor.txt    the full output of doctor.ps1
#   logs.txt      the last lines of logs\engine.log, relay.log and install.log and their .prev.log copies, keeping ONLY the
#                 engine's own status lines (engine:, tiers:, serve:, fatal:, warning:, ...); every other line is
#                 dropped and counted, so prompts, answers and conversation text never reach the report
#   settings.txt  the known keys of start.settings.json, and the revision of install.state.json
#   files.txt     sizes of the model files, header fields of the two expert files, the state of their hash lists
# Never copied: prompts, answers, session files (*.ses), usage.bin, API keys, tokens, the environment.
# In every copied line, folders are replaced by <root>, <model>, <data>, <toolchain>, <home>; the account name, the PC
# name, e-mail addresses, IP addresses other than 127.0.0.1, and anything that looks like a key or a token are replaced.
[CmdletBinding()]
param(
    [string]$OutDir = '',
    [switch]$Zip,
    [switch]$Yes,
    [switch]$NoPreview,
    [switch]$NoDoctor,
    [int]$LogLines = 200,
    [string]$ModelDir = '',
    [string]$ExpertFile = '',
    [string]$ExpertFile2 = '',
    [string]$ToolchainDir = '',
    [string]$EnginePath = '',
    [string]$Root = ''
)

$ErrorActionPreference = 'Continue'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
if (-not $Root) { $Root = Split-Path $PSScriptRoot }      # the repository root (this script lives in tools\)
$Root = [IO.Path]::GetFullPath($Root)
$SettingsFile = Join-Path $Root 'start.settings.json'
$StateFile = Join-Path $Root 'install.state.json'
$LogDir = Join-Path $Root 'logs'

# ---------------------------------------------------------------------------------------------- settings (read only)
$saved = $null
if (Test-Path -LiteralPath $SettingsFile) { try { $saved = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $saved = $null } }
function Select-First([string[]]$Values) { foreach ($v in $Values) { if ($v) { return $v } }; return '' }
$ModelDir = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT)
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$e1 = if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $env:NC_EXPFILE } else { '' }
$e2 = if ($env:NC_EXPFILE2 -and $env:NC_EXPFILE2 -ne 'off') { $env:NC_EXPFILE2 } else { '' }
$ExpertFile = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $e1, (Join-Path $Root 'data\experts.ncx'))
$ExpertFile2 = Select-First @($ExpertFile2, $(if ($saved) { $saved.ExpertFile2 }), $e2, (Join-Path $Root 'data\experts2.ncx'))
$engine = ''
foreach ($p in @($EnginePath, (Join-Path $Root 'dist\nc.exe'), (Join-Path $Root 'build\nc.exe'))) { if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) { $engine = $p; break } }

# ---------------------------------------------------------------------------------------------- redaction
# Folder names first (longest first, so that <model> wins over <home> for a model folder in the home folder), then
# names, then anything that looks like a secret.
$pathMap = New-Object System.Collections.Generic.List[object]
function Add-PathMap([string]$Path, [string]$Tag) {
    if (-not $Path) { return }
    try { $full = [IO.Path]::GetFullPath($Path).TrimEnd('\') } catch { return }
    if ($full.Length -lt 4) { return }                       # never replace a bare drive such as C:\
    $pathMap.Add([pscustomobject]@{ Path = $full; Tag = $Tag })
}
Add-PathMap $Root '<root>'
Add-PathMap $ModelDir '<model>'
foreach ($f in @($ExpertFile, $ExpertFile2)) { if ($f) { try { Add-PathMap (Split-Path ([IO.Path]::GetFullPath($f))) '<data>' } catch {} } }
Add-PathMap $ToolchainDir '<toolchain>'
Add-PathMap $env:LOCALAPPDATA '<localappdata>'
Add-PathMap $env:APPDATA '<appdata>'
Add-PathMap $env:TEMP '<temp>'
Add-PathMap $env:USERPROFILE '<home>'
# A name with an accent also in the form that logs written by start.ps1 up to 1.5.0 have: the UTF-8 of the engine, read in the code page
# of the console or of Windows
$codePages = @(foreach ($cp in @([Globalization.CultureInfo]::CurrentCulture.TextInfo.OEMCodePage, [Globalization.CultureInfo]::CurrentCulture.TextInfo.ANSICodePage, 437, 850, 852, 1250, 1252) | Select-Object -Unique) { try { [Text.Encoding]::GetEncoding($cp) } catch { } })
function Get-Spellings([string]$s) {
    if ($s -notmatch '[^\x00-\x7F]') { return $s }
    return @($s) + @($codePages | ForEach-Object { $_.GetString([Text.Encoding]::UTF8.GetBytes($s)) }) | Select-Object -Unique
}
$pathRules = @($pathMap | ForEach-Object { foreach ($s in @(Get-Spellings $_.Path)) { [pscustomobject]@{ Path = $s; Tag = $_.Tag } } } | Sort-Object { $_.Path.Length } -Descending | ForEach-Object {
    $e = [regex]::Escape($_.Path).Replace('\\', '[\\/]+')          # either separator, as paths are often written both ways
    [pscustomobject]@{ Rx = "(?i)$e(?![A-Za-z0-9_.-])"; Tag = $_.Tag }
})
$nameRules = @()
foreach ($n in @($env:USERNAME, $env:COMPUTERNAME, $env:USERDOMAIN)) {
    if ($n -and $n.Length -ge 3) { foreach ($s in @(Get-Spellings $n)) { $nameRules += [pscustomobject]@{ Rx = '(?i)(?<![A-Za-z0-9])' + [regex]::Escape($s) + '(?![A-Za-z0-9])'; Tag = '<name>' } } }
}
function Protect-Text([string]$s) {
    if (-not $s) { return $s }
    foreach ($r in $pathRules) { $s = [regex]::Replace($s, $r.Rx, $r.Tag) }
    $s = [regex]::Replace($s, '(?i)[A-Z]:[\\/]Users[\\/][^\\/\s"'':]+', '<home>')                  # any other account folder
    foreach ($r in $nameRules) { $s = [regex]::Replace($s, $r.Rx, $r.Tag) }
    $s = [regex]::Replace($s, '[\w.+-]+@[\w-]+(\.[\w-]+)+', '<email>')
    $s = [regex]::Replace($s, '(?i)\b(bearer|basic)\s+\S+', '$1 <redacted>')
    $s = [regex]::Replace($s, '(?i)(--api-key|-HfToken|api[-_]?key|access[-_]?token|hf[-_]token|password|passwd|secret|authorization)(["'']?\s*[:=]\s*["'']?|\s+)(?!(is|was|set|not|given|none)\b)[^\s"'',;]+', '$1$2<redacted>')
    $s = [regex]::Replace($s, '\b(sk|hf|ghp|gho|ghs|github_pat|xox[bp])[-_][A-Za-z0-9_\-]{8,}', '<redacted>')
    $s = [regex]::Replace($s, '\b[A-Za-z0-9+_\-]{40,}={0,2}', {
        param($m) if ($m.Value -match '^[0-9a-fA-F]{40,}$') { $m.Value } else { '<redacted>' } })        # long opaque strings, hex digests kept
    $s = [regex]::Replace($s, '\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(\d{1,3}\.){3}\d{1,3}\b', '<ip>')
    $s = [regex]::Replace($s, '\?[A-Za-z0-9_.%-]+=[^\s"]*', '?<query removed>')                      # URL query strings
    return $s
}

# ---------------------------------------------------------------------------------------------- helpers
function Invoke-Capture([string]$Exe, [string]$ArgLine, [hashtable]$Env = @{}, [int]$TimeoutMs = 30000) {
    # runs a program without a window, returns @{ Code; Out; Err } (Code -1 = did not start or did not finish)
    try {
        $psi = New-Object Diagnostics.ProcessStartInfo
        $psi.FileName = $Exe; $psi.Arguments = $ArgLine; $psi.WorkingDirectory = $Root
        $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
        $psi.StandardOutputEncoding = $psi.StandardErrorEncoding = New-Object Text.UTF8Encoding($false)      # nc.exe and git write UTF-8
        foreach ($k in $Env.Keys) { $psi.EnvironmentVariables[$k] = $Env[$k] }
        $proc = [Diagnostics.Process]::Start($psi)
        $o = $proc.StandardOutput.ReadToEndAsync(); $e = $proc.StandardError.ReadToEndAsync()
        if (-not $proc.WaitForExit($TimeoutMs)) { try { $proc.Kill() } catch {}; return @{ Code = -1; Out = ''; Err = 'did not finish in time' } }
        [void]$o.Wait(2000); [void]$e.Wait(2000)
        return @{ Code = $proc.ExitCode; Out = [string]$o.Result; Err = [string]$e.Result }
    } catch { return @{ Code = -1; Out = ''; Err = $_.Exception.Message } }
}
function Format-GB([double]$b) { return ('{0:N2} GB' -f ($b / 1e9)) }

$files = [ordered]@{}

# ---------------------------------------------------------------------------------------------- versions.txt
$v = New-Object System.Collections.Generic.List[string]
$v.Add('ChonkStream bug report: versions'); $v.Add(('created {0:yyyy-MM-dd HH:mm} (local time)' -f (Get-Date))); $v.Add('')
$v.Add('[engine]')
if ($engine) {
    $it = Get-Item -LiteralPath $engine
    $v.Add("binary: $engine")
    $v.Add(('size {0} bytes, modified {1:yyyy-MM-dd HH:mm}' -f $it.Length, $it.LastWriteTime))
    try { $v.Add('sha256: ' + (Get-FileHash -LiteralPath $engine -Algorithm SHA256).Hash.ToLowerInvariant()) } catch {}
    $h = Invoke-Capture $engine 'help' @{ NC_CPUCHECK_TEST = 'report' } 20000
    $all = ($h.Out + "`n" + $h.Err) -split "`r?`n"
    $ident = @($all | Where-Object { $_ -match '^ChonkStream' -or $_ -match '(?i)^\s*(nc |chonkstream )?version\b' } | Select-Object -First 3)
    foreach ($l in $ident) { $v.Add("help: $l") }
    foreach ($l in @($all | Where-Object { $_ -match 'CPU kernel' } | Select-Object -First 2)) { $v.Add("cpu check: $l") }
    $v.Add(('options known to this binary: {0}' -f ((@('--expfile2', '--page', '--kernel-cache', '--api-key', '--save-session') | Where-Object { ($h.Out + $h.Err) -match [regex]::Escape($_) }) -join ' ')))
    $dll = @(Get-ChildItem -LiteralPath (Split-Path $engine) -Filter 'nvrtc*.dll' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    $v.Add('NVRTC next to it: ' + $(if ($dll.Count) { $dll -join ', ' } else { 'none' }))
} else { $v.Add('no engine found (dist\nc.exe, build\nc.exe)') }
if (Test-Path -LiteralPath (Join-Path $Root '.git')) {
    $git = Get-Command git -ErrorAction SilentlyContinue
    if ($git) {
        $c = Invoke-Capture $git.Source "-C `"$Root`" describe --tags --always --dirty" @{} 10000
        if ($c.Code -eq 0) { $v.Add('source: ' + $c.Out.Trim()) }
    }
}
$v.Add(''); $v.Add('[system]')
try {
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    $cv = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' -ErrorAction SilentlyContinue
    $ubr = if ($cv -and $cv.UBR) { ".$($cv.UBR)" } else { '' }
    $dv = if ($cv -and $cv.DisplayVersion) { " $($cv.DisplayVersion)" } else { '' }
    $v.Add("Windows: $($os.Caption)$dv, build $($os.BuildNumber)$ubr, $($os.OSArchitecture)")
} catch { $v.Add('Windows: cannot be read') }
$v.Add("PowerShell: $($PSVersionTable.PSVersion)")
$smi = $null
$c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($c) { $smi = $c.Source } elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
if ($smi) {
    $g = Invoke-Capture $smi '--query-gpu=name,memory.total,memory.used,driver_version,pcie.link.gen.current,pcie.link.width.current,display_active --format=csv,noheader' @{} 15000
    if ($g.Code -eq 0) { foreach ($l in ($g.Out.Trim() -split "`r?`n")) { $v.Add("GPU: $($l.Trim())  (name, VRAM total, used, driver, PCIe gen, width, display)") } }
    else { $v.Add('GPU: nvidia-smi did not answer') }
} else {
    foreach ($vc in @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)) { $v.Add("GPU: $($vc.Name), driver $($vc.DriverVersion) (no nvidia-smi)") }
}
$cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cpu) { $v.Add("CPU: $($cpu.Name.Trim()), $($cpu.NumberOfCores) cores, $($cpu.NumberOfLogicalProcessors) logical processors") }
try {
    if (-not ('NcBugReport.Cpu' -as [type])) {
        Add-Type -Namespace NcBugReport -Name Cpu -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint f);' -ErrorAction Stop
    }
    $v.Add(('CPU features (Windows): AVX2 {0}, AVX-512 F {1}' -f [NcBugReport.Cpu]::IsProcessorFeaturePresent(40), [NcBugReport.Cpu]::IsProcessorFeaturePresent(41)))
} catch { $v.Add('CPU features: cannot be read') }
$cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
$osm = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
if ($cs -and $osm) { $v.Add(('RAM: {0:N1} GB total, {1:N1} GB free now' -f ($cs.TotalPhysicalMemory / 1GB), ($osm.FreePhysicalMemory * 1KB / 1GB))) }
$mods = @(Get-CimInstance Win32_PhysicalMemory -ErrorAction SilentlyContinue)
if ($mods.Count) { $v.Add(('RAM modules: {0} x {1:N0} GB at {2} MT/s' -f $mods.Count, ($mods[0].Capacity / 1GB), $mods[0].ConfiguredClockSpeed)) }
$seen = @{}
foreach ($pp in @($Root, $ModelDir, $ExpertFile, $ExpertFile2)) {
    if (-not $pp) { continue }
    try { $letter = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($pp)).Substring(0, 1) } catch { continue }
    if ($seen[$letter]) { continue }; $seen[$letter] = $true
    try {
        $part = Get-Partition -DriveLetter $letter -ErrorAction Stop | Select-Object -First 1
        $pd = Get-PhysicalDisk -ErrorAction Stop | Where-Object { $_.DeviceId -eq [string]$part.DiskNumber } | Select-Object -First 1
        $di = New-Object IO.DriveInfo ($letter + ':\')
        $v.Add(('drive {0}: {1} {2} ({3}), {4} free' -f $letter, $pd.MediaType, $pd.BusType, $pd.FriendlyName, (Format-GB $di.AvailableFreeSpace)))
    } catch {}
}
$running = @(Get-Process -Name nc -ErrorAction SilentlyContinue)
$v.Add('engine running now: ' + $(if ($running.Count) { 'yes' } else { 'no' }))
$files['versions.txt'] = $v

# ---------------------------------------------------------------------------------------------- doctor.txt
if (-not $NoDoctor) {
    $doc = Join-Path $Root 'doctor.ps1'
    $d = New-Object System.Collections.Generic.List[string]
    if (Test-Path -LiteralPath $doc) {
        $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $doc)
        if ($ModelDir) { $a += @('-ModelDir', $ModelDir) }
        if ($ExpertFile) { $a += @('-ExpertFile', $ExpertFile) }
        if ($ExpertFile2) { $a += @('-ExpertFile2', $ExpertFile2) }
        if ($ToolchainDir) { $a += @('-ToolchainDir', $ToolchainDir) }
        if ($engine) { $a += @('-EnginePath', $engine) }
        $out = & powershell @a 2>&1 | Out-String
        $d.Add("doctor.ps1 (exit code $LASTEXITCODE)")
        foreach ($l in ($out -split "`r?`n")) { $d.Add($l) }
    } else { $d.Add('doctor.ps1 not found') }
    $files['doctor.txt'] = $d
}

# ---------------------------------------------------------------------------------------------- logs.txt
# Allow-list of the engine's and the relay's own status lines. A line is kept only if it starts with one of these
# words followed by a colon; every other line (anything a prompt or an answer could be in) is dropped and counted.
$allowRx = '^\s{0,4}(engine|install|tiers|serve|prefill|pf_prefill|pf_load|ingest|session|warning|note|fatal|error|kernel cache|dense weights|checkpoint|tekken|resume|mtp|lookahead|route-follow|relay|score|bench|gpu|cuda|nvrtc|cpu|cpu kernel|expfile|expfile2|usage|vram|ram|host memory|handles|selection|route|expert reads|plan fits|per segment)\s?:\s'
$lg = New-Object System.Collections.Generic.List[string]
$lg.Add('ChonkStream bug report: last engine log lines (allow-listed status lines only)')
foreach ($name in @('engine.log', 'engine.prev.log', 'relay.log', 'relay.prev.log', 'install.log', 'install.prev.log')) {
    $p = Join-Path $LogDir $name
    $lg.Add(''); $lg.Add("[logs\$name]")
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $lg.Add('(not present)'); continue }
    $it = Get-Item -LiteralPath $p
    $lg.Add(('{0} bytes, modified {1:yyyy-MM-dd HH:mm}' -f $it.Length, $it.LastWriteTime))
    $lines = @(Get-Content -LiteralPath $p -Tail 5000 -Encoding UTF8 -ErrorAction SilentlyContinue)
    $kept = New-Object System.Collections.Generic.List[string]
    $dropped = 0
    foreach ($l in $lines) {
        if ($l -match $allowRx) {
            if ($dropped) { $kept.Add("  [$dropped line(s) withheld]"); $dropped = 0 }
            $t = Protect-Text $l
            if ($t.Length -gt 400) { $t = $t.Substring(0, 400) + ' [...]' }
            $kept.Add($t)
        } elseif ($l.Trim()) { $dropped++ }
    }
    if ($dropped) { $kept.Add("  [$dropped line(s) withheld]") }
    $start = [math]::Max(0, $kept.Count - $LogLines)
    for ($i = $start; $i -lt $kept.Count; $i++) { $lg.Add($kept[$i]) }
}
$files['logs.txt'] = $lg

# ---------------------------------------------------------------------------------------------- settings.txt
$st = New-Object System.Collections.Generic.List[string]
$st.Add('[start.settings.json]')
if ($saved) {
    foreach ($k in @('ModelDir', 'ExpertFile', 'ExpertFile2', 'ToolchainDir', 'SkipExpertFile2', 'BuildFastFiles', 'ExpertFile2NoUse')) { $st.Add(('{0} = {1}' -f $k, (Protect-Text ([string]$saved.$k)))) }
    $other = @($saved.PSObject.Properties | Where-Object { @('ModelDir', 'ExpertFile', 'ExpertFile2', 'ToolchainDir', 'SkipExpertFile2', 'BuildFastFiles', 'ExpertFile2NoUse') -notcontains $_.Name } | ForEach-Object { $_.Name })
    if ($other.Count) { $st.Add("other keys present (values not copied): $($other -join ', ')") }
} elseif (Test-Path -LiteralPath $SettingsFile) { $st.Add('present but not valid JSON') } else { $st.Add('not present (start.ps1 has not run yet)') }
$st.Add(''); $st.Add('[install.state.json]')
if (Test-Path -LiteralPath $StateFile) {
    try {
        $j = Get-Content -LiteralPath $StateFile -Raw | ConvertFrom-Json
        $st.Add("revision = $($j.revision)")
        if ($j.verified) { $st.Add('verified files: ' + ((@($j.verified.PSObject.Properties) | ForEach-Object { $_.Name }) -join ', ')) }
    } catch { $st.Add('present but not valid JSON') }
} else { $st.Add('not present') }
$st.Add(''); $st.Add('[environment variables used by ChonkStream: set or not, values not copied]')
foreach ($k in @('NC_CKPT', 'NC_EXPFILE', 'NC_EXPFILE2', 'NC_TC', 'NC_NVRTC', 'NC_MARCH', 'NC_CXXFLAGS', 'NC_KERNEL_CACHE', 'NC_CPU_KERNEL', 'CUDA_CACHE_PATH', 'CUDA_CACHE_DISABLE', 'CUDA_VISIBLE_DEVICES')) {
    $st.Add(('{0}: {1}' -f $k, $(if ([Environment]::GetEnvironmentVariable($k)) { 'set' } else { 'not set' })))
}
$files['settings.txt'] = $st

# ---------------------------------------------------------------------------------------------- files.txt
$fl = New-Object System.Collections.Generic.List[string]
$fl.Add('[model folder]')
$pinned = @{}
$inst = Join-Path $Root 'install.ps1'
if (Test-Path -LiteralPath $inst) {
    foreach ($m in [regex]::Matches((Get-Content -LiteralPath $inst -Raw), "Name = '([^']+)';\s*Size = \[long\](\d+)")) { $pinned[$m.Groups[1].Value] = [long]$m.Groups[2].Value }
}
if ($ModelDir -and (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    $names = @($pinned.Keys) + @(Get-ChildItem -LiteralPath $ModelDir -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.safetensors', '.json' } | ForEach-Object { $_.Name })
    foreach ($n in ($names | Sort-Object -Unique)) {
        $p = Join-Path $ModelDir $n
        $exp = if ($pinned.ContainsKey($n)) { $pinned[$n] } else { $null }
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $fl.Add("$n : MISSING"); continue }
        $len = (Get-Item -LiteralPath $p).Length
        $state = if ($null -eq $exp) { 'not part of the release list' } elseif ($len -eq $exp) { 'size as released' } elseif ($len -lt $exp) { "INCOMPLETE (release: $exp)" } else { "DIFFERENT SIZE (release: $exp)" }
        $fl.Add("$n : $len bytes, $state")
    }
} else { $fl.Add('no usable model folder') }
function Add-ExpertHeader([string]$Label, [string]$Path) {
    $fl.Add(''); $fl.Add("[$Label]")
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { $fl.Add('not present'); return }
    $len = (Get-Item -LiteralPath $Path).Length
    $fl.Add("path: $(Protect-Text ([IO.Path]::GetFullPath($Path)))"); $fl.Add("size: $len bytes")
    try {
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try {
            $h = New-Object byte[] 4096
            $n = $fs.Read($h, 0, 4096)
            if ($n -lt 4096) { $fl.Add("header: only $n bytes"); return }
            $magic = [Text.Encoding]::ASCII.GetString($h, 0, 8) -replace '[^\x20-\x7E]', '?'
            $fl.Add("magic: $magic, format version $([BitConverter]::ToUInt32($h, 8)), state $([Text.Encoding]::ASCII.GetString($h, 24, 4) -replace '[^\x20-\x7E]', '?')")
            if ($magic -eq 'NCEXPREC') {
                $decl = [BitConverter]::ToUInt64($h, 128)
                $fl.Add("declared length: $decl bytes ($(if ($decl -eq [uint64]$len) { 'matches' } else { 'DIFFERS from the file' }))")
            } elseif ($magic -eq 'NCEXPRC2') {
                $decl = [BitConverter]::ToUInt64($h, 120)
                $fl.Add("kind: $([BitConverter]::ToUInt32($h, 20)) (1 = full), records: $([BitConverter]::ToUInt64($h, 88))")
                $fl.Add("declared length: $decl bytes ($(if ($decl -eq [uint64]$len) { 'matches' } else { 'DIFFERS from the file' }))")
            } else { $fl.Add('not a ChonkStream expert file') }
        } finally { $fs.Dispose() }
    } catch { $fl.Add("cannot be read: $(Protect-Text $_.Exception.Message)") }
    $hl = "$Path.sha256.json"                                       # written by tools\storage.ps1 -Verify
    if (Test-Path -LiteralPath $hl) {
        try {
            $j = Get-Content -LiteralPath $hl -Raw | ConvertFrom-Json
            foreach ($pp in @($j.files.PSObject.Properties)) { $fl.Add("hash list: last result $($pp.Value.result), checked $($pp.Value.checked)") }
        } catch { $fl.Add('hash list: unreadable') }
    } else { $fl.Add('hash list: none (tools\storage.ps1 -Verify writes one)') }
}
Add-ExpertHeader 'expert file' $ExpertFile
Add-ExpertHeader 'second expert file' $ExpertFile2
$mh = Join-Path $Root 'data\model.sha256.json'
$fl.Add(''); $fl.Add('[model hash list]')
if (Test-Path -LiteralPath $mh) {
    try { $j = Get-Content -LiteralPath $mh -Raw | ConvertFrom-Json; foreach ($pp in @($j.files.PSObject.Properties)) { $fl.Add("$($pp.Name): $($pp.Value.result), checked $($pp.Value.checked)") } } catch { $fl.Add('unreadable') }
} else { $fl.Add('none (tools\storage.ps1 -Verify writes one)') }
$files['files.txt'] = $fl

$files['README.txt'] = @(
    'ChonkStream bug report',
    '',
    'Made by tools\bugreport.ps1 on the PC it describes. Nothing was sent anywhere; attach these files yourself if you',
    'want to, after reading them.',
    '',
    'versions.txt  engine identity, Windows, GPU, driver, CPU, RAM, drives',
    'doctor.txt    output of doctor.ps1',
    'logs.txt      the last engine and relay status lines (allow-list: other lines are withheld and counted)',
    'settings.txt  remembered folders and installer state',
    'files.txt     model file sizes, expert file headers, hash list results',
    '',
    'Never included: prompts, answers, conversations, session files, usage.bin, API keys, tokens.',
    'Folders appear as <root>, <model>, <data>, <toolchain>, <home>; names, e-mails, IP addresses and secrets are replaced.'
)

# a last pass over every file: the redaction applies to everything written, doctor and versions included
$final = [ordered]@{}
foreach ($k in $files.Keys) { $final[$k] = @($files[$k] | ForEach-Object { Protect-Text ([string]$_) }) }

# ---------------------------------------------------------------------------------------------- preview, question, write
if (-not $OutDir) { $OutDir = Join-Path $Root ('bugreport-{0:yyyyMMdd-HHmmss}' -f (Get-Date)) }
$OutDir = [IO.Path]::GetFullPath($OutDir)
$target = if ($Zip) { "$OutDir.zip" } else { $OutDir }
if (-not ($NoPreview -and $Yes)) {
    foreach ($k in $final.Keys) {
        Write-Host ''
        Write-Host ("==================== $k ({0} lines) ====================" -f $final[$k].Count) -ForegroundColor Cyan
        foreach ($l in $final[$k]) { Write-Host $l }
    }
    Write-Host ''
}
Write-Host ("These {0} files would be written to {1}" -f $final.Count, $target) -ForegroundColor Cyan
Write-Host 'Nothing is sent anywhere: you decide what to do with them.' -ForegroundColor DarkGray
if (-not $Yes) {
    $ans = Read-Host 'Write them? [y/N]'
    $ans = if ($ans) { $ans.Trim() } else { '' }
    if ($ans -notmatch '^(y|yes|o|oui)$') { Write-Host 'Nothing written.'; exit 0 }
}
if (Test-Path -LiteralPath $target) { Write-Host "$target already exists; choose another -OutDir." -ForegroundColor Red; exit 1 }
$writeDir = if ($Zip) { Join-Path ([IO.Path]::GetTempPath()) ('nc-bugreport-' + [guid]::NewGuid().ToString('N')) } else { $OutDir }
New-Item -ItemType Directory -Force $writeDir | Out-Null
$utf8 = New-Object Text.UTF8Encoding($false)
foreach ($k in $final.Keys) { [IO.File]::WriteAllText((Join-Path $writeDir $k), (($final[$k] -join "`r`n") + "`r`n"), $utf8) }
if ($Zip) {
    try { Compress-Archive -Path (Join-Path $writeDir '*') -DestinationPath $target -ErrorAction Stop }
    finally { Remove-Item -LiteralPath $writeDir -Recurse -Force -ErrorAction SilentlyContinue }
}
Write-Host "Bug report written: $target" -ForegroundColor Green
exit 0
