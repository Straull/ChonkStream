# start.ps1 - ChonkStream: starts Mistral 5 Nano on this PC with the ChonkStream engine (nc.exe) and opens the chat page.
# The single entry point (start.bat runs it).
#
#   .\start.ps1                          start the local server and open the chat page in your browser
#   .\start.ps1 -Console                 chat in this window instead of the browser
#   .\start.ps1 -ModelDir D:\models\nano the model folder (asked once if not given, then remembered)
#   .\start.ps1 -Port 8090               another port (default 8080)
#   .\start.ps1 -RamGB 12                RAM given to the experts (default: the engine's own: free RAM minus 3 GB)
#   .\start.ps1 -EngineArgs '--vram-reserve-mb 256'   other engine options, added as given (split at spaces)
#   .\start.ps1 -EngineArgs '--allow-remote --host 0.0.0.0'   open to other computers, with a key (docs\SECURITY-MODEL.md first)
#   .\start.ps1 -Profile daily           the engine reads its options from the profile [profile.daily] of nc.toml
#   .\start.ps1 -PrintOnly               print the commands it would run, run nothing
#   .\start.ps1 -SelfTest                start, send one short request and a cancelled one, stop: checks the install
#   .\start.ps1 -Rebuild                 build the engine again (after an update of the sources)
#   .\start.ps1 -Forget                  forget the remembered folders (start.settings.json)
#   Other options: -ExpertFile PATH, -ExpertFile2 PATH (the second expert file, data\experts2.ncx), -ToolchainDir DIR,
#                  -NoBrowser, -ShowLog (the engine's own log in this window), -EnginePath EXE and -UsageFile FILE (advanced).
#
# Stop: Ctrl+C in this window, or close the window. The engine saves its usage statistics and exits.
# Remembered settings: start.settings.json next to this script (local, not part of the repository).
# Logs: logs\engine.log and logs\relay.log next to this script (the previous run's copies end in .prev.log).
[CmdletBinding()]
param(
    [string]$ModelDir = '',
    [string]$ExpertFile = '',
    [string]$ExpertFile2 = '',
    [string]$ToolchainDir = '',
    [int]$Port = 8080,
    [string]$RamGB = '',
    [switch]$Console,
    [switch]$PrintOnly,
    [switch]$NoBrowser,
    [switch]$SelfTest,
    [switch]$Rebuild,
    [switch]$Forget,
    [switch]$ShowLog,
    [string]$EnginePath = '',
    [string]$UsageFile = '',
    [string]$EngineArgs = '',
    [string]$Profile = ''
)

# ---------------------------------------------------------------------------------------------- locations
$Root = $PSScriptRoot                                   # the repository root (this script lives there)
$SettingsFile = Join-Path $Root 'start.settings.json'
$LogDir = Join-Path $Root 'logs'
$PageFile = Join-Path $Root 'web\chat.html'
$RelayFile = Join-Path $Root 'web\relay.py'
$Install = 'docs\INSTALL.md'

$ErrorActionPreference = 'Continue'      # every failure is checked and explained below
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
$Host.UI.RawUI.WindowTitle = 'ChonkStream - Mistral 5 Nano'

function Write-Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function Stop-WithHint([string]$Text, [string]$Hint = '') {
    Write-Host ''
    Write-Host $Text -ForegroundColor Red
    if ($Hint) { Write-Host $Hint -ForegroundColor Yellow }
    exit 1
}

function Read-Amount([string]$Text, [string]$Name) {
    # "12,5" and "12.5" are the same amount: PowerShell alone reads the first one as 125
    $t = $Text.Trim()
    if (-not $t) { return 0.0 }
    if ($t -notmatch '^\d{1,5}([.,]\d+)?$') { Stop-WithHint "$Name $Text is not an amount in GB." "Write it like this:  $Name 12  or  $Name 12.5" }
    return [double]::Parse($t.Replace(',', '.'), [Globalization.CultureInfo]::InvariantCulture)
}
$ramAmount = Read-Amount $RamGB '-RamGB'
$ramThere = 0.0; if ($ramAmount) { try { $ramThere = (Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory / 1GB } catch { } }
if ($ramThere -and $ramAmount -gt $ramThere) { Stop-WithHint ('-RamGB {0} is more than this PC has: {1:N1} GB.' -f $RamGB, $ramThere) 'Leave some RAM for Windows, or start without -RamGB: the engine then takes the free RAM minus 3 GB.' }

# ---------------------------------------------------------------------------------------------- remembered settings
if ($Forget) {
    if (Test-Path -LiteralPath $SettingsFile) { Remove-Item -LiteralPath $SettingsFile; Write-Say 'Forgot the remembered folders (start.settings.json removed).' }
    else { Write-Say 'Nothing remembered yet.' }
    exit 0
}
$saved = [ordered]@{ ModelDir = ''; ExpertFile = ''; ExpertFile2 = ''; ToolchainDir = ''; SkipExpertFile2 = $false }
if (Test-Path -LiteralPath $SettingsFile) {
    try {
        $j = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json
        foreach ($k in @('ModelDir', 'ExpertFile', 'ExpertFile2', 'ToolchainDir')) { if ($j.$k) { $saved[$k] = [string]$j.$k } }
        if ($j.SkipExpertFile2 -eq $true) { $saved.SkipExpertFile2 = $true }      # install.ps1's choices, kept as they are
        foreach ($k in @('BuildFastFiles', 'ExpertFile2NoUse')) { if ($null -ne $j.$k) { $saved[$k] = [bool]$j.$k } }
    } catch { Write-Say "warning: $SettingsFile is not valid JSON; it is ignored (use -Forget to remove it)." 'Yellow' }
}
function Save-Settings {
    $o = [ordered]@{ ModelDir = $script:ModelDir; ExpertFile = $script:ExpertFileSaved; ExpertFile2 = $script:ExpertFile2Saved
                     ToolchainDir = $script:ToolchainDirSaved; SkipExpertFile2 = [bool]$saved.SkipExpertFile2
                     Port = $Port }      # the last port used: read by the tray (tools\tray\nc_tray.cpp), not by this script
    foreach ($k in @('BuildFastFiles', 'ExpertFile2NoUse')) { if ($saved.Contains($k)) { $o[$k] = $saved[$k] } }
    try { ($o | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8 } catch { Write-Say "warning: cannot write $SettingsFile ($($_.Exception.Message))" 'Yellow' }
}

$updMark = Join-Path $Root 'data\update-in-progress.json'
if (Test-Path -LiteralPath $updMark) {
    $back = $false; try { $back = [bool](Get-Content -LiteralPath $updMark -Raw | ConvertFrom-Json).rollback } catch { }
    if ($back) { Write-Say 'warning: the last  update.ps1 -Rollback  did not finish, so this folder may hold files of two versions. Run  .\update.ps1 -Rollback  again.' 'Yellow' }
    else { Write-Say 'warning: the last update did not finish, so this folder may hold files of two versions. Run update.ps1 with the same ZIP again, or  .\update.ps1 -Rollback' 'Yellow' }
}

# ---------------------------------------------------------------------------------------------- model folder
function Test-ModelDir([string]$d) {
    if (-not $d -or -not (Test-Path -LiteralPath $d -PathType Container)) { return 'the folder does not exist' }
    foreach ($f in @('params.json', 'tekken.json', 'consolidated.safetensors.index.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $d $f))) { return "$f is missing" }
    }
    $n = @(Get-ChildItem -LiteralPath $d -Filter 'consolidated-*.safetensors' -ErrorAction SilentlyContinue).Count
    if ($n -lt 4) { return "$n of the 4 consolidated-*.safetensors files are there" }
    return ''
}
if (-not $ModelDir) { $ModelDir = $saved.ModelDir }
if (-not $ModelDir -and $env:NC_CKPT) { $ModelDir = $env:NC_CKPT }
$why = Test-ModelDir $ModelDir
while ($why) {
    if ($ModelDir) { Write-Say "The model folder '$ModelDir' is not usable: $why." 'Yellow' }
    if ($PrintOnly -or $SelfTest) { Stop-WithHint 'No usable model folder.' "Give it with -ModelDir, or download the model files first ($Install, step 2)." }
    Write-Say 'Where are the model files? Type the folder that holds params.json, tekken.json and the four consolidated-*.safetensors files'
    Write-Say "(for example D:\models\nano). If you have not downloaded them yet, see $Install, step 2." 'DarkGray'
    $ModelDir = (Read-Host 'Model folder').Trim().Trim('"')
    if (-not $ModelDir) { Stop-WithHint 'No model folder given.' "Download the model files first: $Install, step 2." }
    $why = Test-ModelDir $ModelDir
}
$ModelDir = (Resolve-Path -LiteralPath $ModelDir).Path
# no final backslash: with a space in the path too, PowerShell 5.1 would pass a broken line to the engine (-Console)
if ($ModelDir.Length -gt 3) { $ModelDir = $ModelDir.TrimEnd('\') }
$extraW = @(Get-ChildItem -LiteralPath $ModelDir -File -Filter '*.safetensors' -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '^consolidated-\d+-of-\d+\.safetensors$' } | ForEach-Object { $_.Name })
if ($extraW.Count) { Write-Say "warning: the model folder also holds $(($extraW | Select-Object -First 3) -join ', '). The engine reads every .safetensors file there and stops when a tensor appears twice: move other weights out of $ModelDir." 'Yellow' }
# remember the model folder at once; an expert file only when it is there, and with its full path: a wrong one must not
# replace the good one
function Get-FileToSave([string]$Given, [string]$Before) { if ($Given -and (Test-Path -LiteralPath $Given -PathType Leaf)) { return (Resolve-Path -LiteralPath $Given).ProviderPath }; return $Before }
$ExpertFileSaved = Get-FileToSave $ExpertFile $saved.ExpertFile
$ExpertFile2Saved = Get-FileToSave $ExpertFile2 $saved.ExpertFile2
$ToolchainDirSaved = $saved.ToolchainDir
if (-not $PrintOnly -and -not $SelfTest) { Save-Settings }

# ---------------------------------------------------------------------------------------------- toolchain, engine
$tc = if ($ToolchainDir) { $ToolchainDir } else { $saved.ToolchainDir }
if (-not $tc -and $env:NC_TC) { $tc = $env:NC_TC }
if (-not $tc -and (Test-Path 'C:\nc-tc\llvm-mingw')) { $tc = 'C:\nc-tc' }
if ($tc -and (Test-Path -LiteralPath $tc)) { $tc = (Resolve-Path -LiteralPath $tc).ProviderPath }      # remembered below: never a relative path
$tcNvrtc = ''
if ($tc) {
    $tcNvrtcDirect = Join-Path $tc 'nvrtc\nvrtc64_120_0.dll'
    $tcNvrtcVenv = Join-Path $tc 'venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll'
    $tcNvrtc = if (Test-Path -LiteralPath $tcNvrtcDirect) { $tcNvrtcDirect } else { $tcNvrtcVenv }
}
$tcClang = if ($tc) { Join-Path $tc 'llvm-mingw\bin\clang++.exe' } else { '' }

function Find-Engine {
    foreach ($p in @($EnginePath, (Join-Path $Root 'dist\nc.exe'), (Join-Path $Root 'build\nc.exe'))) {
        if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) { return (Resolve-Path -LiteralPath $p).Path }
    }
    return ''
}
$engine = Find-Engine
if ($EnginePath -and -not $engine) { Stop-WithHint "-EnginePath $EnginePath does not exist." }
if (($Rebuild -or -not $engine) -and -not $EnginePath) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root 'build.ps1'))) {
        # a release folder holds no sources
        if ($engine) { Stop-WithHint '-Rebuild needs the sources, and this folder comes from the release ZIP.' "Start without -Rebuild, or take the sources from the project page ($Install)." }
        Stop-WithHint 'dist\nc.exe is missing from this release folder.' 'Unpack the ZIP again into this folder, and look into the quarantine of your antivirus: it may have taken the file.'
    }
    if ($Rebuild) {
        # update.ps1 with a release ZIP renews dist\ and the scripts, not the sources: building those would bring an older engine back
        $built = ''; $srcV = ''
        try { $built = [string](Get-Content -LiteralPath (Join-Path $Root 'data\installed-files.json') -Raw -ErrorAction Stop | ConvertFrom-Json).version } catch { }
        try { if ((Get-Content -LiteralPath (Join-Path $Root 'src\common\version.h') -Raw -ErrorAction Stop) -match '#define\s+NC_VERSION\s+"([\d.]+)') { $srcV = $Matches[1] } } catch { }
        try { if ($built -and $srcV -and [version]($srcV) -lt [version]($built -replace '[^\d.].*$', '')) { Stop-WithHint "The sources in this folder are of version $srcV, but update.ps1 installed $built from a release ZIP: -Rebuild would bring the older engine back." "Take the source ZIP of $built (Code > Download ZIP at that tag) and run update.ps1 with it, then -Rebuild ($Install, Updating). Without -Rebuild the installed engine starts." } } catch { }
    }
    if (-not $tcClang -or -not (Test-Path -LiteralPath $tcClang)) {
        Stop-WithHint $(if ($engine) { 'The build toolchain was not found.' } else { 'The engine is not built yet, and the build toolchain was not found.' }) ("Set it up once ($Install, step 3):  powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 -Dir C:\nc-tc -NoPython" + "`n" + "then run .\start.ps1 again (add -ToolchainDir DIR if you chose another folder).")
    }
    if ($PrintOnly) { Write-Say "(the engine would be built first with the toolchain in $tc)" 'DarkGray' }
    else {
        $what = if ($Rebuild) { 'Rebuilding' } else { 'The engine is not built yet. Building' }
        Write-Say "$what it now with the toolchain in $tc (about 30 s on the development machine; the compiler output follows)." 'Cyan'
        # a program that runs cannot be replaced: say so before the build, not after it
        foreach ($x in @('dist\nc.exe', 'dist\nc-sandbox.exe', 'build\nc.exe', 'build\nc-sandbox.exe')) {
            $xf = Join-Path $Root $x
            if (-not (Test-Path -LiteralPath $xf -PathType Leaf)) { continue }
            try { (New-Object IO.FileStream($xf, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)).Dispose() }
            catch { Stop-WithHint "$x cannot be replaced: $($_.Exception.GetBaseException().Message)" 'If ChonkStream is running, stop it first (Ctrl+C in its window), then run this again.' }
        }
        $env:NC_TC = $tc
        $flagsBefore = $env:NC_CXXFLAGS
        if ($env:NC_MARCH) {
            Write-Say "  CPU target from NC_MARCH: $env:NC_MARCH" 'DarkGray'
            # flags left in this window by an earlier '. .\env.ps1' would override NC_MARCH (env.ps1 keeps NC_CXXFLAGS)
            if ($flagsBefore -and $flagsBefore -notmatch ('-march=' + [regex]::Escape($env:NC_MARCH) + '(\s|$)')) { $env:NC_CXXFLAGS = $null }
        }
        # the clean below removes these too: what was there is built again (the shortcuts of the tray name build\nc_tray.exe)
        $also = @('nc_tray', 'xf_expfile', 'xf_expfile2' | Where-Object { $Rebuild -and (Test-Path -LiteralPath (Join-Path $Root "build\$_.exe")) })
        if ($Rebuild) {
            # build.ps1 recompiles only the sources that changed, not those built with other flags: start from clean
            # objects so that a new CPU target (NC_MARCH) reaches every file. Only build\obj and the programs of build.ps1 are removed.
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build.ps1') clean | Out-Null
        }
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build.ps1') nc
        $buildCode = $LASTEXITCODE
        if ($buildCode -eq 0 -and $also.Count) {
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build.ps1') @also
            if ($LASTEXITCODE -ne 0) { Write-Say "warning: not all of these were built again: $($also -join ', '). If the icon beside the clock runs, quit it, then:  & .\build.ps1 $($also -join ' ')" 'Yellow' }
        }
        $env:NC_CXXFLAGS = $flagsBefore
        if ($buildCode -ne 0) { Stop-WithHint 'The build failed (see the messages above).' "Check the toolchain with .\doctor.ps1, then see $Install, step 4 and the troubleshooting table." }
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'tools\make_dist.ps1') | Out-Null
        $distCode = $LASTEXITCODE
        $engine = Find-Engine
        # an engine of before in dist\ would be used at every later start without a word: do not go on beside it
        if ($distCode -ne 0 -and (Test-Path -LiteralPath (Join-Path $Root 'dist\nc.exe'))) { Stop-WithHint 'The new engine was built, but tools\make_dist.ps1 could not put it into dist\: dist\ may still hold the engine of before.' 'Stop every ChonkStream window, then run  .\start.bat -Rebuild  again. The reason:  powershell -ExecutionPolicy Bypass -File .\tools\make_dist.ps1' }
        if ($distCode -ne 0) { Write-Say 'warning: tools\make_dist.ps1 failed; using build\nc.exe with the toolchain''s NVRTC.' 'Yellow'; $engine = Join-Path $Root 'build\nc.exe' }
        if (-not $engine) { Stop-WithHint 'The build ended without producing nc.exe.' "See $Install, step 4." }
        Write-Say "ChonkStream engine built: $engine" 'Green'
    }
}
if (-not $engine -and $PrintOnly) { $engine = Join-Path $Root 'dist\nc.exe' }
if ($tc -and (Test-Path -LiteralPath (Join-Path $tc 'llvm-mingw\bin\clang++.exe'))) { $ToolchainDirSaved = $tc }

# NVRTC: next to nc.exe (dist\), else the toolchain's
$nvrtcEnv = ''
$dllNext = @(Get-ChildItem -LiteralPath (Split-Path $engine) -Filter 'nvrtc64_*.dll' -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '\.alt\.' })
if ($dllNext.Count -eq 0) {
    if ($env:NC_NVRTC -and (Test-Path -LiteralPath $env:NC_NVRTC)) { $nvrtcEnv = $env:NC_NVRTC }
    elseif ($tcNvrtc -and (Test-Path -LiteralPath $tcNvrtc)) { $nvrtcEnv = $tcNvrtc }
    elseif (-not $PrintOnly) { Stop-WithHint "The NVRTC library is neither next to $engine nor in a toolchain folder." "Run  powershell -ExecutionPolicy Bypass -File tools\get_nvrtc.ps1 -OutDir dist  (or .\install.ps1, or tools\make_dist.ps1)." }
}

# ---------------------------------------------------------------------------------------------- expert file
if (-not $ExpertFile) { $ExpertFile = $saved.ExpertFile }
$expArg = ''
if ($ExpertFile) {
    if (Test-Path -LiteralPath $ExpertFile -PathType Leaf) { $expArg = (Resolve-Path -LiteralPath $ExpertFile).Path }
    else { Write-Say "warning: there is no expert file $ExpertFile$(if ($ExpertFileSaved -and $ExpertFileSaved -ne $ExpertFile) { " (still remembered: $ExpertFileSaved)" }); the engine looks in its default place instead." 'Yellow' }
}

# ---------------------------------------------------------------------------------------------- second expert file
# The engine finds data\experts2.ncx beside the folder of nc.exe by itself (dist\ or build\: the installed layout), or
# takes NC_EXPFILE2. A file in another place is handed to it through NC_EXPFILE2 (child process only), so that the
# engine's own conditions for using it (enough CPU expert threads, the rank-order sum) still apply.
if (-not $ExpertFile2) { $ExpertFile2 = $saved.ExpertFile2 }
$x2Env = ''
if ($ExpertFile2) {
    if (Test-Path -LiteralPath $ExpertFile2 -PathType Leaf) { $x2Env = (Resolve-Path -LiteralPath $ExpertFile2).Path }
    else { Write-Say "warning: there is no second expert file $ExpertFile2$(if ($ExpertFile2Saved -and $ExpertFile2Saved -ne $ExpertFile2) { " (still remembered: $ExpertFile2Saved)" }); the engine looks in its default place instead." 'Yellow' }
}

if (-not $PrintOnly -and -not $SelfTest) { Save-Settings }

# ---------------------------------------------------------------------------------------------- quick health checks
if (-not $PrintOnly) {
    $doc = Join-Path $Root 'doctor.ps1'
    if (Test-Path -LiteralPath $doc) {
        $docArgs = @{ ModelDir = $ModelDir; EnginePath = $engine; Quick = $true }
        if ($expArg) { $docArgs.ExpertFile = $expArg }
        if ($x2Env) { $docArgs.ExpertFile2 = $x2Env }
        if ($tc) { $docArgs.ToolchainDir = $tc }
        & $doc @docArgs
        if ($LASTEXITCODE -eq 2) { Stop-WithHint 'This PC cannot start the engine (see the MISSING lines above).' 'Run .\doctor.ps1 for the full checklist.' }
    }
}

# ---------------------------------------------------------------------------------------------- the faster files, in one line
# The two expert files are optional (the small start of install.ps1 has none). Sizes: docs\EXPFILE.md. The second one is offered
# only with AVX-512 (where its gain was measured), and not when it was refused with -SkipExpertFile2. Places: the engine's own, beside the folder of nc.exe.
$dataDef = Join-Path (Split-Path (Split-Path $engine)) 'data'
$no1 = -not $expArg -and -not $env:NC_EXPFILE -and -not (Test-Path -LiteralPath (Join-Path $dataDef 'experts.ncx'))
$no2 = -not $x2Env -and -not $env:NC_EXPFILE2 -and -not (Test-Path -LiteralPath (Join-Path $dataDef 'experts2.ncx')) -and -not $saved.SkipExpertFile2
if ($saved.ExpertFile2NoUse) { $no2 = $false }      # install.ps1 asked the engine: this processor lacks a part of AVX-512
if ($no2 -and ('NcDoctor.Cpu' -as [type]) -and -not [NcDoctor.Cpu]::IsProcessorFeaturePresent(41)) { $no2 = $false }      # the type comes from doctor.ps1
if (($no1 -or $no2) -and -not $PrintOnly) {
    $gb = if ($no1 -and $no2) { '96 GB of disk, 160 GB free while it builds' } elseif ($no1) { '50 GB of disk, 110 GB free while it builds' } else { '47 GB of disk, 110 GB free while it builds' }
    Write-Say "Faster files are available ($gb): powershell -ExecutionPolicy Bypass -File .\install.ps1 -FastFiles" 'DarkCyan'
}

# ---------------------------------------------------------------------------------------------- Python (relay)
function Find-Python {
    $cands = @()
    if ($tc) { $cands += , @((Join-Path $tc 'venv\Scripts\python.exe')) }
    $cands += , @('py', '-3')
    $cands += , @('python')
    foreach ($c in $cands) {
        $exe = $c[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue) -and -not (Test-Path -LiteralPath $exe)) { continue }
        $pre = @($c | Select-Object -Skip 1)
        try {
            $v = & $exe @pre -c 'import sys; print(sys.version_info[0])' 2>$null
            if ($LASTEXITCODE -eq 0 -and "$v".Trim() -eq '3') {
                $full = $exe
                $cmd = Get-Command $exe -ErrorAction SilentlyContinue
                if ($cmd -and $cmd.Source) { $full = $cmd.Source }
                return , (@($full) + $pre)
            }
        } catch {}
    }
    return $null
}

# ---------------------------------------------------------------------------------------------- ports
function Test-PortFree([int]$p) {
    $l = $null
    try { $l = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, $p); $l.Start(); return $true }
    catch { return $false }
    finally { if ($l) { $l.Stop() } }
}
function Invoke-Local([string]$Url, [int]$TimeoutMs = 2000, [string]$Token = '', [string]$Key = '') {
    # GET on 127.0.0.1 without any proxy; returns @{ Status; Body } (Status 0 = no answer)
    try {
        $rq = [Net.HttpWebRequest]::Create($Url)
        $rq.Proxy = $null; $rq.Timeout = $TimeoutMs; $rq.ReadWriteTimeout = $TimeoutMs
        if ($Token) { $rq.Headers.Add('X-NC-Token', $Token) }
        if ($Key) { $rq.Headers.Add('Authorization', "Bearer $Key") }
        $rs = $rq.GetResponse()
        try { $sr = New-Object IO.StreamReader($rs.GetResponseStream()); return @{ Status = [int]$rs.StatusCode; Body = $sr.ReadToEnd() } }
        finally { $rs.Close() }
    } catch [Net.WebException] {
        $r = $_.Exception.Response
        if ($r) { try { $sr = New-Object IO.StreamReader($r.GetResponseStream()); return @{ Status = [int]$r.StatusCode; Body = $sr.ReadToEnd() } } finally { $r.Close() } }
        return @{ Status = 0; Body = '' }
    }
}
function Get-ServerToken([int]$p) {
    # The /api/ routes of the engine need a token that is new at each start. The engine writes it to data\run\server-<port>.json
    # (only this Windows account can read it) and deletes the file when it stops. '' = no such file.
    $d = Split-Path $engine
    if ((Split-Path $d -Leaf) -eq 'build') { $d = Split-Path $d }
    $d = Join-Path $d 'data'
    if ($EngineArgs -match '(^|\s)--data-dir\s+(\S+)') { $d = $Matches[2] }
    try { return [string]([IO.File]::ReadAllText((Join-Path $d "run\server-$p.json")) | ConvertFrom-Json).token } catch { return '' }
}
if ($Port -lt 1 -or $Port -gt 65534) { Stop-WithHint "-Port $Port is outside 1..65534." }
if (-not $PrintOnly -and -not $Console -and -not (Test-PortFree $Port)) {
    $h = Invoke-Local "http://127.0.0.1:$Port/health"
    if ($h.Status -eq 200 -and $h.Body -match '^\s*\{\s*"status"\s*:\s*"(ok|loading)"') {
        $v = if ($h.Body -match '"version"\s*:\s*(\{\s*"version"\s*:\s*)?"([^"]+)"') { " $($Matches[2])" } else { '' }
        # another installation than this one? (its programs say from which folder they run)
        $from = @(Get-Process -Name nc -ErrorAction SilentlyContinue | ForEach-Object { $_.Path } | Where-Object { $_ })
        if ($from.Count -and -not @($from | Where-Object { $_.StartsWith("$Root\", [StringComparison]::OrdinalIgnoreCase) }).Count) { $v += " of another folder ($($from[0]))" }
        if ($SelfTest) { Stop-WithHint "ChonkStream$v is already running at http://127.0.0.1:$Port/, so nothing was tested." 'Stop it (Ctrl+C in its window), then run  .\start.bat -SelfTest  again.' }
        Write-Say "ChonkStream$v is already running at http://127.0.0.1:$Port/ (in another window). Opening the chat page." 'Green'
        $noEffect = @($PSBoundParameters.Keys | Where-Object { $_ -notin 'Port', 'NoBrowser', 'Verbose' -and -not ($_ -eq 'ModelDir' -and $ModelDir -eq $saved.ModelDir) } | Sort-Object | ForEach-Object { "-$_" })
        if ($noEffect.Count) { Write-Say "It keeps the options it was started with: $($noEffect -join ', ') will count at the next start. Stop it first (Ctrl+C in its window), then run this again." 'Yellow' }
        if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port/" }
        exit 0
    }
    Stop-WithHint "Port $Port is used by another program." "Start with another port, for example:  .\start.ps1 -Port 8090"
}

# ---------------------------------------------------------------------------------------------- how the page is served
# 1. the engine serves web\chat.html itself (an engine with the --page option), 2. the Python relay serves it and
# forwards the API to the engine on the next port, 3. no Python: the engine's simpler built-in page.
$helpText = ''
if (Test-Path -LiteralPath $engine) { try { $helpText = (& $engine help 2>&1 | Out-String) } catch { $helpText = '' } }
$mode = 'builtin'
$py = $null
if ($helpText -match '--page FILE') { $mode = 'engine-page' }
else {
    $py = Find-Python
    if ($py -and (Test-Path -LiteralPath $RelayFile) -and (Test-Path -LiteralPath $PageFile)) { $mode = 'relay' }
}
$enginePort = $Port
if ($mode -eq 'relay') {
    $enginePort = $Port + 1
    while (-not $PrintOnly -and -not (Test-PortFree $enginePort) -and $enginePort -lt $Port + 20) { $enginePort++ }
}

# ---------------------------------------------------------------------------------------------- command lines
function Join-Args([string[]]$a) {
    ($a | ForEach-Object {
        if ($_ -match '[\s"]' -or $_ -eq '') { '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' } else { $_ }
    }) -join ' '
}
$common = @('--ckpt', $ModelDir)
if ($ramAmount -gt 0) { $common += @('--ram-gb', $ramAmount.ToString([Globalization.CultureInfo]::InvariantCulture)) }
if ($expArg) { $common += @('--expfile', $expArg) }
if ($UsageFile) { $common += @('--usage', $UsageFile) }
# An explicit --expfile PATH turns the engine's compact records (--expfile2) off unless --expfile2 is given: ask for the
# engine's own rule (auto) so that the second expert file is used with a remembered first one too. Not added when the
# binary has no --expfile2 option, or when -EngineArgs chooses the expert files itself.
$userExpOpt = [bool]($EngineArgs -match '(^|\s)--expfile2?(\s|$)')
if (($expArg -or $x2Env) -and -not $userExpOpt -and $helpText -match '--expfile2') { $common += @('--expfile2', 'auto') }
# -Profile: a named profile of nc.toml (the engine reads the file itself; options given here still win)
if ($Profile) {
    if ($helpText -match '--profile NAME') { $common += @('--profile', $Profile) }
    else { Write-Say "warning: this engine has no configuration profiles; -Profile $Profile is ignored (rebuild it with -Rebuild)." 'Yellow' }
}
# -EngineArgs: further engine options in one string, split at spaces (a value with a space cannot be passed this way)
if ($EngineArgs.Trim()) { $common += @($EngineArgs.Trim() -split '\s+') }
# Open to other computers only when -EngineArgs says so (--allow-remote --host 0.0.0.0). The engine then refuses to start without a
# good key. This window and the browser of this PC keep using 127.0.0.1, so no other address than 0.0.0.0 can be given here.
$openHost = '127.0.0.1'
if ($EngineArgs -match '(^|\s)--host\s+(\S+)') { $openHost = $Matches[2] }
if ($openHost -notin @('127.0.0.1', '0.0.0.0')) { Stop-WithHint "--host $openHost cannot be used with start.ps1: it needs the engine on 127.0.0.1 too." 'Give --host 0.0.0.0, or start nc.exe serve yourself.' }
if ($EngineArgs -match '(^|\s)--allow-remote(\s|$)' -and $mode -eq 'relay') { Stop-WithHint 'The chat page relay is for this computer only.' 'To open the engine to other computers, use an engine that serves the page itself (.\start.ps1 -Rebuild).' }
$serveArgs = @('serve') + $common + @('--host', $openHost, '--port', [string]$enginePort, '--quit-on-stdin')
if ($mode -eq 'engine-page') { $serveArgs += @('--page', $PageFile) }
$runArgs = @('run') + $common

$engineLog = Join-Path $LogDir 'engine.log'
$relayLog = Join-Path $LogDir 'relay.log'
$relayArgs = @()
if ($mode -eq 'relay') {
    $relayArgs = @($py | Select-Object -Skip 1) + @($RelayFile, '--port', [string]$Port, '--engine-port', [string]$enginePort, '--page', $PageFile,
                                                     '--log', $engineLog, '--quit-on-stdin', '--engine-pid', '{ENGINE_PID}')
}

if ($PrintOnly) {
    Write-Say 'Commands start.ps1 would run:' 'Cyan'
    if ($nvrtcEnv) { Write-Say ("  `$env:NC_NVRTC = '{0}'" -f $nvrtcEnv) }
    if ($x2Env) { Write-Say ("  `$env:NC_EXPFILE2 = '{0}'" -f $x2Env) }
    if ($Console) { Write-Say ('  & "{0}" {1}' -f $engine, (Join-Args $runArgs)); exit 0 }
    Write-Say ('  & "{0}" {1}' -f $engine, (Join-Args $serveArgs))
    if ($mode -eq 'relay') { Write-Say ('  & "{0}" {1}' -f $py[0], (Join-Args ($relayArgs -replace '\{ENGINE_PID\}', '<engine process id>'))) }
    Write-Say "  then open http://127.0.0.1:$Port/   (page served by: $mode)"
    exit 0
}

# ---------------------------------------------------------------------------------------------- console mode
New-Item -ItemType Directory -Force $LogDir | Out-Null
if ($nvrtcEnv) { $env:NC_NVRTC = $nvrtcEnv }
if ($Console) {
    Write-Say 'Loading the model (usually under a minute); then type your message and press Enter.' 'Cyan'
    Write-Say '  /reset = new conversation   /save FILE, /load FILE = keep a conversation   /exit or an empty line = quit' 'DarkGray'
    $x2Before = $env:NC_EXPFILE2
    if ($x2Env) { $env:NC_EXPFILE2 = $x2Env }
    & $engine @runArgs
    $runCode = $LASTEXITCODE
    $env:NC_EXPFILE2 = $x2Before
    exit $runCode
}

# ---------------------------------------------------------------------------------------------- processes
function Move-OldLog([string]$p) {
    if (Test-Path -LiteralPath $p) { Move-Item -LiteralPath $p -Destination ($p -replace '\.log$', '.prev.log') -Force }
}
function Start-Child([string]$Exe, [string[]]$ArgList, [string]$Log) {
    Move-OldLog $Log
    $psi = New-Object Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = Join-Args $ArgList
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true          # no console of its own: Ctrl+C here does not reach it, "quit" on stdin stops it
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = $psi.StandardErrorEncoding = New-Object Text.UTF8Encoding($false)      # what the engine writes, whatever the code page of this window
    $psi.WorkingDirectory = $Root
    if ($nvrtcEnv) { $psi.EnvironmentVariables['NC_NVRTC'] = $nvrtcEnv }
    if ($x2Env) { $psi.EnvironmentVariables['NC_EXPFILE2'] = $x2Env }
    $p = [Diagnostics.Process]::Start($psi)
    return [pscustomobject]@{ P = $p; Log = $Log; Err = $p.StandardError.ReadLineAsync(); Out = $p.StandardOutput.ReadLineAsync(); Lines = New-Object System.Collections.Generic.List[string] }
}
# Reads the lines a child has written so far (never blocks); returns them.
function Read-Child($c) {
    $got = @()
    if (-not $c) { return $got }
    foreach ($k in @('Err', 'Out')) {
        while ($c.$k -and $c.$k.IsCompleted) {
            $line = $c.$k.Result
            if ($null -eq $line) { $c.$k = $null; break }
            $got += $line
            if ($k -eq 'Err') { $c.Err = $c.P.StandardError.ReadLineAsync() } else { $c.Out = $c.P.StandardOutput.ReadLineAsync() }
        }
    }
    if ($got.Count) {
        [IO.File]::AppendAllText($c.Log, (($got -join "`r`n") + "`r`n"), [Text.Encoding]::UTF8)
        foreach ($l in $got) { $c.Lines.Add($l); if ($c.Lines.Count -gt 40) { $c.Lines.RemoveAt(0) } }
    }
    return $got
}
function Stop-Child($c, [int]$WaitSec, [string]$Name) {
    if (-not $c -or $c.P.HasExited) { return }
    try { $c.P.StandardInput.WriteLine('quit'); $c.P.StandardInput.Close() } catch {}
    $t0 = Get-Date
    while (-not $c.P.HasExited -and ((Get-Date) - $t0).TotalSeconds -lt $WaitSec) { [void](Read-Child $c); Start-Sleep -Milliseconds 100 }
    [void](Read-Child $c)
    if (-not $c.P.HasExited) {
        Write-Say "  $Name did not stop within $WaitSec s; ending it." 'Yellow'
        try { $c.P.Kill(); [void]$c.P.WaitForExit(5000) } catch {}
    }
}

# plain words for the engine's log lines
$script:phase = ''
function Show-EngineLine([string]$l) {
    if ($ShowLog) { Write-Host "    | $l" -ForegroundColor DarkGray }
    $say = ''; $color = 'Gray'
    if ($l -match '^dense weights:') { $say = 'Loading the model onto the GPU...' }
    elseif ($l -match '^engine: NVIDIA|^engine: (.+?), ([\d.]+) GB VRAM free') { if ($l -match ', ([\d.]+) GB VRAM free') { $say = "  GPU found, $($Matches[1]) GB of VRAM free." } }
    elseif ($l -match '^engine: loaded in ([\d.]+) s') { $say = "  dense part loaded in $($Matches[1]) s." }
    elseif ($l -match '^tiers: \d+ experts of .*RAM arena ([\d.]+) GB') { $say = "Loading the experts into VRAM and RAM (RAM given to experts: $($Matches[1]) GB)..." }
    elseif ($l -match '^tiers: expert file .* in use') { $say = '  using the expert file (faster SSD reads).' }
    elseif ($l -match '^tiers: expert file: none found') { $say = '  experts read from the model files (the small start).' }
    elseif ($l -match 'expert file (.+) not used: (.+?);') { $say = "  the expert file is not used: $($Matches[2]). The engine reads the model files instead (a little slower)."; $color = 'Yellow' }
    elseif ($l -match '^tiers: compact file .* in use') { $say = '  using the second expert file (compact records: more experts fit in RAM).' }
    elseif ($l -match 'compact file (.+) not used: (.+?);') { $say = "  the second expert file is not used: $($Matches[2]). The engine runs without it (a little slower)."; $color = 'Yellow' }
    elseif ($l -match 'compact file .*no longer used') { $say = '  the second expert file failed a read and is no longer used for this run (re-verify or rebuild it).'; $color = 'Yellow' }
    elseif ($l -match '^tiers: compact records: not used \(none found') { }                  # said above, before the start
    elseif ($l -match '^tiers: compact records: not used \((.+)\);') { $say = "  second expert file not used: $($Matches[1])."; $color = 'DarkGray' }
    elseif ($l -match 'expert file .*no longer used') { $say = '  the expert file failed a read and is no longer used for this run (rebuild or re-verify it).'; $color = 'Yellow' }
    elseif ($l -match '^tiers: loading experts (\d+)/(\d+)') { $pct = [int](100 * [double]$Matches[1] / [double]$Matches[2]); Write-Host ("`r  experts loaded: {0,3} %" -f $pct) -NoNewline; return }
    elseif ($l -match '^tiers: (\d+) experts in VRAM, (\d+) in RAM.*?, (\d+) on SSD') { Write-Host ''; $say = "  experts placed: $($Matches[1]) in VRAM, $($Matches[2]) in RAM, $($Matches[3]) read from the SSD when needed." }
    elseif ($l -match "^guess of the next block's experts: off \(no map") { $say = '  dist\experts-guess.bin is missing: the engine works without it, a little slower.'; $color = 'DarkGray' }
    elseif ($l -match '^library of routings: off \(no file') { $say = '  dist\experts-topics.bin is missing: the engine works without it, a little slower.'; $color = 'DarkGray' }
    elseif ($l -match '^warm-up token') { $say = 'Preparing the GPU kernels... done.' }
    elseif ($l -match '^serve: chatcmpl.*?(\d+) generated \((\d+) reasoning\) in ([\d.]+) s \(([\d.]+) tokens/s\)(, CANCELLED)?') {
        $say = '{0}  answered: {1} tokens ({2} thinking) in {3} s, {4} tokens/s{5}' -f (Get-Date -Format 'HH:mm'), $Matches[1], $Matches[2], $Matches[3], $Matches[4], $(if ($Matches[5]) { ', stopped by the user' } else { '' })
        $color = 'DarkGray'
    }
    elseif ($l -match 'cancelled during') { $say = (Get-Date -Format 'HH:mm') + '  stopped by the user while reading the prompt.'; $color = 'DarkGray' }
    elseif ($l -match '^fatal: (.*)') { $say = "Engine error: $($Matches[1])"; $color = 'Red' }
    elseif ($l -match '^warning: (.*)') { $say = "Engine warning: $($Matches[1])"; $color = 'Yellow' }
    if ($say) { Write-Host $say -ForegroundColor $color }
}
function Get-FailureHint([string[]]$lines, [int]$code) {
    $t = $lines -join "`n"
    if ($code -eq -1073741795) { return "The engine was built for another CPU. Rebuild it with the default portable target (`$env:NC_MARCH = 'x86-64-v3') or for this CPU (`$env:NC_MARCH = 'native'), then run  .\start.ps1 -Rebuild  ($Install, step 4)." }
    if ($t -match 'GPU out of memory') { return 'Not enough free VRAM. Close games, video or AI programs that use the GPU (see .\doctor.ps1), then start again.' }
    if ($t -match 'cannot pin the RAM arena') { return 'Not enough free RAM. Close large programs, or start with less RAM for the experts, for example:  .\start.ps1 -RamGB 8' }
    if ($t -match 'cannot allocate the RAM arena') { return 'Windows cannot give the engine enough memory: the page file is off or too small. Let Windows manage its size (or set at least 16 GB), or start with less RAM for the experts, for example:  .\start.ps1 -RamGB 8' }
    if ($t -match 'NVRTC not found|cannot load NVRTC') { return "The NVRTC library was not found: run tools\make_dist.ps1 or give -ToolchainDir ($Install, step 4)." }
    if ($t -match 'nvcuda\.dll not found') { return 'No NVIDIA driver found: install the current driver from nvidia.com.' }
    if ($t -match 'graphics card is too old') { return "This graphics card cannot run ChonkStream: a GeForce RTX 30 series, an RTX A series or a newer one is needed ($Install, step 1)." }
    if ($t -match 'CUDA error|NVRTC compile failed|nvrtc') { return 'The GPU driver refused the engine''s kernels: update the NVIDIA driver, then restart the PC if it persists.' }
    if ($t -match 'appears twice') { return "The model folder holds other weights beside the model: move every .safetensors file that is not one of the four consolidated-0000x-of-00004.safetensors out of it ($Install, step 2)." }
    if ($t -match 'checkpoint:|safetensors|params\.json|tekken') { return "The model files are incomplete or not the expected ones: run .\doctor.ps1 ($Install, step 2)." }
    if ($t -match 'It does not start like that|That needs --allow-remote and a key') { return "The engine does not open to other computers without a good key. In this window:  `$env:NC_API_KEY = & '$engine' newkey ; `$env:NC_API_KEY   (it shows the key), then the same command again. See docs\SECURITY-MODEL.md." }
    if ($t -match 'cannot listen|bind|address already in use|10048') { return 'The port is taken: start with another one, for example  .\start.ps1 -Port 8090' }
    if ($t -match 'scale byte|Tiers:|tier:') { return "The engine stopped in its expert manager: see logs\engine.log and the troubleshooting table of $Install." }
    return "See logs\engine.log and the troubleshooting table of $Install."
}

# ---------------------------------------------------------------------------------------------- self-test
# One short request through the same path as the chat page (streamed), then one that is cancelled after a few tokens:
# the engine must be idle again quickly. Returns 0 (pass) or 1.
function Invoke-SelfTest([string]$Base) {
    $fail = 0
    # with a key set, the engine asks for it on this computer too (the option wins over the variable, as in nc serve)
    $key = if ($EngineArgs -match '(^|\s)--api-key\s+(\S+)') { $Matches[2] } elseif ($env:NC_API_KEY) { $env:NC_API_KEY } else { '' }
    function Send-Chat([string]$Text, [int]$MaxTokens, [int]$AbortAfter) {
        $body = @{ messages = @(@{ role = 'user'; content = $Text }); stream = $true; stream_options = @{ include_usage = $true }
                   max_tokens = $MaxTokens; reasoning_effort = 'low'; temperature = 0.3 } | ConvertTo-Json -Depth 5 -Compress
        $bytes = [Text.Encoding]::UTF8.GetBytes($body)
        $rq = [Net.HttpWebRequest]::Create("${Base}v1/chat/completions")
        $rq.Method = 'POST'; $rq.ContentType = 'application/json'; $rq.Proxy = $null
        $rq.Timeout = 180000; $rq.ReadWriteTimeout = 180000; $rq.ContentLength = $bytes.Length
        if ($key) { $rq.Headers.Add('Authorization', "Bearer $key") }
        $t0 = Get-Date
        $s = $rq.GetRequestStream(); $s.Write($bytes, 0, $bytes.Length); $s.Close()
        $r = @{ Deltas = 0; Content = ''; Finish = ''; Usage = $null; Done = $false; FirstS = -1; TotalS = 0; Aborted = $false; Error = '' }
        try {
            $rs = $rq.GetResponse()
            $sr = New-Object IO.StreamReader($rs.GetResponseStream(), [Text.Encoding]::UTF8)
            while ($null -ne ($line = $sr.ReadLine())) {
                if (-not $line.StartsWith('data: ')) { continue }
                $d = $line.Substring(6)
                if ($d -eq '[DONE]') { $r.Done = $true; continue }
                $j = $d | ConvertFrom-Json
                if ($j.error) { $r.Error = $j.error.message; continue }
                if ($j.usage) { $r.Usage = $j.usage }
                if ($j.choices -and $j.choices.Count -gt 0) {
                    $c = $j.choices[0]
                    if ($c.finish_reason) { $r.Finish = $c.finish_reason }
                    if ($c.delta.content -or $c.delta.reasoning_content) {
                        $r.Deltas++
                        if ($r.FirstS -lt 0) { $r.FirstS = ((Get-Date) - $t0).TotalSeconds }
                        if ($c.delta.content) { $r.Content += $c.delta.content }
                    }
                }
                if ($AbortAfter -gt 0 -and $r.Deltas -ge $AbortAfter) { $r.Aborted = $true; $rq.Abort(); break }
            }
            if (-not $r.Aborted) { $rs.Close() }
        } catch { if (-not $r.Aborted) { $r.Error = $_.Exception.Message } }
        $r.TotalS = ((Get-Date) - $t0).TotalSeconds
        return $r
    }
    Write-Say 'Self-test 1: a short answer, streamed through the chat page''s address...' 'Cyan'
    $a = Send-Chat 'Say hello in five words.' 400 0
    $okA = (-not $a.Error) -and $a.Done -and $a.Deltas -gt 1 -and $a.FirstS -ge 0 -and $a.FirstS -lt $a.TotalS -and $a.Content.Trim()
    $tok = if ($a.Usage) { $a.Usage.completion_tokens } else { '?' }
    Write-Say ('  {0}: {1} deltas, first after {2:N2} s, end after {3:N2} s, {4} tokens, finish "{5}"{6}' -f $(if ($okA) { 'PASS' } else { 'FAIL' }), $a.Deltas, $a.FirstS, $a.TotalS, $tok, $a.Finish, $(if ($a.Error) { ", error: $($a.Error)" } else { '' })) $(if ($okA) { 'Green' } else { 'Red' })
    Write-Say ('  answer: {0}' -f $a.Content.Trim()) 'DarkGray'
    if (-not $okA) { $fail++ }

    Write-Say 'Self-test 2: a long answer cancelled after 5 tokens (the Stop button)...' 'Cyan'
    $b = Send-Chat 'Write a long story about a lighthouse keeper.' 400 5
    $tc0 = Get-Date
    $idle = $false
    while (((Get-Date) - $tc0).TotalSeconds -lt 10) {
        $h = Invoke-Local "${Base}health" 1000
        if ($h.Status -eq 200 -and $h.Body -match '"busy"\s*:\s*false') { $idle = $true; break }
        Start-Sleep -Milliseconds 25
    }
    $ms = [int](((Get-Date) - $tc0).TotalMilliseconds)
    $okB = $b.Aborted -and $idle
    Write-Say ('  {0}: cancelled after {1} deltas; the engine was idle again after {2} ms' -f $(if ($okB) { 'PASS' } else { 'FAIL' }), $b.Deltas, $ms) $(if ($okB) { 'Green' } else { 'Red' })
    if (-not $okB) { $fail++ }

    if ($helpText -match '--allow-host') {
        Write-Say 'Self-test 3: the tools and files of the server need its token...' 'Cyan'
        $no = Invoke-Local "${Base}api/tools" 2000 '' $key
        $yes = Invoke-Local "${Base}api/tools" 2000 (Get-ServerToken $enginePort) $key
        $okC = $no.Status -eq 403 -and $yes.Status -eq 200
        Write-Say ('  {0}: HTTP {1} without the token, {2} with the one of data\run' -f $(if ($okC) { 'PASS' } else { 'FAIL' }), $no.Status, $yes.Status) $(if ($okC) { 'Green' } else { 'Red' })
        if (-not $okC) { $fail++ }
    }
    foreach ($l in (Read-Child $script:eng)) { Show-EngineLine $l }
    if ($fail) { Write-Say "Self-test: $fail check(s) failed." 'Red'; return 1 }
    Write-Say 'Self-test: everything works.' 'Green'
    return 0
}

# ---------------------------------------------------------------------------------------------- start
$script:eng = $null; $script:rel = $null
# Exit code 3 = the engine lost the GPU (driver reset, device removed, sticky CUDA error) and asked to be started again.
# start.ps1 restarts it after 5 s, then 30 s, then 120 s, and gives up after 3 restarts in 10 minutes.
$script:restarts = New-Object System.Collections.Generic.List[datetime]
function Get-RestartDelay([int]$Code, [datetime]$Now = (Get-Date)) {
    # seconds to wait before the next restart, or -1 = do not restart
    if ($Code -ne 3) { return -1 }
    $recent = @($script:restarts | Where-Object { ($Now - $_).TotalMinutes -lt 10 })
    if ($recent.Count -ge 3) { return -1 }
    return @(5, 30, 120)[$recent.Count]
}
function Start-Engine {
    $script:eng = Start-Child $engine $serveArgs $engineLog
    if ($mode -eq 'relay') {
        Stop-Child $script:rel 5 'The relay'                # a restarted engine has a new process id
        $ra = $relayArgs -replace '\{ENGINE_PID\}', [string]$script:eng.P.Id
        $script:rel = Start-Child $py[0] $ra $relayLog
    }
}
# After the engine exited: 'restarted' (a new engine is loading), 'no' (not a restartable exit, or too many) or 'stop'.
function Restart-AfterLoss {
    $code = $script:eng.P.ExitCode
    $wait = Get-RestartDelay $code
    if ($wait -lt 0) {
        if ($code -eq 3) { Write-Say 'The engine lost the GPU 3 times in 10 minutes; not restarting it again. Restart the PC if the GPU keeps failing.' 'Red' }
        return 'no'
    }
    Write-Say ''
    Write-Say ("{0}  The engine lost the GPU (exit code 3); restarting it in {1} s (Q or Ctrl+C to stop)..." -f (Get-Date -Format 'HH:mm'), $wait) 'Yellow'
    $t0 = Get-Date
    while (((Get-Date) - $t0).TotalSeconds -lt $wait) {
        if (Test-StopKey) { return 'stop' }
        [void](Read-Child $script:rel)
        Start-Sleep -Milliseconds 200
    }
    $script:restarts.Add((Get-Date))
    Start-Engine
    return 'restarted'
}
# Waits until the engine answers /health: 'ready', 'exited' (the engine stopped), 'relay' (the relay stopped) or 'stop'.
function Wait-Ready {
    $eng = $script:eng
    $lastPoll = [datetime]::MinValue
    while ($true) {
        foreach ($l in (Read-Child $eng)) { Show-EngineLine $l; if ($l -match '^serve: http') { $lastPoll = [datetime]::MinValue } }
        [void](Read-Child $script:rel)
        if ($eng.P.HasExited) { Start-Sleep -Milliseconds 300; foreach ($l in (Read-Child $eng)) { Show-EngineLine $l }; return 'exited' }
        if ($script:rel -and $script:rel.P.HasExited) {
            [void](Read-Child $script:rel)
            Write-Say ('The chat page relay stopped: ' + (($script:rel.Lines | Select-Object -Last 3) -join ' ')) 'Red'
            return 'relay'
        }
        if (((Get-Date) - $lastPoll).TotalSeconds -ge 2) {
            $lastPoll = Get-Date
            $h = Invoke-Local "http://127.0.0.1:$enginePort/health" 1500
            # the engine answers while it loads: 200 with status loading (or error, just before it stops)
            if ($h.Status -eq 200 -and $h.Body -notmatch '^\s*\{\s*"status"\s*:\s*"(loading|error)"') { return 'ready' }
        }
        if (Test-StopKey) { Write-Say "`nStopping before the model finished loading..." 'Yellow'; return 'stop' }
        Start-Sleep -Milliseconds 150
    }
}
# Wait-Ready, then restarts after a device loss until ready: 0 = ready, otherwise the exit code of start.ps1 (-1 = stop).
function Wait-ReadyOrRestart {
    while ($true) {
        $w = Wait-Ready
        if ($w -eq 'ready') { return 0 }
        if ($w -eq 'stop') { return -1 }
        if ($w -eq 'relay') { return 1 }
        $r = Restart-AfterLoss
        if ($r -eq 'restarted') { continue }
        if ($r -eq 'stop') { return -1 }
        Write-Host ''
        Write-Say "The engine stopped while loading (exit code $($script:eng.P.ExitCode)). Its last lines:" 'Red'
        $script:eng.Lines | Select-Object -Last 12 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
        Write-Say (Get-FailureHint $script:eng.Lines $script:eng.P.ExitCode) 'Yellow'
        return 1
    }
}
function Invoke-Run {
    Write-Say ''
    Write-Say "ChonkStream: starting Mistral 5 Nano (model files: $ModelDir)" 'Cyan'
    Start-Engine
    $t0 = Get-Date
    $w = Wait-ReadyOrRestart
    if ($w -eq -1) { return 0 }
    if ($w -ne 0) { return $w }
    $secs = [int]((Get-Date) - $t0).TotalSeconds
    $url = "http://127.0.0.1:$Port/"
    if ($script:rel) {
        $h = Invoke-Local "${url}health" 3000
        if ($h.Status -ne 200) { Start-Sleep -Milliseconds 800; $h = Invoke-Local "${url}health" 3000 }
        if ($h.Status -ne 200) { Write-Say "The chat page relay does not answer on $url (see logs\relay.log)." 'Red'; return 1 }
    }
    Write-Say ''
    Write-Say "Ready after $secs s." 'Green'
    Write-Say "  Chat page:  $url" 'Green'
    Write-Say "  API (OpenAI-compatible, for other programs):  ${url}v1" 'DarkGray'
    if ($mode -eq 'builtin') { Write-Say '  (Python was not found: this is the engine''s simpler built-in page. Install Python 3 for the full page.)' 'DarkYellow' }
    if ($SelfTest) { Write-Say ''; return (Invoke-SelfTest $url) }
    Write-Say '  Keep this window open while you chat. Press Ctrl+C here (or close the window) to stop the engine.'
    Write-Say '  Press O to open the chat page again.' 'DarkGray'
    Write-Say ''
    if (-not $NoBrowser) { Start-Process $url }
    while ($true) {
        foreach ($l in (Read-Child $script:eng)) { Show-EngineLine $l }
        [void](Read-Child $script:rel)
        if ($script:eng.P.HasExited) {
            foreach ($l in (Read-Child $script:eng)) { Show-EngineLine $l }
            if ($script:eng.P.ExitCode -eq 3) {
                $r = Restart-AfterLoss
                if ($r -eq 'stop') { return 0 }
                if ($r -eq 'restarted') {
                    $w = Wait-ReadyOrRestart
                    if ($w -eq -1) { return 0 }
                    if ($w -ne 0) { return $w }
                    Write-Say ("{0}  The engine is ready again: {1}" -f (Get-Date -Format 'HH:mm'), $url) 'Green'
                    continue
                }
            }
            Write-Say "The engine stopped unexpectedly (exit code $($script:eng.P.ExitCode)). Its last lines:" 'Red'
            $script:eng.Lines | Select-Object -Last 12 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
            Write-Say (Get-FailureHint $script:eng.Lines $script:eng.P.ExitCode) 'Yellow'
            return 1
        }
        if ($script:rel -and $script:rel.P.HasExited) {
            Write-Say 'The chat page relay stopped unexpectedly; restarting it.' 'Yellow'
            $ra = $relayArgs -replace '\{ENGINE_PID\}', [string]$script:eng.P.Id
            $script:rel = Start-Child $py[0] $ra $relayLog
        }
        $k = Test-StopKey -Open $url
        if ($k) { return 0 }
        Start-Sleep -Milliseconds 200
    }
}
# Ctrl+C or Q: stop; O: open the page again. Ctrl+C arrives as a key because TreatControlCAsInput is set below.
function Test-StopKey([string]$Open = '') {
    try {
        while ([Console]::KeyAvailable) {
            $k = [Console]::ReadKey($true)
            if (($k.Key -eq 'C' -and ($k.Modifiers -band [ConsoleModifiers]::Control)) -or $k.Key -eq 'Q') { return $true }
            if ($Open -and $k.Key -eq 'O') { Start-Process $Open }
        }
    } catch {}
    return $false
}

$tcInput = $false
try { $tcInput = [Console]::TreatControlCAsInput; [Console]::TreatControlCAsInput = $true } catch {}
$exitCode = 1
try {
    $exitCode = @(Invoke-Run)[-1]
} finally {
    if ($script:eng -and -not $script:eng.P.HasExited) { Write-Say 'Stopping the ChonkStream engine (it saves its usage statistics)...' 'Cyan' }
    Stop-Child $script:rel 5 'The relay'
    Stop-Child $script:eng 75 'The engine'      # a job may wait for a tool server over HTTP (60 s by default)
    try { [Console]::TreatControlCAsInput = $tcInput } catch {}
    if ($script:eng) { Write-Say 'Stopped.' 'Cyan' }
}
exit $exitCode
