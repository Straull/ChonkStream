# update.ps1 - ChonkStream: updates this installation from a release ZIP, keeps the previous version for a rollback.
# It never downloads anything by itself: you give the ZIP, or you ask for a download explicitly with -Fetch.
#
#   powershell -ExecutionPolicy Bypass -File .\update.ps1 E:\ChonkStream-v1.6.0-win-x64.zip
#   powershell -ExecutionPolicy Bypass -File .\update.ps1 E:\ChonkStream-v1.6.0-win-x64.zip -DryRun
#   powershell -ExecutionPolicy Bypass -File .\update.ps1 -Rollback
#   powershell -ExecutionPolicy Bypass -File .\update.ps1 -Fetch -Version v1.6.0      downloads that release, then updates
#
# What it does, in order:
#  1. checks the ZIP against a checksum file when there is one: -Sums FILE, else SHA256SUMS (or SHA256SUMS.txt) in the
#     ZIP's folder, else <zip>.sha256 (the file the release workflow publishes beside the ZIP). A mismatch, or a checksum
#     file that does not list the ZIP, stops the update. Without any checksum file it shows the ZIP's SHA-256 and asks.
#  2. unpacks it into data\update-staging\ and checks that it is a ChonkStream release (prebuilt or source).
#  3. copies every file the new version replaces or removes into data\previous-version\ (one previous version is kept;
#     an older one there is replaced), then installs the new files.
#  4. migrates start.settings.json: every key and every remembered folder is kept; keys the new version adds get their
#     default; renames listed in the release's release.json (optional) are applied.
#  5. says what must be rebuilt or fetched again: the engine (source ZIP), NVRTC, either expert file after a format
#     change, the model after a revision change. It does none of it: it names the command.
# Never touched: the model, the expert files (data\*.ncx), session and conversation files, usage.bin, the kernel cache,
# logs, benchmark results, install.state.json, build\. Files of the ZIP at those places are left out and listed.
#
# -Rollback     puts back the version saved in data\previous-version\ (and the settings file as it was before the
#               update), removes the files the update added, then deletes that folder.
# -Fetch        downloads ChonkStream-<Version>-win-x64.zip and its .sha256 from the project's GitHub releases into
#               data\downloads\ (asks first; -Repo OWNER/NAME for a fork), then updates from it. -Version is required.
# An update that was cut (power, closed window) leaves files of both versions: the next run says so, and with the same ZIP
# it finishes the copy and keeps the first backup. A -Rollback that was cut, or could not put every file back, has to be
# finished (-Rollback again) before anything else: the backup is not touched until then.
# -DryRun       shows the plan and the rebuild notes, changes nothing. -Yes answers yes to every question.
# -Force        allows the same version again, an older version, a git checkout, or a checksum file without the ZIP.
# -Root DIR     the installation to update (default: the folder of this script).
[CmdletBinding(DefaultParameterSetName = 'Zip')]
param(
    [Parameter(ParameterSetName = 'Zip', Position = 0, Mandatory = $true)][string]$Zip,
    [Parameter(ParameterSetName = 'Zip')][string]$Sums = '',
    [Parameter(ParameterSetName = 'Fetch', Mandatory = $true)][switch]$Fetch,
    [Parameter(ParameterSetName = 'Fetch', Mandatory = $true)][string]$Version,
    [Parameter(ParameterSetName = 'Fetch')][string]$Repo = 'Straull/ChonkStream',
    [Parameter(ParameterSetName = 'Rollback', Mandatory = $true)][switch]$Rollback,
    [switch]$DryRun,
    [switch]$Yes,
    [switch]$Force,
    [string]$Root = ''
)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
if (-not $Root) { $Root = $PSScriptRoot }
# (.NET alone does not know the current folder of PowerShell)
try { $Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root) } catch { }
$Root = [IO.Path]::GetFullPath($Root).TrimEnd('\')
$DataDir = Join-Path $Root 'data'
$Staging = Join-Path $DataDir 'update-staging'
$Backup = Join-Path $DataDir 'previous-version'
$Manifest = Join-Path $DataDir 'installed-files.json'
$SettingsFile = Join-Path $Root 'start.settings.json'
$Marker = Join-Path $DataDir 'update-in-progress.json'      # there while files are being replaced: a stop in between leaves two versions mixed
$StateFile = Join-Path $Root 'install.state.json'
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Write-Say([string]$Text, [string]$Color = 'Gray') { Write-Host $Text -ForegroundColor $Color }
function Confirm-Step([string]$Question) {
    if ($Yes) { return $true }
    $a = Read-Host "$Question [y/N]"
    return ($a -match '^(y|yes|o|oui)$')
}
function Get-Sha([string]$Path) { return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant() }
function Format-Size([double]$b) {
    if ($b -ge 1e9) { return ('{0:N1} GB' -f ($b / 1e9)) }
    if ($b -ge 1e6) { return ('{0:N1} MB' -f ($b / 1e6)) }
    if ($b -ge 1e3) { return ('{0:N0} KB' -f ($b / 1e3)) }
    return ('{0:N0} B' -f $b)
}
function Test-EngineRunning {
    $r = @(Get-Process -Name nc, xf_expfile, xf_expfile2 -ErrorAction SilentlyContinue)
    if ($r.Count) {
        Write-Say ("ChonkStream is running ({0}, process {1}). Stop it first (Ctrl+C in its window), then run this again." -f (($r | ForEach-Object { $_.Name } | Sort-Object -Unique) -join ', '), (($r | ForEach-Object { $_.Id }) -join ', ')) 'Red'
        return $true
    }
    return $false
}
# the version of a tree: release.json "version", else the first "## x.y.z" heading of CHANGELOG.md
function Get-TreeVersion([string]$Dir) {
    $rj = Join-Path $Dir 'release.json'
    if (Test-Path -LiteralPath $rj) { try { $v = [string](Get-Content -LiteralPath $rj -Raw | ConvertFrom-Json).version; if ($v) { return $v.TrimStart('v') } } catch {} }
    $cl = Join-Path $Dir 'CHANGELOG.md'
    if (Test-Path -LiteralPath $cl) {
        foreach ($l in (Get-Content -LiteralPath $cl -TotalCount 200)) { if ($l -match '^##\s+v?(\d+(\.\d+){1,3}[A-Za-z0-9.-]*)') { return $Matches[1] } }
    }
    return ''
}
# the version of the sources in a folder ('' without sources): a release ZIP over them renews CHANGELOG.md, not them
function Get-SourceVersion([string]$Dir) {
    $h = Join-Path $Dir 'src\common\version.h'
    if ((Test-Path -LiteralPath $h) -and (Get-Content -LiteralPath $h -Raw) -match '#define\s+NC_VERSION\s+"([^"]+)"') { return $Matches[1] }
    return ''
}
function Compare-Version([string]$A, [string]$B) {
    # -1, 0, 1; unknown parts compare as equal
    $pa = @($A -split '[^0-9]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
    $pb = @($B -split '[^0-9]+' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
    for ($i = 0; $i -lt [math]::Max($pa.Count, $pb.Count); $i++) {
        $x = if ($i -lt $pa.Count) { $pa[$i] } else { 0 }; $y = if ($i -lt $pb.Count) { $pb[$i] } else { 0 }
        if ($x -lt $y) { return -1 }; if ($x -gt $y) { return 1 }
    }
    return 0
}

# Paths (relative, backslash, lower case for the test) that an update never writes, whatever the ZIP holds.
function Test-Protected([string]$Rel) {
    $r = $Rel.ToLowerInvariant()
    foreach ($p in @('start.settings.json', 'install.state.json', 'dist\usage.bin', 'build\usage.bin')) { if ($r -eq $p) { return $true } }
    foreach ($p in @('data\', 'dist\data\', 'logs\', 'models\', 'build\', 'sessions\', 'release\', 'bench\results\', 'bench\fidelity\results\', 'dist\kernel-cache\', '.git\')) { if ($r.StartsWith($p)) { return $true } }
    foreach ($p in @('*.ses', '*.nses', '*.ncx', '*.safetensors', '*tekken.json', '*usage*.bin', '*.part', 'nvrtc*.dll', '*\nvrtc*.dll')) { if ($r -like $p) { return $true } }
    return $false
}

# ---------------------------------------------------------------------------------------------- settings
$KnownSettings = [ordered]@{ ModelDir = ''; ExpertFile = ''; ExpertFile2 = ''; ToolchainDir = ''; SkipExpertFile2 = $false }
function Update-Settings([string]$NewTree, [switch]$Plan) {
    # returns a list of what changes; writes the file unless -Plan
    $notes = New-Object System.Collections.Generic.List[string]
    if (-not (Test-Path -LiteralPath $SettingsFile)) { $notes.Add('start.settings.json: not present (start.ps1 writes it at the first start); nothing to migrate'); return $notes }
    try { $cur = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $notes.Add('start.settings.json: not valid JSON; left as it is (start.ps1 -Forget removes it)'); return $notes }
    $o = [ordered]@{}
    foreach ($p in $cur.PSObject.Properties) { $o[$p.Name] = $p.Value }
    $rel = $null
    $rj = Join-Path $NewTree 'release.json'
    if (Test-Path -LiteralPath $rj) { try { $rel = Get-Content -LiteralPath $rj -Raw | ConvertFrom-Json } catch { $rel = $null } }
    if ($rel -and $rel.settings -and $rel.settings.rename) {
        foreach ($p in $rel.settings.rename.PSObject.Properties) {
            if ($o.Contains($p.Name) -and -not $o.Contains([string]$p.Value)) { $o[[string]$p.Value] = $o[$p.Name]; $o.Remove($p.Name); $notes.Add("start.settings.json: $($p.Name) renamed to $($p.Value) (value kept)") }
        }
    }
    $defaults = [ordered]@{}
    foreach ($k in $KnownSettings.Keys) { $defaults[$k] = $KnownSettings[$k] }
    if ($rel -and $rel.settings -and $rel.settings.defaults) { foreach ($p in $rel.settings.defaults.PSObject.Properties) { $defaults[$p.Name] = $p.Value } }
    foreach ($k in $defaults.Keys) { if (-not $o.Contains($k)) { $o[$k] = $defaults[$k]; $notes.Add("start.settings.json: new key $k = '$($defaults[$k])'") } }
    if ($notes.Count -eq 0) { $notes.Add('start.settings.json: already in the current form; every remembered folder kept'); return $notes }
    if (-not $Plan) { ($o | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8 }
    return $notes
}

# ---------------------------------------------------------------------------------------------- what must be rebuilt
function Get-ExpertHeader([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    try {
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try { $h = New-Object byte[] 32; $n = $fs.Read($h, 0, 32) } finally { $fs.Dispose() }
        if ($n -lt 12) { return $null }
        return [pscustomobject]@{ Magic = ([Text.Encoding]::ASCII.GetString($h, 0, 8)); Format = [BitConverter]::ToUInt32($h, 8); Unfinished = ([Text.Encoding]::ASCII.GetString($h, 24, 4) -ceq 'BUIL') }
    } catch { return $null }
}
function Get-ExpectedFormat([string]$Tree, [string]$JsonKey, [string]$Header, [int]$Known) {
    # release.json, else the FORMAT_VERSION constant of a source tree, else the format this script knows (1.1.0)
    $rj = Join-Path $Tree 'release.json'
    if (Test-Path -LiteralPath $rj) { try { $v = (Get-Content -LiteralPath $rj -Raw | ConvertFrom-Json).$JsonKey; if ($v) { return [pscustomobject]@{ Format = [int]$v; From = 'release.json' } } } catch {} }
    $h = Join-Path $Tree "src\expfile\$Header"
    if (Test-Path -LiteralPath $h) {
        $m = [regex]::Match((Get-Content -LiteralPath $h -Raw), 'FORMAT_VERSION\s*=\s*(\d+)')
        if ($m.Success) { return [pscustomobject]@{ Format = [int]$m.Groups[1].Value; From = "src\expfile\$Header" } }
    }
    return [pscustomobject]@{ Format = $Known; From = 'assumed (the release names no format)' }
}
function Get-PsVar([string]$File, [string]$Name) {
    if (-not (Test-Path -LiteralPath $File)) { return $null }
    $m = [regex]::Match((Get-Content -LiteralPath $File -Raw), '(?m)^\$' + $Name + '\s*=\s*(.+)$')
    if ($m.Success) { return $m.Groups[1].Value.Trim() }
    return $null
}
function Get-RebuildNotes([string]$NewTree, [string]$Kind) {
    $n = New-Object System.Collections.Generic.List[string]
    $saved = $null
    if (Test-Path -LiteralPath $SettingsFile) { try { $saved = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch {} }
    if ($Kind -eq 'source') { $n.Add('Engine: this is a source release. Rebuild it: .\start.bat -Rebuild (needs the toolchain; about 30 s).') }
    if ($Kind -eq 'prebuilt' -and (Test-Path -LiteralPath (Join-Path $Root 'build.ps1')) -and (Test-Path -LiteralPath (Join-Path $Root 'src'))) {
        $sv = Get-SourceVersion $Root
        $n.Add("Sources: this folder also holds the sources$(if ($sv) { " of $sv" }), and this ZIP has none: src\ and build.ps1 stay as they are. If you build the engine yourself, use the source ZIP of the new version instead (Code > Download ZIP). Do not run .\start.bat -Rebuild before that: it would bring the old engine back.")
    }
    # NVRTC: the DLL names the new installer expects, next to dist\nc.exe
    $newInst = Join-Path $NewTree 'install.ps1'
    $dll = Get-PsVar $newInst 'NvrtcDlls'
    if ($dll -and $Kind -eq 'prebuilt') {
        $names = @([regex]::Matches($dll, "'([^']+)'") | ForEach-Object { $_.Groups[1].Value })
        $miss = @($names | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Root "dist\$_")) })
        if ($miss.Count) { $n.Add("NVRTC: the new engine loads $($miss -join ', '), not in dist\. Run .\install.ps1: it fetches NVRTC (76 MB) and keeps the model and the expert files.") }
    }
    # model revision
    $rev = Get-PsVar $newInst 'HfRev'
    if ($rev -and (Test-Path -LiteralPath $StateFile)) {
        $rev = $rev.Trim("'", '"')
        try { $st = Get-Content -LiteralPath $StateFile -Raw | ConvertFrom-Json } catch { $st = $null }
        if ($st -and $st.revision -and $st.revision -ne $rev) { $n.Add("Model: the new version expects model revision $($rev.Substring(0, [math]::Min(12, $rev.Length))), this installation has $(([string]$st.revision).Substring(0, [math]::Min(12, ([string]$st.revision).Length))). Run .\install.ps1: it checks every model file and downloads only what changed. update.ps1 does not touch the model.") }
    }
    # expert files
    $e1 = if ($saved -and $saved.ExpertFile) { [string]$saved.ExpertFile } else { Join-Path $Root 'data\experts.ncx' }
    $e2 = if ($saved -and $saved.ExpertFile2) { [string]$saved.ExpertFile2 } else { Join-Path $Root 'data\experts2.ncx' }
    $x1 = Get-ExpectedFormat $NewTree 'expfile_format' 'expfile.h' 1
    $x2 = Get-ExpectedFormat $NewTree 'expfile2_format' 'expfile2.h' 2
    $h1 = Get-ExpertHeader $e1; $h2 = Get-ExpertHeader $e2
    $rebuild1 = $false
    if ($h1) {
        if ($h1.Magic -ne 'NCEXPREC' -or $h1.Format -ne $x1.Format) { $rebuild1 = $true; $n.Add("Expert file: $e1 has format $($h1.Format), the new engine reads format $($x1.Format) ($($x1.From)). The engine would run without it, slower. Delete it and run .\install.ps1 -FastFiles to build it again (49.6 GB, about 8.5 min on a fast NVMe).") }
        elseif ($h1.Unfinished) { $n.Add("Expert file: its build did not finish. .\install.ps1 -FastFiles goes on with it; deleting $e1 frees its space. The engine works without it, slower.") }
        else { $n.Add("Expert file: format $($h1.Format), still valid ($($x1.From)); kept.") }
    } else { $n.Add('Expert file: none (the small start); nothing to do. .\install.ps1 -FastFiles builds the two files that make generation faster, if you want them.') }
    if ($h2) {
        if ($h2.Magic -ne 'NCEXPRC2' -or $h2.Format -ne $x2.Format) { $n.Add("Second expert file: $e2 has format $($h2.Format), the new engine reads format $($x2.Format) ($($x2.From)). Delete it and run .\install.ps1 -FastFiles to build it again (46.5 GB).") }
        elseif ($rebuild1) { $n.Add("Second expert file: it is built from the first expert file, so it must be built again after it. Delete $e2 too before .\install.ps1 -FastFiles.") }
        elseif ($h2.Unfinished) { $n.Add("Second expert file: its build did not finish. .\install.ps1 -FastFiles goes on with it; deleting $e2 frees its space.") }
        else { $n.Add("Second expert file: format $($h2.Format), still valid ($($x2.From)); kept.") }
    }
    $n.Add('Kernel cache: the first start after the update compiles the GPU kernels once (a few seconds more); nothing to do.')
    $n.Add('Your chats: they are in dist\data\ (data\ with build\nc.exe) and are not touched; the settings of the chat page are in your browser.')
    return $n
}

# ---------------------------------------------------------------------------------------------- the ZIP
function Find-SumsFile([string]$ZipPath) {
    if ($Sums) { if (-not (Test-Path -LiteralPath $Sums)) { throw "checksum file not found: $Sums" }; return (Resolve-Path -LiteralPath $Sums).Path }
    $dir = Split-Path $ZipPath
    foreach ($c in @((Join-Path $dir 'SHA256SUMS'), (Join-Path $dir 'SHA256SUMS.txt'), "$ZipPath.sha256")) { if (Test-Path -LiteralPath $c) { return $c } }
    return ''
}
function Test-ZipChecksum([string]$ZipPath) {
    $sha = Get-Sha $ZipPath
    $leaf = Split-Path $ZipPath -Leaf
    $sf = Find-SumsFile $ZipPath
    if (-not $sf) {
        Write-Say "No checksum file (SHA256SUMS or $leaf.sha256) next to the ZIP. Its SHA-256 is" 'Yellow'
        Write-Say "  $sha" 'Yellow'
        Write-Say 'Compare it with the one on the release page before you go on.' 'Yellow'
        if ($DryRun) { return $true }
        return (Confirm-Step 'Go on without a checksum check?')
    }
    $want = $null
    foreach ($l in (Get-Content -LiteralPath $sf)) {
        $m = [regex]::Match($l, '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$')
        if ($m.Success -and ((Split-Path $m.Groups[2].Value -Leaf) -ieq $leaf)) { $want = $m.Groups[1].Value.ToLowerInvariant(); break }
    }
    if (-not $want) {
        $only = @(Get-Content -LiteralPath $sf | Where-Object { $_ -match '^\s*[0-9a-fA-F]{64}\s*$' })
        if ($only.Count -eq 1) { $want = $only[0].Trim().ToLowerInvariant() }
    }
    if (-not $want) {
        Write-Say "$sf does not list $leaf." 'Red'
        if ($Force) { Write-Say '-Force: going on without a checksum check.' 'Yellow'; return $true }
        return $false
    }
    if ($want -ne $sha) { Write-Say "SHA-256 mismatch for ${leaf}:`n  expected $want ($(Split-Path $sf -Leaf))`n  got      $sha`nThe ZIP is damaged or not the published one; nothing was changed." 'Red'; return $false }
    Write-Say "Checksum OK ($(Split-Path $sf -Leaf)): $sha" 'Green'
    return $true
}
function Expand-Release([string]$ZipPath) {
    if (Test-Path -LiteralPath $Staging) { Remove-Item -LiteralPath $Staging -Recurse -Force }
    New-Item -ItemType Directory -Force $Staging | Out-Null
    $z = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $names = @($z.Entries | Where-Object { $_.FullName -and -not $_.FullName.EndsWith('/') } | ForEach-Object { $_.FullName -replace '/', '\' })
        if ($names.Count -eq 0) { throw 'the ZIP is empty' }
        # a single top-level folder (GitHub "Download ZIP", or a hand-made ZIP) is stripped
        $prefix = ''
        $first = @($names | ForEach-Object { ($_ -split '\\')[0] } | Sort-Object -Unique)
        if ($first.Count -eq 1 -and -not ($names -contains $first[0])) { $prefix = $first[0] + '\' }
        $stageFull = [IO.Path]::GetFullPath($Staging) + '\'
        foreach ($e in $z.Entries) {
            if (-not $e.FullName -or $e.FullName.EndsWith('/')) { continue }
            $rel = $e.FullName -replace '/', '\'
            if ($prefix) { $rel = $rel.Substring($prefix.Length) }
            if (-not $rel) { continue }
            $dst = [IO.Path]::GetFullPath((Join-Path $Staging $rel))
            if (-not $dst.StartsWith($stageFull, [StringComparison]::OrdinalIgnoreCase)) { throw "the ZIP holds a path outside its folder: $($e.FullName)" }
            $dd = Split-Path $dst
            if (-not (Test-Path -LiteralPath $dd)) { New-Item -ItemType Directory -Force $dd | Out-Null }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true)
        }
    } finally { $z.Dispose() }
}
function Get-RelFiles([string]$Dir) {
    $full = [IO.Path]::GetFullPath($Dir).TrimEnd('\') + '\'
    return @(Get-ChildItem -LiteralPath $Dir -Recurse -File -Force | ForEach-Object { $_.FullName.Substring($full.Length) })
}
function Read-Manifest {
    if (-not (Test-Path -LiteralPath $Manifest)) { return $null }
    try { return (Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json) } catch { return $null }
}
function Write-Manifest([string]$Ver, [string[]]$Files) {
    $o = [ordered]@{ format = 'chonkstream-installed 1'; version = $Ver; written = (Get-Date).ToUniversalTime().ToString('o'); files = @($Files | Sort-Object) }
    if (-not (Test-Path -LiteralPath $DataDir)) { New-Item -ItemType Directory -Force $DataDir | Out-Null }
    [IO.File]::WriteAllText($Manifest, ($o | ConvertTo-Json -Depth 3), (New-Object Text.UTF8Encoding($false)))
}

# ---------------------------------------------------------------------------------------------- rollback
# start.settings.json as it was before the update, except the places and the port: they stay as they are now, because the big
# files may have been moved since then
function Restore-Settings([string]$Kept) {
    $old = $null; $now = $null; $differs = $false
    try { $old = Get-Content -LiteralPath $Kept -Raw | ConvertFrom-Json; $now = Get-Content -LiteralPath $SettingsFile -Raw -ErrorAction Stop | ConvertFrom-Json } catch { }
    if ($old -and $now) {
        foreach ($k in 'ModelDir', 'ExpertFile', 'ExpertFile2', 'ToolchainDir', 'Port') {
            if ($null -ne $now.$k -and [string]$now.$k -ne [string]$old.$k) { $old | Add-Member -NotePropertyName $k -NotePropertyValue $now.$k -Force; $differs = $true }
        }
    }
    if ($differs) { ($old | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8 } else { Copy-Item -LiteralPath $Kept -Destination $SettingsFile -Force }
}
function Invoke-Rollback {
    $rjf = Join-Path $Backup 'rollback.json'
    if (-not (Test-Path -LiteralPath $rjf)) { Write-Say "No previous version is kept ($rjf not found): nothing to roll back." 'Yellow'; exit 1 }
    $rb = Get-Content -LiteralPath $rjf -Raw | ConvertFrom-Json
    $files = Join-Path $Backup 'files'
    $added = @($rb.added | Where-Object { $_ }); $back = @(@($rb.replaced) + @($rb.removed) | Where-Object { $_ })
    Write-Say ''; Write-Say ("Roll back from {0} to {1} (update of {2})" -f $rb.to, $rb.from, $rb.date) 'Cyan'
    Write-Say ("  {0} file(s) put back, {1} file(s) the update added removed{2}" -f $back.Count, $added.Count, $(if ($rb.settings) { ', start.settings.json as it was before the update (the remembered folders stay as they are now)' } else { '' }))
    if ($DryRun) { foreach ($f in $back) { Write-Say "  restore $f" 'DarkGray' }; foreach ($f in $added) { Write-Say "  remove  $f" 'DarkGray' }; Write-Say 'Dry run: nothing changed.' 'Cyan'; exit 0 }
    if (Test-EngineRunning) { exit 1 }
    if (-not (Confirm-Step 'Roll back now?')) { Write-Say 'Nothing changed.'; exit 0 }
    # announced before the first file changes: if this is cut, start.ps1 and the next run say so, and the backup stays
    [IO.File]::WriteAllText($Marker, ([ordered]@{ rollback = $true; from = $rb.from; to = $rb.to; zip = '' } | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
    $bad = 0
    foreach ($f in $added) {
        if (Test-Protected $f) { continue }
        $p = Join-Path $Root $f
        if (Test-Path -LiteralPath $p) { try { Remove-Item -LiteralPath $p -Force } catch { $bad++; Write-Say "  cannot remove $p ($($_.Exception.Message))" 'Red' } }
    }
    foreach ($f in $back) {
        if (Test-Protected $f) { continue }
        $src = Join-Path $files $f; $dst = Join-Path $Root $f
        if (-not (Test-Path -LiteralPath $src)) { $bad++; Write-Say "  missing in the backup: $f" 'Red'; continue }
        $dd = Split-Path $dst; if (-not (Test-Path -LiteralPath $dd)) { New-Item -ItemType Directory -Force $dd | Out-Null }
        try { Copy-Item -LiteralPath $src -Destination $dst -Force } catch { $bad++; Write-Say "  cannot restore $dst ($($_.Exception.Message))" 'Red' }
    }
    $sb = Join-Path $Backup 'start.settings.json'
    if ($rb.settings -and (Test-Path -LiteralPath $sb)) { Restore-Settings $sb }
    $mb = Join-Path $Backup 'installed-files.json'
    if (Test-Path -LiteralPath $mb) { Copy-Item -LiteralPath $mb -Destination $Manifest -Force } elseif (Test-Path -LiteralPath $Manifest) { Remove-Item -LiteralPath $Manifest -Force }
    if ($bad) { Write-Say "$bad file(s) could not be restored; data\previous-version\ is kept so that you can run -Rollback again." 'Red'; exit 1 }
    if (Test-Path -LiteralPath $Marker) { Remove-Item -LiteralPath $Marker -Force }
    Remove-Item -LiteralPath $Backup -Recurse -Force
    Write-Say ("Rolled back to {0}. The model, the expert files and the conversations were not touched." -f $rb.from) 'Green'
    if ($rb.kind -eq 'source') { Write-Say 'This is a source installation: rebuild the engine with .\start.bat -Rebuild.' 'Yellow' }
    exit 0
}

# ---------------------------------------------------------------------------------------------- fetch (only when asked)
function Invoke-Fetch {
    if ($Version -notmatch '^[A-Za-z0-9._-]+$') { Write-Say "invalid -Version: $Version" 'Red'; exit 1 }
    if ($Repo -notmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') { Write-Say "invalid -Repo: $Repo (OWNER/NAME)" 'Red'; exit 1 }
    $name = "ChonkStream-$Version-win-x64.zip"
    $base = "https://github.com/$Repo/releases/download/$Version"
    $dl = Join-Path $DataDir 'downloads'
    Write-Say "Download from GitHub (nothing else is sent):" 'Cyan'
    Write-Say "  $base/$name"
    Write-Say "  $base/$name.sha256"
    Write-Say "  into $dl"
    if ($DryRun) { Write-Say 'Dry run: nothing downloaded.' 'Cyan'; exit 0 }
    if (-not (Confirm-Step 'Download these two files?')) { Write-Say 'Nothing downloaded.'; exit 0 }
    New-Item -ItemType Directory -Force $dl | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $zipPath = Join-Path $dl $name
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$name.sha256" -OutFile "$zipPath.sha256"
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$name" -OutFile "$zipPath.part"
        Move-Item -LiteralPath "$zipPath.part" -Destination $zipPath -Force
    } catch { Write-Say "Download failed: $($_.Exception.Message)" 'Red'; exit 1 }
    $script:Sums = "$zipPath.sha256"      # a fetched release must have its checksum
    return $zipPath
}

# ---------------------------------------------------------------------------------------------- update
function Invoke-Update([string]$ZipPath) {
    if (-not (Test-Path -LiteralPath $ZipPath -PathType Leaf)) { Write-Say "ZIP not found: $ZipPath" 'Red'; exit 1 }
    $ZipPath = (Resolve-Path -LiteralPath $ZipPath).Path
    if (-not (Test-Path -LiteralPath (Join-Path $Root 'start.ps1'))) { Write-Say "$Root is not a ChonkStream installation (no start.ps1)." 'Red'; exit 1 }
    if ((Test-Path -LiteralPath (Join-Path $Root '.git')) -and -not $Force) {
        Write-Say "$Root is a git checkout: update it with git pull (then .\start.bat -Rebuild). -Force updates it from the ZIP anyway." 'Yellow'; exit 1
    }
    if (-not $DryRun -and (Test-EngineRunning)) { exit 1 }
    Write-Say ''; Write-Say "ChonkStream update from $(Split-Path $ZipPath -Leaf)" 'Cyan'
    if (-not (Test-ZipChecksum $ZipPath)) { exit 1 }
    Expand-Release $ZipPath
    try {
        $kind = if (Test-Path -LiteralPath (Join-Path $Staging 'dist\nc.exe')) { 'prebuilt' } elseif ((Test-Path -LiteralPath (Join-Path $Staging 'build.ps1')) -and (Test-Path -LiteralPath (Join-Path $Staging 'src'))) { 'source' } else { '' }
        if (-not $kind -or -not (Test-Path -LiteralPath (Join-Path $Staging 'start.ps1'))) { Write-Say 'This ZIP is not a ChonkStream release (no start.ps1 with dist\nc.exe or with the sources).' 'Red'; exit 1 }
        $old = Get-TreeVersion $Root; $new = Get-TreeVersion $Staging
        if ($kind -eq 'source') { $sv = Get-SourceVersion $Root; if ($sv -and $old -and $sv -ne $old) { Write-Say "(the scripts here are of $old, the sources still of $sv)" 'Yellow'; $old = $sv } }
        Write-Say ("Installed: {0}   new: {1} ({2} release)" -f $(if ($old) { $old } else { 'unknown' }), $(if ($new) { $new } else { 'unknown' }), $kind)
        # an update that did not finish: only the same ZIP can go on, and the backup made then is the one to keep
        $resume = $false
        if (Test-Path -LiteralPath $Marker) {
            $mk = $null; try { $mk = Get-Content -LiteralPath $Marker -Raw | ConvertFrom-Json } catch { }
            if (Test-Path -LiteralPath (Join-Path $Backup 'rollback.json')) {
                if ($mk -and $mk.rollback -and -not $Force) { Write-Say ("The last -Rollback (to {0}) did not finish: this folder holds files of both versions. Finish it first with .\update.ps1 -Rollback, then update. If it cannot finish, this ZIP with -Force replaces what is there." -f $mk.from) 'Red'; exit 1 }
                if (-not ($mk -and $mk.rollback)) {
                    Write-Say ("The last update ({0} to {1}) did not finish: this folder holds files of both versions." -f $(if ($mk) { $mk.from }), $(if ($mk) { $mk.to })) 'Yellow'
                    if (-not $mk -or $mk.zip -ne (Get-Sha $ZipPath)) { Write-Say 'This is not the ZIP of that update. Go back first with .\update.ps1 -Rollback, or finish with that ZIP.' 'Red'; exit 1 }
                    Write-Say 'This run finishes it and keeps the backup made then. To go back instead: .\update.ps1 -Rollback' 'Yellow'
                }
            }
            $resume = -not ($mk -and $mk.rollback)
        }
        if ($old -and $new -and -not $resume) {
            $c = Compare-Version $new $old
            if ($c -eq 0 -and -not $Force) { Write-Say 'This version is already installed (-Force installs it again).' 'Yellow'; exit 0 }
            if ($c -lt 0 -and -not $Force) { Write-Say "The ZIP holds an older version. To go back after an update use -Rollback; -Force installs $new anyway." 'Yellow'; exit 1 }
        }
        # the plan
        $newFiles = @(Get-RelFiles $Staging)
        $skipped = @($newFiles | Where-Object { Test-Protected $_ })
        $newFiles = @($newFiles | Where-Object { -not (Test-Protected $_) })
        $replaced = New-Object System.Collections.Generic.List[string]
        $added = New-Object System.Collections.Generic.List[string]
        $same = 0
        foreach ($f in $newFiles) {
            $dst = Join-Path $Root $f
            if (-not (Test-Path -LiteralPath $dst -PathType Leaf)) { $added.Add($f); continue }
            $a = Get-Item -LiteralPath $dst; $b = Get-Item -LiteralPath (Join-Path $Staging $f)
            if ($a.Length -eq $b.Length -and (Get-Sha $a.FullName) -eq (Get-Sha $b.FullName)) { $same++ } else { $replaced.Add($f) }
        }
        $removed = New-Object System.Collections.Generic.List[string]
        $man = Read-Manifest
        $newSet = @{}; foreach ($f in $newFiles) { $newSet[$f.ToLowerInvariant()] = $true }
        if ($man) { foreach ($f in @($man.files)) { if ($f -and -not $newSet.ContainsKey(([string]$f).ToLowerInvariant()) -and -not (Test-Protected $f) -and (Test-Path -LiteralPath (Join-Path $Root $f) -PathType Leaf)) { $removed.Add([string]$f) } } }
        $bytes = [double]0; foreach ($f in @($replaced) + @($removed)) { $bytes += (Get-Item -LiteralPath (Join-Path $Root $f)).Length }
        Write-Say ("Plan: {0} file(s) replaced, {1} added, {2} removed (files of the previous version that the new one no longer has), {3} unchanged." -f $replaced.Count, $added.Count, $removed.Count, $same)
        if (-not $man) { Write-Say '  (no list of the files of the installed version: files the new version no longer has are left in place)' 'DarkGray' }
        foreach ($f in $replaced) { Write-Say "  replace $f" 'DarkGray' }
        foreach ($f in $added) { Write-Say "  add     $f" 'DarkGray' }
        foreach ($f in $removed) { Write-Say "  remove  $f" 'DarkGray' }
        if ($skipped.Count) { Write-Say ("  left out of the ZIP (never written by an update): {0}" -f ($skipped -join ', ')) 'Yellow' }
        $keepBackup = $resume -and (Test-Path -LiteralPath (Join-Path $Backup 'rollback.json'))
        if (-not $keepBackup) { Write-Say ("The previous version of these files ({0}) goes to data\previous-version\ for .\update.ps1 -Rollback{1}." -f (Format-Size $bytes), $(if (Test-Path -LiteralPath (Join-Path $Backup 'rollback.json')) { '; the older version kept there now is replaced' } else { '' })) }
        Write-Say ''; Write-Say 'Settings:' 'Cyan'
        foreach ($l in (Update-Settings $Staging -Plan)) { Write-Say "  $l" }
        Write-Say ''; Write-Say 'After the update:' 'Cyan'
        $notes = Get-RebuildNotes $Staging $kind
        foreach ($l in $notes) { Write-Say "  $l" }
        Write-Say 'Never touched: the model, the expert files, sessions and conversations, usage.bin, the kernel cache, logs.' 'DarkGray'
        if ($DryRun) { Write-Say ''; Write-Say 'Dry run: nothing changed.' 'Cyan'; exit 0 }
        if (-not (Confirm-Step "Update to $(if ($new) { $new } else { 'the new version' }) now?")) { Write-Say 'Nothing changed.'; exit 0 }

        # backup of the previous version (an update that is finished now has one already: its files were still the old ones)
        if (-not $keepBackup) {
        if (Test-Path -LiteralPath $Backup) { Remove-Item -LiteralPath $Backup -Recurse -Force }
        $bf = Join-Path $Backup 'files'
        New-Item -ItemType Directory -Force $bf | Out-Null
        foreach ($f in @($replaced) + @($removed)) {
            $d = Join-Path $bf $f; $dd = Split-Path $d
            if (-not (Test-Path -LiteralPath $dd)) { New-Item -ItemType Directory -Force $dd | Out-Null }
            Copy-Item -LiteralPath (Join-Path $Root $f) -Destination $d -Force
        }
        $hadSettings = Test-Path -LiteralPath $SettingsFile
        if ($hadSettings) { Copy-Item -LiteralPath $SettingsFile -Destination (Join-Path $Backup 'start.settings.json') -Force }
        if (Test-Path -LiteralPath $Manifest) { Copy-Item -LiteralPath $Manifest -Destination (Join-Path $Backup 'installed-files.json') -Force }
        $rb = [ordered]@{ format = 'chonkstream-rollback 1'; from = $old; to = $new; kind = $kind; date = (Get-Date).ToString('yyyy-MM-dd HH:mm')
                          replaced = @($replaced); added = @($added); removed = @($removed); settings = $hadSettings }
        [IO.File]::WriteAllText((Join-Path $Backup 'rollback.json'), ($rb | ConvertTo-Json -Depth 3), (New-Object Text.UTF8Encoding($false)))

        }

        # install
        [IO.File]::WriteAllText($Marker, ([ordered]@{ from = $(if ($keepBackup) { $mk.from } else { $old }); to = $new; zip = (Get-Sha $ZipPath) } | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
        $failed = $null
        try {
            foreach ($f in @($replaced) + @($added)) {
                $dst = Join-Path $Root $f; $dd = Split-Path $dst
                if (-not (Test-Path -LiteralPath $dd)) { New-Item -ItemType Directory -Force $dd | Out-Null }
                Copy-Item -LiteralPath (Join-Path $Staging $f) -Destination $dst -Force
            }
            foreach ($f in $removed) { Remove-Item -LiteralPath (Join-Path $Root $f) -Force }
        } catch { $failed = $_.Exception.Message }
        if ($failed) {
            Write-Say "The update failed: $failed" 'Red'
            Write-Say 'Putting the previous version back...' 'Yellow'
            $script:Yes = $true
            Invoke-Rollback
        }
        $null = Update-Settings $Staging
        Write-Manifest $new $newFiles
        Remove-Item -LiteralPath $Marker -Force
        Write-Say ''; Write-Say ("Updated to {0}. Back to {1}: .\update.ps1 -Rollback" -f $(if ($new) { $new } else { 'the new version' }), $(if ($old) { $old } else { 'the previous version' })) 'Green'
        $todo = @($notes | Where-Object { $_ -cmatch 'Rebuild|Run \.\\install|Delete' })
        if ($todo.Count) { Write-Say 'To do now:' 'Yellow'; foreach ($l in $todo) { Write-Say "  $l" 'Yellow' } }
    } finally {
        if (Test-Path -LiteralPath $Staging) { Remove-Item -LiteralPath $Staging -Recurse -Force -ErrorAction SilentlyContinue }
    }
    exit 0
}

switch ($PSCmdlet.ParameterSetName) {
    'Rollback' { Invoke-Rollback }
    'Fetch' { $z = Invoke-Fetch; Invoke-Update $z }
    default { Invoke-Update $Zip }
}
