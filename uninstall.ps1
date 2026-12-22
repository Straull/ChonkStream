# uninstall.ps1 - ChonkStream: removes what you choose, group by group, and shows the size of each group first.
# ChonkStream installs nothing in Windows (no service, no registry entry, no system setting): uninstalling is deleting
# files. The model and your conversations are kept unless you name them.
#
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1                       sizes, then one question per group
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -DryRun               sizes and the files of each group only
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -Remove Program -Yes  engine, toolchain, kernel cache, expert files
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -Remove Engine,KernelCache
#
# Groups:
#   Engine       the project folder: programs, scripts, chat page, documents, logs, benchmark results, remembered
#                settings, installer state, update backups. In a git checkout only the build outputs and local files
#                go (the sources stay). What other kept groups have inside the folder stays.
#   Toolchain    the build tools (only present when built from source)
#   KernelCache  the compiled GPU kernels (compiled again at the next start)
#   ExpertFiles  data\experts.ncx and data\experts2.ncx (or where start.settings.json says), with their hash lists
#   Sessions     the data folder of nc serve (data\ next to nc.exe or in the project folder: chats, attachments, snapshots,
#                recorded runs, jobs, recordings, logs, tool and MCP settings), your saved session files (*.ses, *.nses in the
#                project folder and sessions\) and the learnt usage statistics (usage.bin). Kept unless named. A data folder
#                given with --data-dir outside the project folder is never touched.
#   Model        the model files, in the model folder (only the files of the release; other files there stay). Kept
#                unless named.
# Program = Engine, Toolchain, KernelCache, ExpertFiles.
# -Remove G1,G2  removes these groups (asks once, -Yes skips the question). Without -Remove: one question per group.
# -DryRun        shows what would be deleted, deletes nothing.  -List  shows every file of each group with -DryRun.
# Other options: -ModelDir, -ExpertFile, -ExpertFile2, -ToolchainDir (as for doctor.ps1), -Root DIR (advanced).
# The chat page keeps its conversation in your browser: delete it there (Settings > Delete the saved conversation), or
# clear the site data of 127.0.0.1 in the browser.
[CmdletBinding()]
param(
    [string[]]$Remove = @(),
    [switch]$DryRun,
    [switch]$List,
    [switch]$Yes,
    [string]$ModelDir = '',
    [string]$ExpertFile = '',
    [string]$ExpertFile2 = '',
    [string]$ToolchainDir = '',
    [string]$Root = ''
)
$ErrorActionPreference = 'Continue'
if (-not $Root) { $Root = $PSScriptRoot }
$Root = [IO.Path]::GetFullPath($Root).TrimEnd('\')
$SettingsFile = Join-Path $Root 'start.settings.json'

# ---------------------------------------------------------------------------------------------- where things are
$saved = $null
if (Test-Path -LiteralPath $SettingsFile) { try { $saved = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $saved = $null } }
function Select-First([string[]]$Values) { foreach ($v in $Values) { if ($v) { return $v } }; return '' }
$ModelDir = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT)
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$e1 = if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $env:NC_EXPFILE } else { '' }
$e2 = if ($env:NC_EXPFILE2 -and $env:NC_EXPFILE2 -ne 'off') { $env:NC_EXPFILE2 } else { '' }
$ExpertFile = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $e1, (Join-Path $Root 'data\experts.ncx'))
$ExpertFile2 = Select-First @($ExpertFile2, $(if ($saved) { $saved.ExpertFile2 }), $e2, (Join-Path $Root 'data\experts2.ncx'))
function Get-Full([string]$p) { if (-not $p) { return '' }; try { return [IO.Path]::GetFullPath($p).TrimEnd('\') } catch { return '' } }
$ModelDir = Get-Full $ModelDir; $ToolchainDir = Get-Full $ToolchainDir; $ExpertFile = Get-Full $ExpertFile; $ExpertFile2 = Get-Full $ExpertFile2
$IsGit = Test-Path -LiteralPath (Join-Path $Root '.git')

# the model files as released (names read from install.ps1, so that both stay in step)
$ModelNames = @()
$inst = Join-Path $Root 'install.ps1'
if (Test-Path -LiteralPath $inst) { $ModelNames = @([regex]::Matches((Get-Content -LiteralPath $inst -Raw), "Name = '([^']+)';\s*Size = \[long\]") | ForEach-Object { $_.Groups[1].Value }) }
if ($ModelNames.Count -eq 0) { $ModelNames = @('consolidated-00001-of-00004.safetensors', 'consolidated-00002-of-00004.safetensors', 'consolidated-00003-of-00004.safetensors', 'consolidated-00004-of-00004.safetensors', 'consolidated.safetensors.index.json', 'params.json', 'tekken.json') }

function Format-Size([double]$b) {
    if ($b -ge 1e9) { return ('{0:N1} GB' -f ($b / 1e9)) }
    if ($b -ge 1e6) { return ('{0:N1} MB' -f ($b / 1e6)) }
    if ($b -ge 1e3) { return ('{0:N0} KB' -f ($b / 1e3)) }
    return ('{0:N0} B' -f $b)
}
function Get-FilesUnder([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return @() }
    $it = Get-Item -LiteralPath $Path -Force
    if (-not $it.PSIsContainer) { return @($it.FullName) }
    try { return @([IO.Directory]::EnumerateFiles($it.FullName, '*', [IO.SearchOption]::AllDirectories)) } catch { return @() }
}
function Test-Under([string]$Path, [string]$Dir) { return ($Dir -and ($Path -ieq $Dir -or $Path.StartsWith($Dir + '\', [StringComparison]::OrdinalIgnoreCase))) }

# Folders that are never deleted as a whole, whatever the settings say (a wrong ToolchainDir or ModelDir).
function Test-UnsafeDir([string]$Dir) {
    if (-not $Dir) { return $true }
    if ($Dir.Length -le 3) { return $true }                                               # a drive root
    foreach ($v in @($env:USERPROFILE, $env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:ProgramData, $env:LOCALAPPDATA, $env:APPDATA,
                     $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE 'Downloads' }), $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE 'Documents' }),
                     $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE 'Desktop' }))) {
        if ($v -and $Dir -ieq ([IO.Path]::GetFullPath($v).TrimEnd('\'))) { return $true }
    }
    return $false
}

# ---------------------------------------------------------------------------------------------- the groups
function Get-Groups {
    $g = [ordered]@{}
    function New-Group($Key, $Title, $Default, $Note) { return [pscustomobject]@{ Key = $Key; Title = $Title; Default = $Default; Note = $Note; Files = New-Object System.Collections.Generic.List[string]; Dirs = New-Object System.Collections.Generic.List[string]; Where = '' } }

    $g.KernelCache = New-Group 'KernelCache' 'Kernel cache' $true 'compiled again at the next start (a few seconds)'
    $kc = @((Join-Path $Root 'dist\kernel-cache'), (Join-Path $Root 'build\kernel-cache'))
    if ($env:LOCALAPPDATA) { $kc += (Join-Path $env:LOCALAPPDATA 'ChonkStream\kernel-cache') }
    foreach ($d in $kc) { if (Test-Path -LiteralPath $d) { foreach ($f in (Get-FilesUnder $d)) { $g.KernelCache.Files.Add($f) }; $g.KernelCache.Dirs.Add($d) } }
    $g.KernelCache.Where = ($g.KernelCache.Dirs -join '; ')

    $g.ExpertFiles = New-Group 'ExpertFiles' 'Expert files' $true 'install.ps1 builds them again from the model (several minutes each)'
    foreach ($x in @($ExpertFile, $ExpertFile2)) {
        foreach ($f in @($x, "$x.sha256.json", "$x.part", "$x.sha256.json.tmp")) { if ($x -and (Test-Path -LiteralPath $f -PathType Leaf)) { $g.ExpertFiles.Files.Add($f) } }
    }
    $g.ExpertFiles.Where = (@($ExpertFile, $ExpertFile2) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }) -join '; '

    $g.Sessions = New-Group 'Sessions' 'Sessions and conversations' $false 'your chats, recorded runs, settings, saved sessions and the learnt usage statistics: NOT regenerable'
    foreach ($d in @($Root, (Join-Path $Root 'sessions'))) {
        if (-not (Test-Path -LiteralPath $d)) { continue }
        $rec = ($d -ne $Root)
        foreach ($f in @(Get-ChildItem -LiteralPath $d -File -Recurse:$rec -Force -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.ses', '.nses' })) { $g.Sessions.Files.Add($f.FullName) }
    }
    foreach ($d in @((Join-Path $Root 'dist'), (Join-Path $Root 'build'))) {
        if (Test-Path -LiteralPath $d) { foreach ($f in @(Get-ChildItem -LiteralPath $d -File -Force -Filter '*usage*.bin' -ErrorAction SilentlyContinue)) { $g.Sessions.Files.Add($f.FullName) } }
    }
    # everything in a data folder is the user's, except what the installer keeps there
    foreach ($d in @((Join-Path $Root 'data'), (Join-Path $Root 'dist\data'))) {
        if (-not (Test-Path -LiteralPath $d -PathType Container)) { continue }
        foreach ($f in (Get-FilesUnder $d)) {
            $rel = $f.Substring($d.Length + 1)
            if ($rel -match '^(previous-version|update-staging|downloads)\\' -or $rel -match '^(model\.sha256\.json|installed-files\.json)$' -or $rel -match '^[^\\]*\.ncx(\..*)?$') { continue }
            $g.Sessions.Files.Add($f)
        }
        foreach ($s in @(Get-ChildItem -LiteralPath $d -Directory -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin 'previous-version', 'update-staging', 'downloads' })) { $g.Sessions.Dirs.Add($s.FullName) }
    }
    if (Test-Path -LiteralPath (Join-Path $Root 'sessions')) { $g.Sessions.Dirs.Add((Join-Path $Root 'sessions')) }
    $g.Sessions.Where = "$Root (data\, dist\data\, *.ses, *.nses, sessions\, usage.bin)"

    $g.Model = New-Group 'Model' 'Model' $false 'install.ps1 downloads it again (63.3 GB)'
    if ($ModelDir -and (Test-Path -LiteralPath $ModelDir -PathType Container)) {
        foreach ($n in $ModelNames) { foreach ($f in @((Join-Path $ModelDir $n), (Join-Path $ModelDir "$n.part"))) { if (Test-Path -LiteralPath $f -PathType Leaf) { $g.Model.Files.Add($f) } } }
        $g.Model.Dirs.Add($ModelDir)       # removed only when empty afterwards
        $g.Model.Where = $ModelDir
    }

    $g.Toolchain = New-Group 'Toolchain' 'Toolchain' $true 'install.ps1 downloads it again (about 1 GB); only needed to build the engine'
    $tcOk = $ToolchainDir -and (Test-Path -LiteralPath $ToolchainDir -PathType Container) -and -not (Test-UnsafeDir $ToolchainDir) -and -not ($Root -ieq $ToolchainDir) -and -not (Test-Under $Root $ToolchainDir) -and
            ((Test-Path -LiteralPath (Join-Path $ToolchainDir 'llvm-mingw')) -or (Test-Path -LiteralPath (Join-Path $ToolchainDir 'nvrtc')) -or ((Split-Path $ToolchainDir -Leaf) -match 'nc-tc'))
    if ($tcOk) { foreach ($f in (Get-FilesUnder $ToolchainDir)) { $g.Toolchain.Files.Add($f) }; $g.Toolchain.Dirs.Add($ToolchainDir); $g.Toolchain.Where = $ToolchainDir }
    elseif ($ToolchainDir -and (Test-Path -LiteralPath $ToolchainDir)) { $g.Toolchain.Note = "$ToolchainDir does not look like the toolchain (no llvm-mingw or nvrtc folder): not deleted here" }

    # Engine: the rest of the project folder (computed against the other groups when they are kept)
    $g.Engine = New-Group 'Engine' 'Engine (project folder)' $true $(if ($IsGit) { 'a git checkout: only build outputs and local files; the sources stay' } else { 'the release ZIP or the repository puts it back' })
    $g.Engine.Where = $Root
    if ($IsGit) {
        $cands = @('build', 'dist', 'logs', 'bench\results', 'bench\fidelity\results', 'start.settings.json', 'install.state.json', 'data\model.sha256.json', 'data\previous-version', 'data\update-staging', 'data\downloads', 'data\installed-files.json', 'models') | ForEach-Object { Join-Path $Root $_ }
        foreach ($c in $cands) { foreach ($f in (Get-FilesUnder $c)) { $g.Engine.Files.Add($f) } }
        foreach ($c in $cands) { if (Test-Path -LiteralPath $c -PathType Container) { $g.Engine.Dirs.Add($c) } }
    } else {
        foreach ($f in (Get-FilesUnder $Root)) { $g.Engine.Files.Add($f) }
        $g.Engine.Dirs.Add($Root)
    }
    return $g
}

# A file of the Engine group that belongs to another group stays with that group.
function Get-EngineFiles($Groups) {
    $other = @{}
    foreach ($k in @('KernelCache', 'ExpertFiles', 'Sessions', 'Model', 'Toolchain')) { foreach ($f in $Groups[$k].Files) { $other[$f.ToLowerInvariant()] = $true } }
    $model = if ($ModelDir -and (Test-Under $ModelDir $Root)) { $ModelDir } else { '' }
    $tc = if ($ToolchainDir -and (Test-Under $ToolchainDir $Root)) { $ToolchainDir } else { '' }
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($f in $Groups.Engine.Files) {
        if ($other.ContainsKey($f.ToLowerInvariant())) { continue }
        if ($model -and (Test-Under $f $model)) { continue }                # other files in a model folder inside the project
        if ($tc -and (Test-Under $f $tc)) { continue }
        $out.Add($f)
    }
    return ,$out
}
function Get-GroupBytes($Files) { $s = [double]0; foreach ($f in $Files) { try { $s += (New-Object IO.FileInfo $f).Length } catch {} }; return $s }

# ---------------------------------------------------------------------------------------------- main
$groups = Get-Groups
$groups.Engine.Files = Get-EngineFiles $groups
$order = @('Engine', 'Toolchain', 'KernelCache', 'ExpertFiles', 'Sessions', 'Model')

Write-Host ''; Write-Host "ChonkStream uninstall ($Root)" -ForegroundColor Cyan; Write-Host ''
foreach ($k in $order) {
    $gr = $groups[$k]
    $b = Get-GroupBytes $gr.Files
    $tag = if ($gr.Default) { '' } else { '  (kept unless named)' }
    Write-Host ('  {0,-12} {1,-28} {2,10}  {3} file(s){4}' -f $k, $gr.Title, (Format-Size $b), $gr.Files.Count, $tag) -ForegroundColor $(if ($gr.Default) { 'Gray' } else { 'White' })
    if ($gr.Where) { Write-Host ('  {0,-12} {1}' -f '', $gr.Where) -ForegroundColor DarkGray }
    Write-Host ('  {0,-12} {1}' -f '', $gr.Note) -ForegroundColor DarkGray
}
Write-Host ''
Write-Host '  The chat page keeps its conversation in your browser: delete it there (Settings > Delete the saved conversation).' -ForegroundColor DarkGray

# which groups
$want = New-Object System.Collections.Generic.List[string]
if ($Remove.Count) {
    foreach ($r in @($Remove | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })) {        # "A,B" arrives as one string with -File
        if ($r -ieq 'Program') { foreach ($k in @('Engine', 'Toolchain', 'KernelCache', 'ExpertFiles')) { if (-not $want.Contains($k)) { $want.Add($k) } }; continue }
        $k = $order | Where-Object { $_ -ieq $r } | Select-Object -First 1
        if (-not $k) { Write-Host "Unknown group '$r'. Known: $($order -join ', '), Program." -ForegroundColor Red; exit 1 }
        if (-not $want.Contains($k)) { $want.Add($k) }
    }
} elseif ($DryRun) {
    foreach ($k in $order) { if ($groups[$k].Default) { $want.Add($k) } }
    Write-Host ''; Write-Host 'Dry run without -Remove: showing the groups removed by default (Program). Sessions and Model need to be named.' -ForegroundColor DarkGray
} elseif ($Yes) {
    Write-Host 'Name the groups to remove with -Remove (for example -Remove Program) when you use -Yes.' -ForegroundColor Red; exit 1
} else {
    Write-Host ''
    foreach ($k in $order) {
        $gr = $groups[$k]
        if ($gr.Files.Count -eq 0 -and $gr.Dirs.Count -eq 0) { continue }
        $def = if ($gr.Default) { 'y/N' } else { 'y/N, kept by default' }
        $a = Read-Host ("Remove {0} ({1})? [{2}]" -f $gr.Title, (Format-Size (Get-GroupBytes $gr.Files)), $def)
        if ($a -match '^(y|yes|o|oui)$') { $want.Add($k) }
    }
}
if ($want.Count -eq 0) { Write-Host 'Nothing chosen; nothing deleted.'; exit 0 }

# a removed Engine group takes the files of kept groups that live inside it only when those groups are removed too
$del = New-Object System.Collections.Generic.List[string]
foreach ($k in $want) { foreach ($f in $groups[$k].Files) { $del.Add($f) } }
$total = Get-GroupBytes $del
Write-Host ''
Write-Host ("To delete: {0} ({1}, {2} file(s))." -f ($want -join ', '), (Format-Size $total), $del.Count) -ForegroundColor Cyan
if ($want.Contains('Sessions')) { Write-Host '  Sessions: your chats, recorded runs, settings, saved sessions and the learnt usage statistics cannot be regenerated.' -ForegroundColor Yellow }
if ($want.Contains('Model')) { Write-Host '  Model: 63.3 GB to download again if you reinstall.' -ForegroundColor Yellow }
if ($want.Contains('Toolchain') -and -not $want.Contains('Engine') -and -not (Test-Path -LiteralPath (Join-Path $Root 'dist\nc.exe'))) { Write-Host '  Note: there is no dist\nc.exe: without the toolchain the engine cannot be rebuilt or run from build\.' -ForegroundColor Yellow }
$keptInside = @($order | Where-Object { -not $want.Contains($_) -and $_ -ne 'Engine' -and $groups[$_].Files.Count -and @($groups[$_].Files | Where-Object { Test-Under $_ $Root }).Count })
if ($want.Contains('Engine') -and $keptInside.Count) { Write-Host ("  Kept inside the project folder: {0} (the folder stays with them)." -f ($keptInside -join ', ')) -ForegroundColor DarkGray }
if ($DryRun) {
    if ($List) { foreach ($f in $del) { Write-Host "  $f" -ForegroundColor DarkGray } }
    Write-Host 'Dry run: nothing deleted.' -ForegroundColor Cyan; exit 0
}
$run = @(Get-Process -Name nc, xf_expfile, xf_expfile2 -ErrorAction SilentlyContinue)
if ($run.Count) { Write-Host ("ChonkStream is running (process {0}). Stop it first (Ctrl+C in its window), then run this again." -f (($run | ForEach-Object { $_.Id }) -join ', ')) -ForegroundColor Red; exit 1 }
if (-not $Yes) {
    $a = Read-Host 'Delete these files now? This cannot be undone. [y/N]'
    if ($a -notmatch '^(y|yes|o|oui)$') { Write-Host 'Nothing deleted.'; exit 0 }
}

# delete files, then the folders of the removed groups that are left empty (deepest first)
$failed = 0; $freed = [double]0
foreach ($f in $del) {
    try { $len = (New-Object IO.FileInfo $f).Length; Remove-Item -LiteralPath $f -Force -ErrorAction Stop; $freed += $len } catch { $failed++; Write-Host "  could not delete $f ($($_.Exception.Message))" -ForegroundColor Red }
}
$dirs = New-Object System.Collections.Generic.List[string]
foreach ($k in $want) { foreach ($d in $groups[$k].Dirs) { if ($k -eq 'Model') { $dirs.Add($d); continue }; if (Test-Path -LiteralPath $d -PathType Container) { foreach ($s in @([IO.Directory]::EnumerateDirectories($d, '*', [IO.SearchOption]::AllDirectories))) { $dirs.Add($s) }; $dirs.Add($d) } } }
foreach ($d in @($dirs | Select-Object -Unique | Sort-Object -Property Length -Descending)) {
    if (Test-UnsafeDir $d) { continue }
    if ((Test-Path -LiteralPath $d -PathType Container) -and -not @(Get-ChildItem -LiteralPath $d -Force -ErrorAction SilentlyContinue).Count) {
        try { Remove-Item -LiteralPath $d -Force -ErrorAction Stop } catch { }
    }
}
Write-Host ''
Write-Host ("Deleted {0} ({1})." -f (Format-Size $freed), ($want -join ', ')) -ForegroundColor $(if ($failed) { 'Yellow' } else { 'Green' })
if ($failed) { Write-Host "$failed file(s) could not be deleted (in use?); close what uses them and run this again." -ForegroundColor Yellow; exit 1 }
if ($want.Contains('Engine') -and (Test-Path -LiteralPath $Root)) { Write-Host "$Root still holds what you kept$(if ($IsGit) { ' and the sources' }); delete it yourself when you no longer need it." -ForegroundColor DarkGray }
exit 0
