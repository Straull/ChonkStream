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
#   Engine       in the project folder: the files of the release (data\installed-files.json of update.ps1, and a fixed list),
#                logs, remembered settings, installer state, update backups. With the sources in the folder (a git
#                checkout or the repository ZIP) only the build outputs, benchmark results and local files. Also the small copy of
#                Python for the option "Calculate with Python" (Programs\ChonkStream Python in the local application data).
#   Toolchain    the build tools (only present when built from source): llvm-mingw, nvrtc and the venv made by
#                tools\setup_toolchain.ps1, not the rest of the toolchain folder
#   KernelCache  the compiled GPU kernels (compiled again at the next start)
#   ExpertFiles  data\experts.ncx and data\experts2.ncx (or where start.settings.json says), with their hash lists, and a map of
#                the expert guess that you made yourself (data\experts-guess.bin; the one of the release goes with Engine)
#   Sessions     the data folder of nc serve (data\ next to nc.exe or in the project folder: chats, attachments, snapshots,
#                recorded runs, jobs, recordings, logs, tool and MCP settings), your saved session files (*.ses, *.nses in the
#                project folder and sessions\) and the learnt usage statistics (usage.bin). Kept unless named. A data folder
#                given with --data-dir outside the project folder is never touched.
#   Model        the model files, in the model folder (only the files of the release; other files there stay). Kept
#                unless named.
# Program = Engine, Toolchain, KernelCache, ExpertFiles.
# Everything else in these folders is not ChonkStream's: it stays, whatever you answer, and is named on the screen.
# Links to other folders are neither followed nor deleted.
# -Remove G1,G2  removes these groups (asks once, -Yes skips the question). Without -Remove: one question per group.
# -DryRun        shows what would be deleted, deletes nothing.  -List  shows every file of each group with -DryRun,
#                and every item that stays because it is not ChonkStream's.
# Other options: -ModelDir, -ExpertFile, -ExpertFile2, -ToolchainDir (as for doctor.ps1), -Root DIR (advanced).
# Your chats are files in the data folder (group Sessions). The browser holds the settings of the chat page and, from 1.1.0 and
# earlier, one conversation: clear the site data of 127.0.0.1 there.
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
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
# -ModelDir "D:\my models\" -DryRun: Windows reads \" as a quote inside the name and swallows the options behind it
foreach ($p in @($ModelDir, $ToolchainDir, $ExpertFile, $ExpertFile2, $Root)) {
    if ($p.Contains('"')) { Write-Host "This path holds a double quote: $p" -ForegroundColor Red; Write-Host 'Write it without a backslash before the closing quote, for example "D:\my models". Nothing was deleted.' -ForegroundColor Yellow; exit 1 }
}
# a relative path is meant from the current folder of PowerShell, which .NET does not know
function Get-FullPath([string]$p) { try { $p = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) } catch { }; return [IO.Path]::GetFullPath($p) }
if (-not $Root) { $Root = $PSScriptRoot }
$Root = (Get-FullPath $Root).TrimEnd('\')
$SettingsFile = Join-Path $Root 'start.settings.json'

# ---------------------------------------------------------------------------------------------- where things are
$saved = $null
if (Test-Path -LiteralPath $SettingsFile) { try { $saved = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json } catch { $saved = $null } }
function Select-First([string[]]$Values) { foreach ($v in $Values) { if ($v) { return $v } }; return '' }
$DefaultModelDir = Join-Path $Root 'models\nano'          # where install.ps1 puts the model when no folder is given
$ModelDir = Select-First @($ModelDir, $(if ($saved) { $saved.ModelDir }), $env:NC_CKPT, $DefaultModelDir)
$ToolchainDir = Select-First @($ToolchainDir, $(if ($saved) { $saved.ToolchainDir }), $env:NC_TC, 'C:\nc-tc')
$e1 = if ($env:NC_EXPFILE -and $env:NC_EXPFILE -ne 'off') { $env:NC_EXPFILE } else { '' }
$e2 = if ($env:NC_EXPFILE2 -and $env:NC_EXPFILE2 -ne 'off') { $env:NC_EXPFILE2 } else { '' }
$ExpertFile = Select-First @($ExpertFile, $(if ($saved) { $saved.ExpertFile }), $e1, (Join-Path $Root 'data\experts.ncx'))
$ExpertFile2 = Select-First @($ExpertFile2, $(if ($saved) { $saved.ExpertFile2 }), $e2, (Join-Path $Root 'data\experts2.ncx'))
function Get-Full([string]$p) { if (-not $p) { return '' }; try { return (Get-FullPath $p).TrimEnd('\') } catch { return '' } }
$ModelDir = Get-Full $ModelDir; $ToolchainDir = Get-Full $ToolchainDir; $ExpertFile = Get-Full $ExpertFile; $ExpertFile2 = Get-Full $ExpertFile2
$IsGit = Test-Path -LiteralPath (Join-Path $Root '.git')
# a folder with the sources: a git checkout, or the repository ZIP
$HasSources = $IsGit -or ((Test-Path -LiteralPath (Join-Path $Root 'build.ps1')) -and (Test-Path -LiteralPath (Join-Path $Root 'src\common\version.h')))

# the model files as released, with their sizes (read from install.ps1, so that both stay in step)
$ModelFiles = [ordered]@{}
$inst = Join-Path $Root 'install.ps1'
if (Test-Path -LiteralPath $inst) { foreach ($m in [regex]::Matches((Get-Content -LiteralPath $inst -Raw), "Name = '([^']+)';\s*Size = \[long\](\d+)")) { $ModelFiles[$m.Groups[1].Value] = [long]$m.Groups[2].Value } }
if ($ModelFiles.Count -eq 0) {
    $ModelFiles = [ordered]@{ 'consolidated-00001-of-00004.safetensors' = 19998636842; 'consolidated-00002-of-00004.safetensors' = 19978548978; 'consolidated-00003-of-00004.safetensors' = 19998712196
                              'consolidated-00004-of-00004.safetensors' = 3314684526; 'consolidated.safetensors.index.json' = 5169469; 'params.json' = 3908; 'tekken.json' = 33528416 }
}

function Format-Size([double]$b) {
    if ($b -ge 1e9) { return ('{0:N1} GB' -f ($b / 1e9)) }
    if ($b -ge 1e6) { return ('{0:N1} MB' -f ($b / 1e6)) }
    if ($b -ge 1e3) { return ('{0:N0} KB' -f ($b / 1e3)) }
    return ('{0:N0} B' -f $b)
}

# ---------------------------------------------------------------------------------------------- what belongs to ChonkStream
# The rule of this script: a file goes only when it is on one of the lists below. Whatever else is in a folder stays and is
# named on the screen, because the release ZIP may have been unpacked into a folder with other things in it. Links to other
# folders (junctions, symbolic links) are never followed and never deleted.

# the files of a release ZIP (.github\workflows\release.yml; tests\test_scripts.py compares the two)
$ReleaseText = @('install.ps1', 'start.bat', 'start.ps1', 'doctor.ps1', 'update.ps1', 'uninstall.ps1', 'README.md', 'LICENSE', 'NOTICE', 'CHANGELOG.md', 'SECURITY.md',
    'tools\get_nvrtc.ps1', 'tools\fit.ps1', 'tools\storage.ps1', 'tools\bugreport.ps1', 'web\chat.html',
    'docs\INSTALL.md', 'docs\USAGE.md', 'docs\API.md', 'docs\CLIENTS.md', 'docs\SECURITY-MODEL.md', 'docs\PERFORMANCE.md', 'docs\TROUBLESHOOTING.md', 'docs\HOW-IT-WORKS.md', 'docs\CORRECTNESS.md', 'docs\EXPFILE.md',
    'python\README.md', 'python\pyproject.toml', 'python\chonkstream\__init__.py', 'python\chonkstream\client.py', 'python\chonkstream\internals.py',
    'python\examples\attention.py', 'python\examples\chat.py', 'python\examples\experts.py', 'python\examples\tools.py', 'python\tests\mock_server.py', 'python\tests\test_chonkstream.py')
$ReleaseOther = @('dist\nc.exe', 'dist\nc-sandbox.exe', 'dist\xf_expfile.exe', 'dist\xf_expfile2.exe', 'dist\experts-guess.bin', 'dist\experts-topics.bin',
    'licenses\COPYING.MinGW-w64-runtime.txt', 'licenses\COPYING.winpthreads.txt', 'licenses\LLVM-LICENSE.TXT')
# Each text of a release names the project or one of its scripts. A README.md or LICENSE without that is somebody else's.
$TextMark = '(?i)chonkstream|start\.ps1|expert file|expert-record|Straull'

# what the scripts and the engine write in the folder (paths inside the folder; regular expressions, each for the whole path)
$DataFolders = '(workspace|sessions|prompt-cache|runs|agent|internals|tools|retrieval|logs|run|mcp)'
$DataBase = if ($HasSources) { '(dist\\data|data)' } else { 'dist\\data' }      # only build\nc.exe keeps its data in data\ itself
$CacheFile = '(index|\.[a-z]+|([0-9a-f]{1,2}\\)+[0-9a-f]{8,}(\.\w+)*)'                                     # files of the NVIDIA driver
$PatternEngine = @(
    'start\.settings\.json', 'install\.state\.json', 'logs\\(engine|relay|install)(\.prev)?\.log',
    'dist\\(nvrtc64_|nvrtc-builtins)[^\\]*\.dll', 'dist\\NVIDIA-NVRTC-License\.txt', 'dist\\nvidia_cuda_nvrtc_[^\\]+\.whl\.part',
    '(dist\\)?python\\(chonkstream|examples|tests)\\__pycache__\\(__init__|client|internals|attention|chat|experts|tools|mock_server|test_chonkstream)\.[^\\]+\.pyc',
    'data\\(installed-files|model\.sha256|update-in-progress)\.json(\.tmp)?', 'data\\downloads\\ChonkStream-[^\\]+\.zip(\.sha256|\.part)?',
    'data\\(previous-version|update-staging)\\.+',                                                       # update.ps1 empties these two itself
    'bugreport-\d{8}-\d{6}(\.zip|\\(README|versions|doctor|logs|settings|files)\.txt)')
if ($HasSources) {
    $progs = @([regex]::Matches([string](Get-Content -LiteralPath (Join-Path $Root 'build.ps1') -Raw -ErrorAction SilentlyContinue), "(?m)^\s*'([\w-]+)'\s*=\s*'(src|tools|probe)\\") | ForEach-Object { [regex]::Escape($_.Groups[1].Value) }) + @('t_\w+')
    $PatternEngine += @(('build\\({0})\.exe' -f ($progs -join '|')), 'build\\(nvrtc64_|nvrtc-builtins)[^\\]*\.dll', 'build\\xf\\xf_(t_)?expfile\.exe',
        'build\\obj\\((src|tests|tools|probe)_[^\\]+\.o(\.d|\.log)?|flags\.txt|buildid\.txt)',
        'bench\\results\\\d{8}-\d{6}\\.+', 'bench\\fidelity\\results\\\d{4}-\d{2}-\d{2}-\w+\\.+')
}
$PatternSessions = @("$DataBase\\$DataFolders\\.+", "$DataBase\\(experts-topics\.bin|tools\.json|mcp\.json|mcp\.lock|retention\.json)(\.tmp\d*)?")
# the folders where such files can be: only these are searched, any other folder is somebody else's
$PatternFolders = @('dist', 'logs', 'data', 'data\\downloads', 'data\\(previous-version|update-staging)(\\.+)?', 'dist\\data', 'dist\\python(\\(chonkstream|examples|tests)(\\__pycache__)?)?', "$DataBase\\$DataFolders(\\.+)?",
    '(dist|build)\\kernel-cache(\\.+)?', 'sessions(\\.+)?', 'bugreport-\d{8}-\d{6}')
$PatternFolders += if ($HasSources) { @('build', 'build\\(obj|xf)', 'bench', 'bench\\fidelity', 'bench\\(fidelity\\)?results', 'bench\\results\\\d{8}-\d{6}(\\.+)?', 'bench\\fidelity\\results\\\d{4}-\d{2}-\d{2}-\w+(\\.+)?') }
                   else { @('web', 'docs', 'tools', 'licenses', 'python(\\(chonkstream|examples|tests)(\\__pycache__)?)?') }
function Join-Rx([string[]]$a) { return New-Object regex(('^(?:' + ($a -join '|') + ')$'), 'IgnoreCase') }
$RxEngine = Join-Rx $PatternEngine; $RxSessions = Join-Rx $PatternSessions; $RxFolders = Join-Rx $PatternFolders
$RxCache = Join-Rx @("(dist|build)\\kernel-cache\\$CacheFile"); $RxCacheAlone = Join-Rx @($CacheFile); $RxExperts = Join-Rx @('data\\experts2?\.ncx(\.part|\.sha256\.json(\.tmp)?)?', '(dist\\)?data\\experts-guess\.bin(\.part)?')
$RxOwnTree = Join-Rx @('(dist|build)\\kernel-cache(\\.+)?', 'data\\(previous-version|update-staging)(\\.+)?', "$DataBase\\$DataFolders(\\.+)?")   # empty folders in here are ours too

function Test-Link([string]$Path) { try { return [bool]([IO.File]::GetAttributes($Path) -band [IO.FileAttributes]::ReparsePoint) } catch { return $true } }
function Test-Magic([string]$Path, [string]$Magic) {
    try {
        $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
        try { $h = New-Object byte[] 8; return ($fs.Read($h, 0, 8) -eq 8 -and [Text.Encoding]::ASCII.GetString($h).StartsWith($Magic, [StringComparison]::Ordinal)) } finally { $fs.Dispose() }
    } catch { return $false }
}
function Test-Under([string]$Path, [string]$Dir) { return ($Dir -and ($Path -ieq $Dir -or $Path.StartsWith($Dir + '\', [StringComparison]::OrdinalIgnoreCase))) }
# the files under a folder that is ours as a whole, without following links; folders go to $Dirs
function Get-TreeFiles([string]$Dir, $Dirs) {
    if ((Test-Link $Dir) -or -not [IO.Directory]::Exists($Dir)) { return }
    $Dirs.Add($Dir)
    try { $sub = [IO.Directory]::GetDirectories($Dir); $here = [IO.Directory]::GetFiles($Dir) } catch { return }
    foreach ($f in $here) { if (-not (Test-Link $f)) { $f } }
    foreach ($d in $sub) { Get-TreeFiles $d $Dirs }
}

# Folders that are never removed, not even when they are empty.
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
# $owner: full path in lower case -> group. $others: what is in the searched folders and is not ours.
$owner = @{}
$ownDirs = New-Object System.Collections.Generic.List[string]      # ours as a whole: removed when empty
$others = New-Object System.Collections.Generic.List[string]
function New-Group($Key, $Title, $Default, $Note) { return [pscustomobject]@{ Key = $Key; Title = $Title; Default = $Default; Note = $Note; Files = New-Object System.Collections.Generic.List[string]; Where = '' } }
function Add-Own($Group, [string]$Path) {
    $k = $Path.ToLowerInvariant()
    if (-not $owner.ContainsKey($k)) { $owner[$k] = $Group.Key; $Group.Files.Add($Path) }
}

# The toolchain folder may be a folder with other things in it (-ToolchainDir D:\dev): only what install.ps1 and
# tools\setup_toolchain.ps1 put there is ours. The same rule is in tools\storage.ps1.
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

$groups = [ordered]@{}
$groups.Engine = New-Group 'Engine' 'Engine (project folder)' $true $(if ($IsGit) { 'a git checkout: only build outputs and local files; the sources stay' } elseif ($HasSources) { 'only build outputs and local files; the sources stay' } else { 'the files of the release ZIP and what the scripts wrote; other files in the folder stay' })
$groups.Toolchain = New-Group 'Toolchain' 'Toolchain' $true 'tools\setup_toolchain.ps1 -NoPython downloads it again (about 1 GB); only needed to build the engine'
$groups.KernelCache = New-Group 'KernelCache' 'Kernel cache' $true 'compiled again at the next start (a few seconds)'
$groups.ExpertFiles = New-Group 'ExpertFiles' 'Expert files' $true 'install.ps1 -FastFiles builds them again from the model (several minutes each); the engine works without them, slower'
$groups.Sessions = New-Group 'Sessions' 'Sessions and conversations' $false 'your chats, recorded runs, settings, saved sessions and the learnt usage statistics: NOT regenerable'
$groups.Model = New-Group 'Model' 'Model' $false 'install.ps1 downloads it again (63.3 GB)'
$order = @($groups.Keys)

# outside the project folder, or wherever the settings say
foreach ($x in @($ExpertFile, $ExpertFile2)) {
    if (-not $x) { continue }
    $named = (Split-Path $x -Leaf) -match '^experts2?\.ncx$'
    foreach ($f in @($x, "$x.part")) { if ((Test-Path -LiteralPath $f -PathType Leaf) -and -not (Test-Link $f)) { if ($named -or (Test-Magic $f 'NCEXPR')) { Add-Own $groups.ExpertFiles $f } else { $others.Add($f) } } }
    foreach ($f in @("$x.sha256.json", "$x.sha256.json.tmp")) { if ((Test-Path -LiteralPath $f -PathType Leaf) -and -not (Test-Link $f)) { Add-Own $groups.ExpertFiles $f } }
}
foreach ($d in @(@($ModelDir, $DefaultModelDir) | Select-Object -Unique)) {
    if (-not $d -or -not (Test-Path -LiteralPath $d -PathType Container)) { continue }
    foreach ($n in $ModelFiles.Keys) {
        foreach ($f in @((Join-Path $d $n), (Join-Path $d "$n.part"))) {
            if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { continue }
            $len = (New-Object IO.FileInfo $f).Length
            # another size is another model: only a file of the release, or its unfinished download, is ours
            if (-not (Test-Link $f) -and ($len -eq $ModelFiles[$n] -or ($f.EndsWith('.part') -and $len -lt $ModelFiles[$n]))) { Add-Own $groups.Model $f } elseif (-not (Test-Under $d $Root)) { $others.Add($f) }
        }
    }
    $groups.Model.Where = (@($groups.Model.Where, $d) | Where-Object { $_ }) -join '; '
}
$tcLeft = @()
if ($ToolchainDir -and (Test-Path -LiteralPath $ToolchainDir -PathType Container)) {
    $tp = Get-ToolchainParts $ToolchainDir
    foreach ($f in $tp.Files) { Add-Own $groups.Toolchain $f }
    foreach ($d in $tp.Dirs) { $ownDirs.Add($d) }
    if ($tp.Files.Count) {
        $groups.Toolchain.Where = (@($tp.Files | ForEach-Object { ($_.Substring($ToolchainDir.TrimEnd('\').Length + 1) -split '\\')[0] } | Select-Object -Unique) | ForEach-Object { Join-Path $ToolchainDir $_ }) -join '; '
        $tcLeft = @($tp.Left | Where-Object { -not (Test-Under $_ $Root) -and -not (Test-Under $Root $_) })
    } else { $groups.Toolchain.Note = "$ToolchainDir holds none of the build tools of ChonkStream: not touched" }
}
$SmallPython = ''
if ($env:LOCALAPPDATA) {
    $kc = Join-Path $env:LOCALAPPDATA 'ChonkStream\kernel-cache'
    if (Test-Path -LiteralPath $kc -PathType Container) {
        foreach ($f in @(Get-TreeFiles $kc $ownDirs)) { if ($RxCacheAlone.IsMatch($f.Substring($kc.Length + 1))) { Add-Own $groups.KernelCache $f } else { $others.Add($f) } }
        $groups.KernelCache.Where = $kc
    }
    $sp = Join-Path $env:LOCALAPPDATA 'Programs\ChonkStream Python'                       # src\tools\python_small.h
    if (Test-Path -LiteralPath $sp -PathType Container) {
        foreach ($f in @(Get-TreeFiles $sp $ownDirs)) { if ($f.Substring($sp.Length + 1) -match '^[0-9a-f]{16}(\.part-[0-9a-f]{8}(-old)?)?\\(python\.exe|[^\\]+\.(dll|pyd)|python3\d+\.(zip|_pth))$') { Add-Own $groups.Engine $f } else { $others.Add($f) } }
        $SmallPython = $sp
    }
}
# the files of the installed release: the list update.ps1 wrote, and the known list
$release = @{}
if (-not $HasSources) { foreach ($r in $ReleaseText + $ReleaseOther) { $release[$r.ToLowerInvariant()] = $true } }
foreach ($r in $ReleaseText + $ReleaseOther) { if ($r -like 'python\*') { $release["dist\$r".ToLowerInvariant()] = $true } }        # tools\make_dist.ps1
foreach ($r in @('dist\nc.exe', 'dist\nc-sandbox.exe', 'dist\xf_expfile.exe', 'dist\xf_expfile2.exe', 'dist\experts-guess.bin', 'dist\experts-topics.bin')) { $release[$r] = $true }
$manifest = Join-Path $Root 'data\installed-files.json'
if (-not $IsGit -and (Test-Path -LiteralPath $manifest)) {
    try {
        foreach ($r in @((Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json).files)) {
            $r = ([string]$r).Replace('/', '\').ToLowerInvariant()
            # a path inside the folder, and never one of the places an update leaves alone
            if ($r -and $r -notmatch '(^|\\)\.\.?(\\|$)|:|^\\|[*?]' -and $r -notmatch '^(data|dist\\data|logs|models|build|sessions|bench\\results|bench\\fidelity\\results|dist\\kernel-cache|\.git)(\\|$)') { $release[$r] = $true }
        }
    } catch { Write-Host "warning: $manifest is not readable; only the known files of a release are counted." -ForegroundColor Yellow }
}
$textSet = @{}; foreach ($r in $ReleaseText) { $textSet[$r.ToLowerInvariant()] = $true }
$onTheWay = @{}                                                     # folders above a listed file
foreach ($k in @($release.Keys) + @($owner.Keys | Where-Object { Test-Under $_ $Root } | ForEach-Object { $_.Substring($Root.Length + 1) })) {
    $p = $k; while (($i = $p.LastIndexOf('\')) -gt 0) { $p = $p.Substring(0, $i); if ($onTheWay.ContainsKey($p)) { break }; $onTheWay[$p] = $true }
}

function Get-Owner([string]$Full, [string]$Rel) {
    $o = $owner[$Full.ToLowerInvariant()]
    if ($o) { return '=' }                                          # counted already
    if ($RxCache.IsMatch($Rel)) { return 'KernelCache' }
    if ($RxExperts.IsMatch($Rel)) { return 'ExpertFiles' }
    if ($RxSessions.IsMatch($Rel)) { return 'Sessions' }
    if ($Rel -match '^(sessions\\.+|[^\\]+)\.n?ses$' -and (Test-Magic $Full 'NCSESS')) { return 'Sessions' }
    if ($Rel -match '^(dist|build)\\[^\\]*usage[^\\]*\.bin(\.tmp)?$' -and (Test-Magic $Full 'NCUSAGE')) { return 'Sessions' }
    if ($RxEngine.IsMatch($Rel)) { return 'Engine' }
    $l = $Rel.ToLowerInvariant()
    if ($release.ContainsKey($l)) {
        if ($textSet.ContainsKey($l)) { try { if ([IO.File]::ReadAllText($Full) -notmatch $TextMark) { return '' } } catch { return '' } }
        return 'Engine'
    }
    return ''
}
# Walks the folders of $RxFolders. Returns whether something of ours is in there; a folder with nothing of ours is named once.
function Read-Folder([string]$Dir, [string]$Rel) {
    $mine = $false
    $left = New-Object System.Collections.Generic.List[string]
    try { $here = [IO.Directory]::GetFiles("$Dir\"); $sub = [IO.Directory]::GetDirectories("$Dir\") } catch { $others.Add("$Dir\ (cannot be read)"); return $false }
    foreach ($f in $here) {
        $r = $f.Substring($Root.Length + 1)
        $o = if (Test-Link $f) { '' } else { Get-Owner $f $r }
        if ($o) { $mine = $true; if ($o -ne '=') { Add-Own $groups[$o] $f } } else { $left.Add($f) }
    }
    foreach ($d in $sub) {
        $r = $d.Substring($Root.Length + 1)
        if (Test-Link $d) { $left.Add("$d\ (a link to another folder)"); continue }
        if ($RxFolders.IsMatch($r) -or $onTheWay.ContainsKey($r.ToLowerInvariant())) {
            if ($RxOwnTree.IsMatch($r)) { $ownDirs.Add($d) }
            if (Read-Folder $d $r) { $mine = $true }
        } else { $left.Add("$d\") }
    }
    if ($HasSources -and ($Rel -in '', 'bench', 'bench\fidelity' -or -not $RxFolders.IsMatch($Rel))) { return $mine }          # the sources are not listed one by one
    if ($Rel -and -not $mine) {
        if (-not $here.Count -and -not $sub.Count) { return $false }
        while ($others.Count -and $others[$others.Count - 1].StartsWith("$Dir\", [StringComparison]::OrdinalIgnoreCase)) { $others.RemoveAt($others.Count - 1) }
        $others.Add("$Dir\")
    } else { foreach ($x in $left) { $others.Add($x) } }
    return $mine
}
if (Test-Path -LiteralPath $Root -PathType Container) { [void](Read-Folder $Root '') }
foreach ($x in $tcLeft) { $others.Add($x) }

$groups.Engine.Where = (@($Root, $SmallPython) | Where-Object { $_ }) -join '; '
$groups.KernelCache.Where = (@($groups.KernelCache.Where) + @('dist', 'build' | ForEach-Object { Join-Path $Root "$_\kernel-cache" }) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }) -join '; '
$groups.ExpertFiles.Where = @($groups.ExpertFiles.Files | Where-Object { $_ -notmatch '\.json(\.tmp)?$' }) -join '; '
$groups.Sessions.Where = "$Root ($(if ($HasSources) { 'data\, ' })dist\data\, *.ses, *.nses, sessions\, usage.bin)"
function Get-GroupBytes($Files) { $s = [double]0; foreach ($f in $Files) { try { $s += (New-Object IO.FileInfo $f).Length } catch {} }; return $s }

# ---------------------------------------------------------------------------------------------- main
Write-Host ''; Write-Host "ChonkStream uninstall ($Root)" -ForegroundColor Cyan; Write-Host ''
foreach ($k in $order) {
    $gr = $groups[$k]
    $b = Get-GroupBytes $gr.Files
    $tag = if ($gr.Default) { '' } else { '  (kept unless named)' }
    Write-Host ('  {0,-12} {1,-28} {2,10}  {3} file(s){4}' -f $k, $gr.Title, (Format-Size $b), $gr.Files.Count, $tag) -ForegroundColor $(if ($gr.Default) { 'Gray' } else { 'White' })
    if ($gr.Where) { Write-Host ('  {0,-12} {1}' -f '', $gr.Where) -ForegroundColor DarkGray }
    Write-Host ('  {0,-12} {1}' -f '', $gr.Note) -ForegroundColor DarkGray
}
if ($others.Count) {
    Write-Host ''
    Write-Host ("  Not ChonkStream's, or not known to this script: {0} item(s). They stay, whatever you answer:" -f $others.Count) -ForegroundColor Cyan
    $show = if ($List) { $others.Count } else { 40 }
    foreach ($x in @($others | Select-Object -First $show)) { Write-Host "    $x" }
    if ($others.Count -gt $show) { Write-Host ("    and {0} more (-List names them all)" -f ($others.Count - $show)) }
}
Write-Host ''
Write-Host '  Your chats are files in the data folder: they go only with the group Sessions. The browser keeps the settings of the chat' -ForegroundColor DarkGray
Write-Host '  page and, from version 1.1.0 and earlier, one conversation: clear the site data of 127.0.0.1 there.' -ForegroundColor DarkGray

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
        if ($gr.Files.Count -eq 0) { continue }
        $def = if ($gr.Default) { 'y/N' } else { 'y/N, kept by default' }
        $a = Read-Host ("Remove {0} ({1})? [{2}]" -f $gr.Title, (Format-Size (Get-GroupBytes $gr.Files)), $def)
        if ($a -match '^(y|yes|o|oui)$') { $want.Add($k) }
    }
}
if ($want.Count -eq 0) { Write-Host 'Nothing chosen; nothing deleted.'; exit 0 }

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

# Delete the files one by one, never a folder with its content. The files a second run needs go last, and only when
# everything else went.
$failed = 0; $freed = [double]0
$last = @('uninstall.ps1', 'start.settings.json', 'data\installed-files.json') | ForEach-Object { Join-Path $Root $_ }
foreach ($f in @($del | Where-Object { $_ -notin $last }) + @($del | Where-Object { $_ -in $last })) {
    if ($failed -and $f -in $last) { continue }
    try { $len = (New-Object IO.FileInfo $f).Length; Remove-Item -LiteralPath $f -Force -ErrorAction Stop; $freed += $len } catch { $failed++; Write-Host "  could not delete $f ($($_.Exception.Message))" -ForegroundColor Red }
}
# expert files given up here are not begun again by a later install.ps1 (only -FastFiles asks for them), and start.ps1 does not
# look for them any more
if ($want.Contains('ExpertFiles') -and (Test-Path -LiteralPath $SettingsFile)) {
    try {
        $now = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json
        if ($now.BuildFastFiles -eq $true) { $now.BuildFastFiles = $false }
        foreach ($k in 'ExpertFile', 'ExpertFile2') { if ($now.$k -and (Get-Full $now.$k) -in $del -and -not (Test-Path -LiteralPath $now.$k)) { $now.$k = '' } }
        ($now | ConvertTo-Json) | Set-Content -LiteralPath $SettingsFile -Encoding UTF8
    } catch { }
}
# then the folders this left empty, deepest first: those above a deleted file, and those that are ours as a whole
$dirs = @{}
foreach ($f in $del) {
    $top = @($Root, $ToolchainDir, $ModelDir | Where-Object { $_ -and (Test-Under $f $_) })
    if ($top.Count -gt 1 -and $top[0] -ne $Root) { $top = @($top | Sort-Object Length -Descending) }
    if ($top.Count) { $d = Split-Path $f; while ($d -and (Test-Under $d $top[0]) -and -not $dirs.ContainsKey($d)) { $dirs[$d] = $true; $d = Split-Path $d } }
}
foreach ($d in $ownDirs) {
    $k = if (Test-Under $d $ToolchainDir) { 'Toolchain' } elseif ($d -match '\\kernel-cache(\\|$)') { 'KernelCache' } elseif ($d -match '\\data\\(previous-version|update-staging)(\\|$)' -or ($SmallPython -and (Test-Under $d $SmallPython))) { 'Engine' } else { 'Sessions' }
    if ($want.Contains($k)) { $dirs[$d] = $true }
}
foreach ($d in @($dirs.Keys | Sort-Object -Property Length -Descending)) {
    if ((Test-UnsafeDir $d) -or (Test-Link $d)) { continue }
    try { [IO.Directory]::Delete($d, $false) } catch { }                              # refuses a folder that is not empty
}
Write-Host ''
Write-Host ("Deleted {0} ({1})." -f (Format-Size $freed), ($want -join ', ')) -ForegroundColor $(if ($failed) { 'Yellow' } else { 'Green' })
if ($failed) { Write-Host "$failed file(s) could not be deleted (in use?); close what uses them and run this again." -ForegroundColor Yellow; exit 1 }
if ($want.Contains('Engine') -and (Test-Path -LiteralPath $Root)) {
    $why = @($(if ($HasSources) { 'the sources' }), $(if ($keptInside.Count) { 'what you kept' }), $(if (@($others | Where-Object { Test-Under $_ $Root }).Count) { "files that are not ChonkStream's (named above)" }) | Where-Object { $_ })
    if ($why.Count) { Write-Host "$Root still holds $($why -join ', '). Look into it before you delete the folder yourself." -ForegroundColor DarkGray }
}
exit 0
