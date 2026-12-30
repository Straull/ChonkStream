# build.ps1 - builds the engine, every test program and the small tools into build\ (git ignores that folder).
#
#   Set-ExecutionPolicy -Scope Process Bypass ; $env:NC_TC = 'C:\nc-tc' ; . .\env.ps1     # once per PowerShell
#   & .\build.ps1                       nc and t_engine
#   & .\build.ps1 nc t_tok t_server     the named programs (build\<name>.exe)
#   & .\build.ps1 tests                 every test program (tests\t_*.cpp)
#   & .\build.ps1 all                   everything: nc, pf_prefill, probe, the tools (xf_expfile and xf_expfile2, the
#                                       builders of the two expert files), every test
#   & .\build.ps1 check                 builds, then runs one at a time every test that needs neither the model nor a
#                                       generated file (t_tok, t_npzw, t_server, t_remote, t_load --no-real, t_base, t_stream,
#                                       t_avx2, t_compact --no-real, t_attnb, t_attn, t_gdp, t_gemm, t_mix11, t_vram, t_ffn1, t_head2,
#                                       t_graph, t_pair, t_mtpd, t_engine); the GPU tests need a free GPU
#   & .\build.ps1 list                  the targets and their main source file
#   & .\build.ps1 clean                 removes the objects (build\obj) and the programs this script builds
# Short names kept from the earlier script: test = t_engine, canon = t_canon, kvadv = t_kvadv, tier = t_tier,
# npzw = t_npzw, ingest = t_ingest, xfadv = t_xfadv.
# Options: -Jobs N        compilations run at the same time (default 2)
#          -StopAfter S   start no new compilation after S seconds and stop before linking (prints INCOMPLETE);
#                         the next call continues where this one stopped (for builds cut into short sections)
#
# How it works. Every program is one main source file. Its other sources are found from the #include "..." lines:
# each included header X.h whose X.cpp exists brings X.cpp in, recursively. Each source is compiled once into
# build\obj (flags: NC_CXXFLAGS of env.ps1, -I src -I src\prefill) and recompiled only when it or a header it
# includes changed (clang -MMD dependency files). The compiler and flags of the objects are kept in
# build\obj\flags.txt: when they change (for example a new NC_MARCH), every object is rebuilt. Programs that use
# sockets link ws2_32, the expert-file programs bcrypt and synchronization. nc and t_cpucheck also get the start-up check
# (src\common\cpucheck.cpp, compiled for baseline x86-64, and cpufeat.cpp; linked as the program's entry point), and
# the two NVRTC DLLs of the toolchain are copied next to build\nc.exe.
[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)][string[]]$Targets = @(),
    [int]$Jobs = 2,
    [int]$StopAfter = 0
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\env.ps1"
$root = $PSScriptRoot
if ($root -match '[\[\]]') { throw "the path of this folder has a square bracket, which PowerShell reads as a search pattern: rename or move $root" }
$out = Join-Path $root 'build'
$obj = Join-Path $out 'obj'

# ------------------------------------------------------------------------------------------------ targets
$programs = [ordered]@{
    'nc'           = 'src\main.cpp'
    'pf_prefill'   = 'src\prefill\pf_main.cpp'
    'probe'        = 'probe\probe.cpp'
    'flushprobe'   = 'tools\flushprobe.cpp'
    'pids'         = 'tools\pids.cpp'
    'vramhold'     = 'tools\vramhold.cpp'               # holds VRAM for a time: a smaller card, for bench\sim12gb.ps1
    'xf_expfile'   = 'tools\expfile\xf_expfile.cpp'
    'xf_expfile2'  = 'tools\expfile2\xf_expfile2.cpp'
    'bench_kernel' = 'tools\bench_kernel.cpp'
    'nc_tray'      = 'tools\tray\nc_tray.cpp'
    'nc-sandbox'   = 'tools\sandbox\nc_sandbox.cpp'      # the tool sandbox broker; ships next to nc.exe
    'sb-probe'     = 'tools\sandbox\sb_probe.cpp'        # helper that t_sandbox runs inside the sandbox
}
foreach ($f in Get-ChildItem (Join-Path $root 'tests') -Filter 't_*.cpp' | Sort-Object Name) { $programs[$f.BaseName] = "tests\$($f.Name)" }
$testNames = @($programs.Keys | Where-Object { $_ -like 't_*' })
$extraLibs = @{ 'xf_expfile' = @('-lbcrypt', '-lsynchronization'); 't_expfile' = @('-lbcrypt', '-lsynchronization')
                'nc_tray' = @('-luser32', '-lgdi32', '-lshell32', '-mwindows', '-municode') }      # the notification-area tray (a GUI program)
$alias = @{ 'test' = 't_engine'; 'canon' = 't_canon'; 'kvadv' = 't_kvadv'; 'tier' = 't_tier'; 'npzw' = 't_npzw'; 'ingest' = 't_ingest'; 'xfadv' = 't_xfadv' }
# tests that need neither the model nor a generated file, with their arguments ({out} = a scratch folder under build\)
$checkList = @(
    @('t_tok'), @('t_npzw', '{out}'), @('t_server'), @('t_remote'), @('t_vision'), @('t_workspace'), @('t_context', '{out}'), @('t_ops_config'), @('t_ops_power'), @('t_ops_game'), @('t_load', '--no-real'), @('t_base'), @('t_stream'), @('t_topics', '{out}\topics'), @('t_guess', '{out}\guess'), @('t_pfpool'),
    @('t_caps_tools', '{out}\caps_tools'), @('t_caps_mcp'), @('t_sec'), @('t_programs'), @('t_runs', '{out}\runs'), @('t_agent', '{out}\agent'), @('t_caps_retrieval', '{out}\caps_retrieval'), @('t_egress'),
    @('t_avx2'), @('t_compact', '--no-real'), @('t_attnb'), @('t_attn'), @('t_gdp'), @('t_gemm'), @('t_mix11'), @('t_vram'), @('t_ffn1'), @('t_head2'), @('t_graph'), @('t_pair'), @('t_mtpd'),
    @('t_engine')
)

if ($Targets.Count -eq 0) { $Targets = @('nc', 't_engine') }
$runCheck = $false
$want = New-Object System.Collections.Generic.List[string]
foreach ($t in $Targets) {
    switch ($t) {
        'list' {
            foreach ($k in $programs.Keys) { '{0,-12} {1}' -f $k, $programs[$k] }
            return
        }
        'clean' {
            if (Test-Path $obj) { Remove-Item -Recurse -Force $obj }
            foreach ($k in $programs.Keys) { $e = Join-Path $out "$k.exe"; if (Test-Path $e) { Remove-Item -Force $e } }
            'cleaned build\obj and the programs of this script'
            return
        }
        'all' { foreach ($k in $programs.Keys) { $want.Add($k) } }
        'tests' { foreach ($k in $testNames) { $want.Add($k) } }
        'check' { $runCheck = $true; foreach ($c in $checkList) { $want.Add($c[0]) } }
        default {
            $n = if ($alias.ContainsKey($t)) { $alias[$t] } else { $t }
            if (-not $programs.Contains($n)) { throw "unknown target '$t' (& .\build.ps1 list)" }
            $want.Add($n)
        }
    }
}
if ($want.Contains('nc') -or $want.Contains('t_caps_tools') -or $want.Contains('t_caps_mcp') -or $want.Contains('t_sec') -or $want.Contains('t_programs') -or $want.Contains('t_agent')) { $want.Add('nc-sandbox') }   # nc starts tools only through it
$want = @($want | Select-Object -Unique)

# ------------------------------------------------------------------------------------------------ sources
$incDirs = @((Join-Path $root 'src'), (Join-Path $root 'src\prefill'))
$inclCache = @{}
function Get-Includes([string]$file) {
    if (-not $inclCache.ContainsKey($file)) {
        $dir = Split-Path $file
        $found = @()
        foreach ($l in [System.IO.File]::ReadAllLines($file)) {
            if ($l -match '^\s*#\s*include\s+"([^"]+)"') {
                $name = $Matches[1]
                $cands = @(Join-Path $dir $name) + @($incDirs | ForEach-Object { Join-Path $_ $name })
                foreach ($c in $cands) {
                    $full = [System.IO.Path]::GetFullPath($c)
                    if (Test-Path -LiteralPath $full -PathType Leaf) { $found += $full; break }
                }
            }
        }
        $inclCache[$file] = $found
    }
    return $inclCache[$file]
}
function Get-Sources([string]$main) {
    $mainFull = [System.IO.Path]::GetFullPath((Join-Path $root $main))
    if (-not (Test-Path -LiteralPath $mainFull)) { throw "missing source $main" }
    $seen = @{}; $cpps = New-Object System.Collections.Generic.List[string]
    $stack = New-Object System.Collections.Stack
    $stack.Push($mainFull)
    while ($stack.Count) {
        $f = $stack.Pop()
        if ($seen.ContainsKey($f)) { continue }
        $seen[$f] = 1
        if ($f -like '*.cpp') { $cpps.Add($f) }
        foreach ($h in Get-Includes $f) {
            $stack.Push($h)
            $cpp = [System.IO.Path]::ChangeExtension($h, '.cpp')
            if ($cpp -ne $h -and (Test-Path -LiteralPath $cpp)) { $stack.Push($cpp) }
        }
    }
    return @($mainFull) + @($cpps | Where-Object { $_ -ne $mainFull } | Sort-Object)
}
function Get-ObjPath([string]$src) {
    $rel = $src.Substring($root.Length + 1)
    return Join-Path $obj ((($rel -replace '\.cpp$', '') -replace '[\\/]', '_') + '.o')
}
function Test-Stale([string]$src) {
    $o = Get-ObjPath $src; $d = "$o.d"
    if (-not (Test-Path $o) -or -not (Test-Path $d)) { return $true }
    $ot = (Get-Item $o).LastWriteTime
    $txt = (Get-Content $d -Raw) -replace '\\\r?\n', ' '
    $deps = ($txt.Substring($txt.IndexOf(': ') + 1)).Trim() -split '(?<!\\)\s+' | Where-Object { $_ }
    foreach ($f in $deps) {
        $f = $f -replace '\\ ', ' '
        if (-not (Test-Path -LiteralPath $f) -or (Get-Item -LiteralPath $f).LastWriteTime -gt $ot) { return $true }
    }
    return $false
}
function Get-Libs([string]$name, [string[]]$srcs) {
    $libs = @()
    if ($extraLibs.ContainsKey($name)) { $libs += $extraLibs[$name] }
    foreach ($s in $srcs) {
        $t = [System.IO.File]::ReadAllText($s)
        if ($t -match '#\s*include\s*<winsock2\.h>' -and $libs -notcontains '-lws2_32') { $libs += '-lws2_32' }
        if ($t -match '#\s*include\s*<bcrypt\.h>' -and $libs -notcontains '-lbcrypt') { $libs += '-lbcrypt' }
        if ($t -match '#\s*include\s*<wincodec\.h>') {
            if ($libs -notcontains '-lwindowscodecs') { $libs += '-lwindowscodecs' }
            if ($libs -notcontains '-lole32') { $libs += '-lole32' }
        }
    }
    return $libs
}

# ------------------------------------------------------------------------------------------------ compile
New-Item -ItemType Directory -Force $obj | Out-Null
$flags = @($env:NC_CXXFLAGS -split ' ' | Where-Object { $_ })
# __FILE__ (in assertion messages) names src\... rather than the absolute path of this copy: the programs do not depend on
# where the repository was put, and carry no path of the machine they were built on
$prefixMap = "-fmacro-prefix-map=$root\="
# The dates of the sources cannot tell that the compiler or its flags changed (for example NC_MARCH = 'native' after
# a first build for Zen 5): the settings of the objects are kept in build\obj\flags.txt, and when they differ from the
# current ones every object is deleted before anything is compiled, so that an interrupted build (-StopAfter) never
# leaves objects of two settings side by side.
$flagsFile = Join-Path $obj 'flags.txt'
$flagsNow = (@($env:NC_CXX) + $flags + @($prefixMap) + @('-I', (Join-Path $root 'src'), '-I', (Join-Path $root 'src\prefill'))) -join "`n"
$flagsOld = if (Test-Path -LiteralPath $flagsFile) { [System.IO.File]::ReadAllText($flagsFile) } else { $null }
if ($flagsOld -ne $flagsNow) {
    $stale = @(Get-ChildItem -LiteralPath $obj -File | Where-Object { $_.Name -ne 'flags.txt' })
    if ($stale.Count) {
        Write-Host ("build: the compiler or its flags changed since the objects in build\obj were made: {0} object file(s) deleted, every source is recompiled" -f $stale.Count)
        $stale | Remove-Item -Force
    }
    [System.IO.File]::WriteAllText($flagsFile, $flagsNow)
}
# The start-up processor check of nc.exe (src\common\cpucheck.cpp, see its header): it is nobody's #include, so it is
# added here. cpufeat.cpp (the instruction sets this build may use) is compiled with the normal flags; cpucheck.cpp
# with the same flags minus -march / -mtune, plus -march=x86-64 (it runs before the processor is known to support
# more; its #error stops a build that compiles it with -march), and nc is linked with -Wl,--entry=nc_cpucheck_entry so
# that the check runs before the C runtime and every static initialiser.
$extraSrc = @{ 'nc' = @((Join-Path $root 'src\common\cpufeat.cpp'), (Join-Path $root 'src\common\cpucheck.cpp')) }
$extraSrc['t_cpucheck'] = $extraSrc['nc']            # the order test of the check is linked like nc
$extraLink = @{ 'nc' = @('-Wl,--entry=nc_cpucheck_entry'); 't_cpucheck' = @('-Wl,--entry=nc_cpucheck_entry') }
$baselineUnits = @{ ([System.IO.Path]::GetFullPath((Join-Path $root 'src\common\cpucheck.cpp'))) = 1 }
$baseFlags = @($flags | Where-Object { $_ -notmatch '^-march=' -and $_ -notmatch '^-mtune=' }) + @('-march=x86-64')
# Per-file ISA flags for dynamic-dispatch translation units:
#   *_avx512.cpp: keep -march=znver5 unchanged (reference mode); otherwise add the 5 AVX-512 kernel sets
#                 (expert kernel, record converters, direct provider, sampler, compact-record kernel).
#   *_avx2.cpp  : always compiled for x86-64-v3 so forcing AVX2 on an AVX-512 build still executes pure AVX2 code.
$avx2Flags = @($flags | Where-Object { $_ -notmatch '^-march=' -and $_ -notmatch '^-mtune=' }) + @('-march=x86-64-v3')
$hasZnver5 = ($flags -contains '-march=znver5')
$avx512Flags = if ($hasZnver5) { $flags } else { $flags + @('-mavx512f', '-mavx512bw', '-mavx512vl', '-mavx512vbmi', '-mavx512vnni') }
$plan = @{}
$units = @{}
foreach ($n in $want) {
    $srcs = Get-Sources $programs[$n]
    if ($extraSrc.ContainsKey($n)) { $srcs = @($srcs) + @($extraSrc[$n] | ForEach-Object { [System.IO.Path]::GetFullPath($_) }) }
    $plan[$n] = $srcs
    foreach ($s in $srcs) { $units[$s] = 1 }
}
# Build identity (src/common/version.h): the sources that include version.h get -DNC_COMMIT="<7 hex>" and
# -DNC_DIRTY=<0|1> (tracked files changed since that commit), or NC_COMMIT="unknown" without git. Only those sources:
# the other objects do not depend on the commit. build\obj\buildid.txt keeps the identity of the last build; when it
# changes, the objects of those sources are deleted so that they are compiled again.
$ncCommit = 'unknown'; $ncDirty = '0'
# (what git writes on stderr, for example 'not a git repository' in the unpacked ZIP, would stop the script under 'Stop';
# without the test for .git, git would also answer for a repository of somebody else around this folder)
if ((Test-Path -LiteralPath (Join-Path $root '.git')) -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $ErrorActionPreference = 'Continue'
    $h = (& git -C $root rev-parse --short=7 HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and "$h" -match '^[0-9a-f]{7}$') {
        $ncCommit = "$h"
        $st = (& git -C $root status --porcelain --untracked-files=no 2>$null)
        if ($st) { $ncDirty = '1' }
    }
    $ErrorActionPreference = 'Stop'
}
$idFlags = @("-DNC_COMMIT=\`"$ncCommit\`"", "-DNC_DIRTY=$ncDirty")
$versionUnits = @{}
foreach ($s in $units.Keys) { if ([System.IO.File]::ReadAllText($s) -match '#\s*include\s*"[^"]*version\.h"') { $versionUnits[$s] = 1 } }
$idFile = Join-Path $obj 'buildid.txt'
$idNow = "$ncCommit $ncDirty"
$idOld = if (Test-Path -LiteralPath $idFile) { [System.IO.File]::ReadAllText($idFile) } else { $null }
if ($idOld -ne $idNow) {
    foreach ($s in $versionUnits.Keys) { Remove-Item -LiteralPath (Get-ObjPath $s) -ErrorAction SilentlyContinue }
    [System.IO.File]::WriteAllText($idFile, $idNow)
}
Write-Host ("build: commit {0}{1}" -f $ncCommit, $(if ($ncDirty -eq '1') { ' (dirty)' } else { '' }))
$queue = New-Object System.Collections.Queue
foreach ($s in ($units.Keys | Sort-Object)) { if (Test-Stale $s) { $queue.Enqueue($s) } }
Write-Host ("build: {0} program(s), {1} source file(s), {2} to compile, {3} at a time" -f $want.Count, $units.Count, $queue.Count, $Jobs)
$failedUnits = @{}
$running = @()
$t0 = Get-Date
$timeUp = $false
while (($queue.Count -gt 0 -and -not $timeUp) -or $running.Count -gt 0) {
    if ($StopAfter -gt 0 -and ((Get-Date) - $t0).TotalSeconds -ge $StopAfter) { $timeUp = $true }
    while ($queue.Count -gt 0 -and -not $timeUp -and $running.Count -lt [Math]::Max(1, $Jobs)) {
        $s = $queue.Dequeue(); $o = Get-ObjPath $s; $log = "$o.log"
        $uf = if ($baselineUnits.ContainsKey($s)) { $baseFlags }
              elseif ($s -like '*_avx512.cpp') { $avx512Flags }
              elseif ($s -like '*_avx2.cpp') { $avx2Flags }
              else { $flags }
        if ($versionUnits.ContainsKey($s)) { $uf = @($uf) + $idFlags }
        $argl = @($uf) + @("`"$prefixMap`"") + @('-I', "`"$(Join-Path $root 'src')`"", '-I', "`"$(Join-Path $root 'src\prefill')`"", '-MMD', '-MF', "`"$o.d`"", '-c', "`"$s`"", '-o', "`"$o`"")
        $p = Start-Process -FilePath $env:NC_CXX -ArgumentList $argl -NoNewWindow -PassThru -RedirectStandardError $log
        $null = $p.Handle          # keeps the handle so that ExitCode is available after exit
        $running += , @($p, $s, $log, $o)
    }
    Start-Sleep -Milliseconds 250
    $still = @()
    foreach ($r in $running) {
        if ($r[0].HasExited) {
            $r[0].WaitForExit()
            $rel = $r[1].Substring($root.Length + 1)
            if ($r[0].ExitCode -ne 0) {
                Write-Host "COMPILE FAILED: $rel"
                Get-Content $r[2] | Select-Object -First 40 | ForEach-Object { Write-Host "  $_" }
                $failedUnits[$r[1]] = 1
                Remove-Item $r[3] -ErrorAction SilentlyContinue
            } else {
                $w = Get-Content $r[2] -ErrorAction SilentlyContinue
                if ($w) { Write-Host "compiled $rel (warnings: build\obj\$(Split-Path $r[2] -Leaf))" } else { Write-Host "compiled $rel" }
            }
        } else { $still += , $r }
    }
    $running = $still
}

if ($queue.Count -gt 0) {
    Write-Host ("INCOMPLETE: stopped after {0} s, {1} source file(s) left to compile; run the same command again" -f $StopAfter, $queue.Count)
    return
}

# ------------------------------------------------------------------------------------------------ link
$ErrorActionPreference = 'Continue'       # warnings of native programs on stderr must not stop the script
$failed = @()
foreach ($n in $want) {
    $bad = @($plan[$n] | Where-Object { $failedUnits.ContainsKey($_) })
    if ($bad.Count) { $failed += $n; Write-Host "NOT LINKED: $n (a source failed to compile)"; continue }
    $objs = @($plan[$n] | ForEach-Object { Get-ObjPath $_ })
    $libs = @(Get-Libs $n $plan[$n])
    if ($extraLink.ContainsKey($n)) { $libs += $extraLink[$n] }
    $exe = Join-Path $out "$n.exe"
    & $env:NC_CXX @flags -o $exe @objs @libs
    if ($LASTEXITCODE -ne 0) { $failed += $n; Write-Host "LINK FAILED: $n"; continue }
    Write-Host "built build\$n.exe"
    if ($n -eq 'nc' -and $env:NC_NVRTC -and (Test-Path -LiteralPath $env:NC_NVRTC)) {
        # nc.exe compiles its GPU kernels at run time with NVIDIA's NVRTC: its two DLLs go next to build\nc.exe so that it
        # runs without the toolchain's environment (tools\make_dist.ps1 also puts them in dist\)
        Get-ChildItem (Split-Path $env:NC_NVRTC) -Filter 'nvrtc*.dll' | Where-Object { $_.Name -notmatch '\.alt\.' } |
            ForEach-Object { Copy-Item -LiteralPath $_.FullName $out -Force }
    }
}
if ($failed.Count) { throw "build failed: $($failed -join ', ')" }

# ------------------------------------------------------------------------------------------------ check
if ($runCheck) {
    $scratch = Join-Path $out 'check'
    New-Item -ItemType Directory -Force $scratch | Out-Null
    $results = @()
    foreach ($c in $checkList) {
        $n = $c[0]
        $a = @($c | Select-Object -Skip 1 | ForEach-Object { $_ -replace '\{out\}', $scratch })
        Write-Host "=== $n $($a -join ' ')"
        Push-Location $scratch
        try { & (Join-Path $out "$n.exe") @a; $code = $LASTEXITCODE } finally { Pop-Location }
        if ($n -eq 't_npzw' -and $code -eq 0) {
            & $env:NC_PY -I (Join-Path $root 'tests\t_npzw.py') $scratch; $code = $LASTEXITCODE
        }
        $results += [pscustomobject]@{ test = "$n $($a -join ' ')".Trim(); exit = $code }
    }
    $results | Format-Table -AutoSize | Out-String | Write-Host
    $nf = @($results | Where-Object { $_.exit -ne 0 }).Count
    if ($nf) { throw "check: $nf test(s) failed" }
    Write-Host 'check: every test passed'
}
