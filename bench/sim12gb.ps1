# sim12gb.ps1 - runs the engine on a 16 GB card as if the card had 12 GB, and compares the tokens with known hashes.
#
# Two ways, because neither shows everything:
#   reserve   --vram-reserve-mb 5120: the engine leaves 5 GB free instead of 1. The slab, the caches and the plan of long prompts
#             see a small card. A second program reads every 20 ms how much memory is physically free: the step fails when that was
#             ever less than what a 12 GB card (12,282 MB) lacks and 256 MB, so an allocation that forgets the reserve shows too.
#   hold      tools\vramhold.cpp really takes the difference between the two cards while the engine loads and works, with the usual
#             reserve and a slab of at most -SlabGB. Not for long prompts: Windows counts the held memory as free or not, depending
#             on how full the card is, so the free memory that CUDA reports jumps by 4 GB. A real 12 GB card has no such jump.
# Neither is a 12 GB card: another generation, a slower bus and the limits of its driver stay untested.
#
#   .\bench\sim12gb.ps1 -Exe dist\nc.exe -Hold build\vramhold.exe -Checkpoint D:\models\nano -Refs refs -Out out [-Sections 9]
#
# -Refs: a folder with refs.json, {"prompts":[{"name","file","tokens","hash"}],"chats":[{"name","file","seed","effort","tokens","hash"}]}:
#   prompts are token ids (nc bench --ids-file) after which `tokens` tokens are generated, chats are texts (nc run --prompt-file).
#   The hash is that of the generated ids of a run with all the memory of the card (docs/CORRECTNESS.md has those of the four chats).
# The picture is drawn by this script, 1540 x 1540; its answer is compared with a run of the same program without a limit.
# Work is cut into sections of at most -MaxSectionSec seconds; with -LockScript each one runs inside Invoke-WithGpuLock's lock.
# A step whose result exists in -Out is not run again (delete <step>.json to repeat it). No program is ever stopped by force.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Hold,
    [Parameter(Mandatory = $true)][string]$Checkpoint,
    [Parameter(Mandatory = $true)][string]$Refs,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$ExpertFile = '', [string]$ExpertFile2 = '', [string]$Usage = '', [string]$KernelCache = '',
    [string]$LockScript = '', [int]$LockWaitSec = 7200,
    [double]$RamGB = 14, [double]$GenRamGB = 20, [double]$RamMarginGB = 3.5,
    [int]$CardMB = 12282, [int]$ReserveMB = 5120, [double]$SlabGB = 4.2, [int]$Port = 8391,
    [int]$MaxSectionSec = 590, [int]$Sections = 1, [string[]]$Only = @(), [switch]$List
)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture
function Full([string]$p) { if ($p) { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) } else { '' } }
$Exe = Full $Exe; $Hold = Full $Hold; $Checkpoint = Full $Checkpoint; $Refs = Full $Refs; $Out = Full $Out
$ExpertFile = Full $ExpertFile; $ExpertFile2 = Full $ExpertFile2; $Usage = Full $Usage
$KernelCache = if ($KernelCache) { Full $KernelCache } else { Join-Path $Out 'kernels' }
$null = New-Item -ItemType Directory -Force $Out
$ref = [IO.File]::ReadAllText((Join-Path $Refs 'refs.json')) | ConvertFrom-Json
if (-not ('Sim12.Fnv' -as [type])) {
    Add-Type -TypeDefinition 'namespace Sim12 { public static class Fnv { public static string Hash(int[] ids) { unchecked { ulong h = 0xCBF29CE484222325UL; foreach (int v in ids) for (int k = 0; k < 4; k++) { h ^= (byte)(v >> (8 * k)); h *= 0x100000001b3UL; } return h.ToString("x16"); } } } }'
}

# ---------------------------------------------------------------------------------------------- the steps, with a cautious length in seconds
$steps = New-Object System.Collections.Generic.List[object]
function Add-Step($name, $way, $kind, $item, $ram, $extra, $sec) { $steps.Add([pscustomobject]@{ Name = $name; Way = $way; Kind = $kind; Item = $item; Ram = $ram; Extra = $extra; Sec = $sec }) }
$c0 = @($ref.chats)[0]
Add-Step "hold_chat_$($c0.name)" 'hold' 'chat' $c0 $RamGB @() 70                        # first: loading, with the memory really gone
function Get-PromptSec($p) { 50 + [int]((Get-Item -LiteralPath (Join-Path $Refs $p.file)).Length / 5000) }
foreach ($p in $ref.prompts) { Add-Step "reserve_$($p.name)" 'reserve' 'prompt' $p $RamGB @() (Get-PromptSec $p) }
Add-Step 'full_picture' 'full' 'picture' $null $RamGB @() 60
Add-Step 'reserve_picture' 'reserve' 'picture' $null $RamGB @() 60
Add-Step 'hold_picture' 'hold' 'picture' $null $RamGB @() 60
foreach ($c in $ref.chats) {
    Add-Step "reserve_gen_$($c.name)" 'reserve' 'chat' $c $GenRamGB @('--mtp-spec', 'off') 70
    Add-Step "reserve_mtp_$($c.name)" 'reserve' 'chat' $c $GenRamGB @('--mtp-spec', 'on') 70
}
$pl = @($ref.prompts)[-1]
Add-Step "reserve_mtp_$($pl.name)" 'reserve' 'prompt' $pl $RamGB @('--mtp-spec', 'on') (20 + (Get-PromptSec $pl))
if ($Only.Count) { $keep = @($steps | Where-Object { $_.Name -in $Only }); if (-not $keep.Count) { throw "no such step; there are: $(($steps | ForEach-Object Name) -join ', ')" } } else { $keep = $steps.ToArray() }
function Get-Result($s) { $f = Join-Path $Out "$($s.Name).json"; if (Test-Path -LiteralPath $f) { [IO.File]::ReadAllText($f) | ConvertFrom-Json } }
function Show-Results {
    foreach ($s in $keep) {
        $r = Get-Result $s
        if ($r) { '{0,-22} {1,-5} ids {2} {3}| {4} GB of RAM | slots {5} | segments {6} | ttft {7} s | {8} tokens/s | lowest free VRAM {9} MB | {10}' -f $s.Name, $r.verdict, $r.hash, $(if ($r.want -and $r.want -ne $r.hash) { "(expected $($r.want)) " } else { '' }), $r.ram_gb, $r.slots, $r.segments, $r.ttft_s, $r.tokens_per_s, $r.lowest_free_mb, $r.note }
        else { '{0,-22} to do' -f $s.Name }
    }
}
if ($List) { Show-Results; return }

$counter = New-Object System.Diagnostics.PerformanceCounter('Memory', 'Available MBytes')
function Wait-Ram([double]$need) { $a = $counter.NextValue() / 1024; for ($i = 0; $i -lt 20 -and $a -lt $need; $i++) { Start-Sleep -Seconds 1; $a = $counter.NextValue() / 1024 }; $a }
# a folder that ends in "\" would take the closing quotation mark with it: backslashes before a mark are doubled
function Quote($a) { ($a | ForEach-Object { if ("$_" -match '[\s"]' -or "$_" -eq '') { '"' + (("$_" -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"' } else { "$_" } }) -join ' ' }
function Start-Holder([int]$mb, [string]$log, [string]$stop) {
    Remove-Item -LiteralPath $stop -Force -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath $Hold -ArgumentList (Quote @('--mb', $mb, '--seconds', 540, '--parent', $PID, '--stop', $stop)) -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $p.Handle
    for ($i = 0; $i -lt 150; $i++) {
        if ((Test-Path -LiteralPath $log) -and (Select-String -LiteralPath $log -Pattern '^READY' -Quiet)) { return $p }
        if ($p.HasExited) { break }
        Start-Sleep -Milliseconds 100
    }
    if (-not $p.HasExited) { $null = New-Item -ItemType File -Force $stop; $p.WaitForExit() }
    throw "vramhold did not start: $(Get-Content -LiteralPath $log, "$log.err" -ErrorAction SilentlyContinue)"
}
function Read-Probe {
    $t = "$(& $Hold --probe)"
    if ($t -notmatch 'total (\d+) MB, physically free (\d+) MB, CUDA reports (\d+) of (\d+) MB') { throw "vramhold --probe: $t" }
    [pscustomobject]@{ Total = [int]$Matches[1]; Free = [int]$Matches[2]; Cuda = [int]$Matches[3] }
}
function New-Picture([string]$file) {
    if (Test-Path -LiteralPath $file) { return }
    Add-Type -AssemblyName System.Drawing
    $b = New-Object System.Drawing.Bitmap 1540, 1540
    $g = [System.Drawing.Graphics]::FromImage($b)
    $g.Clear([System.Drawing.Color]::White)
    $g.FillEllipse([System.Drawing.Brushes]::Red, 150, 520, 480, 480)
    $g.FillRectangle([System.Drawing.Brushes]::Blue, 900, 560, 420, 420)
    $g.Dispose(); $b.Save($file, [System.Drawing.Imaging.ImageFormat]::Png); $b.Dispose()
}
# one picture through a server of its own on 127.0.0.1; the server ends by the line "quit"
function Invoke-Picture([string[]]$common, [string]$base) {
    $pic = Join-Path $Out 'picture.png'; New-Picture $pic
    $si = New-Object System.Diagnostics.ProcessStartInfo $Exe, (Quote (@('serve', '--port', $Port, '--quit-on-stdin', '--config', 'off', '--ctx', 32768, '--data-dir', "$base.data") + $common))
    $si.UseShellExecute = $false; $si.CreateNoWindow = $true; $si.RedirectStandardInput = $true; $si.RedirectStandardOutput = $true; $si.RedirectStandardError = $true
    $p = [System.Diagnostics.Process]::Start($si); $o = $p.StandardOutput.ReadToEndAsync(); $e = $p.StandardError.ReadToEndAsync()
    $answer = ''; $why = ''
    try {
        for ($i = 0; $i -lt 240; $i++) {
            if ($p.HasExited) { throw 'the server ended while loading' }
            try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 5; if ($h.status -eq 'ok') { break } } catch {}
            Start-Sleep -Milliseconds 500
        }
        $body = @{ model = 'm'; max_tokens = 200; seed = 5; reasoning_effort = 'low'; messages = @(@{ role = 'user'; content = @(
            @{ type = 'text'; text = 'Which shapes and colours are in the picture, from left to right? One sentence.' },
            @{ type = 'image_url'; image_url = @{ url = 'data:image/png;base64,' + [Convert]::ToBase64String([IO.File]::ReadAllBytes($pic)) } }) }) } | ConvertTo-Json -Depth 8 -Compress
        $answer = (Invoke-WebRequest "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -UseBasicParsing -TimeoutSec 400).Content
    } catch { $why = "$_" }
    finally {
        try { $p.StandardInput.WriteLine('quit'); $p.StandardInput.Close() } catch {}
        $p.WaitForExit()
        [IO.File]::WriteAllText("$base.out", $o.Result + "`n" + $answer); [IO.File]::WriteAllText("$base.err", $e.Result)
        Remove-Item -LiteralPath "$base.data" -Recurse -Force -ErrorAction SilentlyContinue
    }
    [pscustomobject]@{ Exit = $p.ExitCode; Hash = $(if ($answer -match '"output_ids_hash"\s*:\s*"([0-9a-f]+)"') { $Matches[1] } else { '' }); Why = $why }
}

function Invoke-Step($s) {
    $base = Join-Path $Out $s.Name
    $ram = $s.Ram; $note = @()
    if ($ram -gt $RamGB -and (Wait-Ram ($ram + $RamMarginGB)) -lt $ram + $RamMarginGB) { $note += "$ram GB of RAM asked, not free"; $ram = $RamGB }
    $a = Wait-Ram ($ram + $RamMarginGB)
    if ($a -lt $ram + $RamMarginGB) { "{0}: not run, {1:N1} GiB of RAM available, {2} needed" -f $s.Name, $a, ($ram + $RamMarginGB); return }
    $before = Read-Probe
    $mb = if ($s.Way -eq 'hold') { $before.Total - $CardMB } else { 0 }
    $reserve = 1024
    if ($s.Way -eq 'reserve') { $reserve = $ReserveMB }
    $stop = "$base.stop"
    $holder = Start-Holder $mb "$base.hold" $stop
    $usageCopy = "$base.usage"
    try {
        if ($mb -gt 0) {
            $now = Read-Probe
            $note += "held $($before.Free - $now.Free) MB, CUDA reports $($now.Cuda) MB free"
        }
        if ($Usage) { Copy-Item -LiteralPath $Usage -Destination $usageCopy -Force }
        $common = @('--ckpt', $Checkpoint, '--ram-gb', $ram.ToString($inv), '--vram-reserve-mb', $reserve, '--usage', $usageCopy, '--kernel-cache', $KernelCache)
        if ($ExpertFile) { $common += '--expfile', $ExpertFile }
        if ($ExpertFile2) { $common += '--expfile2', $ExpertFile2 }
        if ($mb -gt 0) { $common += '--vram-gb', $SlabGB.ToString($inv) }
        $common += $s.Extra
        $json = "$base.report.json"; Remove-Item -LiteralPath $json -Force -ErrorAction SilentlyContinue
        $want = if ($s.Item) { $s.Item.hash } else { '' }
        $hash = ''; $exit = 0
        if ($s.Kind -eq 'picture') {
            $r = Invoke-Picture $common $base
            $exit = $r.Exit; $hash = $r.Hash; if ($r.Why) { $note += $r.Why }
            if ($s.Name -ne 'full_picture') { $f = Join-Path $Out 'full_picture.json'; if (Test-Path -LiteralPath $f) { $want = ([IO.File]::ReadAllText($f) | ConvertFrom-Json).hash } }
        } else {
            $file = Join-Path $Refs $s.Item.file
            $av = if ($s.Kind -eq 'prompt') { @('bench', '--ids-file', $file, '--tokens', $s.Item.tokens, '--ingest-verbose') } else { @('run', '--prompt-file', $file, '--seed', $s.Item.seed, '--effort', $s.Item.effort, '--max-tokens', $s.Item.tokens) }
            $p = Start-Process -FilePath $Exe -ArgumentList (Quote ($av + $common + @('--json', $json))) -Wait -PassThru -NoNewWindow -WorkingDirectory $Out -RedirectStandardOutput "$base.out" -RedirectStandardError "$base.err"
            $exit = $p.ExitCode
        }
    } finally {
        $null = New-Item -ItemType File -Force $stop
        $holder.WaitForExit()
        Remove-Item -LiteralPath $stop, $usageCopy, "$usageCopy.tmp" -Force -ErrorAction SilentlyContinue
    }
    $j = if (Test-Path -LiteralPath $json) { [IO.File]::ReadAllText($json) | ConvertFrom-Json }
    if ($j) { $hash = [Sim12.Fnv]::Hash([int[]]$j.generated_ids) }
    $err = if (Test-Path -LiteralPath "$base.err") { [IO.File]::ReadAllText("$base.err") } else { '' }
    $end = "$(Get-Content -LiteralPath "$base.hold" | Select-Object -Last 1)"
    $low = if ($end -match 'lowest physically free VRAM (\d+) MB') { [int]$Matches[1] } else { -1 }
    if ($exit) { $note += "exit $exit; " + (($err.Trim() -split "`n") | Select-Object -Last 1) }
    if ($j -and $j.ingest -and $j.ingest.tried -and $j.ingest.result -ne 'pass') { $note += "the long-prompt pass did not run: $($j.ingest.note)" }
    if ("$($s.Extra)" -match 'mtp-spec on' -and $err -match 'MTP head +not available[^\r\n]*|--mtp-spec on: generation without it[^\r\n]*') { $note += $Matches[0] }
    $need = $before.Total - $CardMB + 256
    if ($s.Way -eq 'reserve' -and $low -lt $need) { $note += "does not fit on the smaller card: $low MB free at the lowest, $need needed" }
    $bad = $exit -or -not $hash -or ($want -and $hash -ne $want) -or "$note" -match 'pass did not run|MTP head|without it|does not fit'
    $res = [ordered]@{ verdict = $(if ($bad) { 'FAIL' } elseif (-not $want) { 'ran' } else { 'ok' }); hash = $hash; want = $want; way = $s.Way; ram_gb = $ram; reserve_mb = $reserve
        slots = $(if ($j) { $j.effective.slab_slots_start } elseif ($err -match 'expert slab [\d.]+ GB \((\d+) slots\)') { [int]$Matches[1] })
        segments = $(if ($j -and $j.ingest.segments) { "$($j.ingest.segments) x $($j.ingest.segment)" } else { '-' })
        ttft_s = $(if ($j) { [math]::Round($j.ttft_s, 2) }); tokens_per_s = $(if ($j) { [math]::Round($j.gen_tps, 2) })
        lowest_free_mb = $low; card_free_before_mb = $before.Free; note = ($note -join '; ') }
    [IO.File]::WriteAllText("$base.json", ($res | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
}

for ($n = 0; $n -lt $Sections; $n++) {
    $todo = @($keep | Where-Object { -not (Get-Result $_) })
    if (-not $todo.Count) { break }
    $body = {
        $t0 = Get-Date; $ran = 0
        foreach ($s in $todo) {
            if ($s.Kind -eq 'picture' -and $s.Way -ne 'full' -and -not (Test-Path -LiteralPath (Join-Path $Out 'full_picture.json'))) { "$($s.Name): needs full_picture first"; continue }
            $used = ((Get-Date) - $t0).TotalSeconds
            if ($used + $s.Sec -gt $MaxSectionSec) { continue }
            Invoke-Step $s; $ran++
        }
        'section of {0:N0} s, {1} steps' -f ((Get-Date) - $t0).TotalSeconds, $ran
    }
    if ($LockScript) {
        . $LockScript
        Enter-GpuLock -Name 'sim 12 GB' -TimeoutSec $LockWaitSec
        try { & $body } finally { Exit-GpuLock }
    } else { & $body }
    if ($n + 1 -lt $Sections) { Start-Sleep -Seconds 5 }
}
Show-Results
