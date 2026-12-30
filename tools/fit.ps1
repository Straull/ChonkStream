# fit.ps1 - ChonkStream: does this PC fit, and with which settings? Reads the GPU, the RAM, the processor and the free
# disk space, and proposes --ram-gb, the VRAM reserve, the context and whether the faster files are worth building.
# It reads only; it starts no engine and changes nothing.
#
#   powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1                  this PC
#   powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1 -Table           cards of 12, 16, 24 GB x RAM of 16 to 128 GB
#   powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1 -VramGB 24 -RamGB 64 [-Avx512 yes|no]   another machine
#
# Where the numbers come from. Every speed and memory figure below is a measurement of docs/PERFORMANCE.md or its history, all made
# on ONE machine: a 16 GB card (15.9 GiB reported), 32 GB of RAM (31.1 GiB usable), an 8-core processor with AVX-512,
# one NVMe SSD, both expert files. That machine with 32 GB is the only "measured" configuration. Everything else is an
# ESTIMATE derived from those figures, and fit.ps1 says so on every line:
#   - VRAM (1.4.0): 2,900 experts in VRAM with a reserve of 256 MB, 2,528 with 1024 MB; one expert takes 3.34 MB.
#   - RAM: 23.8 to 25.0 GiB of the 31.1 GiB were available on the empty machine (about 6.7 GiB for Windows and the rest);
#     the default arena is the available RAM minus 3 GiB; the pass for long prompts needed about 3.4 GiB above the arena.
#   - Arena contents: 6,843 experts in 20 GiB with the second expert file's compact records (1.4.0), 6,746 in 21 GiB with
#     full records (1.0.1): about 342 and 321 experts per GiB. The model has 14,336 experts.
#   - Speed, median of four prompts, 256 tokens, learnt statistics. 1.4.0: 108.16 tokens/s at 17 GiB and 118.24 at 20 GiB
#     (reserve 256 MB), 117.41 with no option at all (20.3 to 21.0 GiB, 1024 MB). Lower arenas were not measured with it:
#     76.17 at 12 GiB is of 1.3.0, 34.14 at 6 GiB of 1.1.0 (prompt `code` only). 1.5.0 gave 122.40 at 20 GiB and 121.39 with
#     no option; 17 GiB was not measured with it, so the estimates stay with 1.4.0.
#   - Context: 262,144 tokens by default; one prompt of 1,045,097 tokens was read with 1.4.0 at 17 GiB (521.4 s).
#   - 1.4.0 at 20 GiB, reserve 256 MB, on the same machine: 109.99 tokens/s with the AVX2 kernel forced (no processor without
#     AVX-512 was tried), 106.81 without the two expert files.
# Disk sizes are those of the installation guide (sizes, not measurements).
[CmdletBinding()]
param(
    [switch]$Table,
    [string]$VramGB = '',
    [string]$RamGB = '',
    [ValidateSet('', 'yes', 'no')][string]$Avx512 = '',
    [string]$Root = ''
)
$ErrorActionPreference = 'Continue'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
if (-not $Root) { $Root = Split-Path $PSScriptRoot }
$Root = [IO.Path]::GetFullPath($Root)

# ---------------------------------------------------------------------------------------------- the documented figures
$F = @{
    RefVramGiB = 15.9; RefRamGiB = 31.1; RefAvailGiB = 24.4                          # reference machine
    DenseGiB = 6.10; SlotGiB = (3342336 / 1GB); Slots1024 = 2528; Slots256 = 2900    # VRAM model (see the header)
    OsGiB = 6.7; DefaultMarginGiB = 3.0; PassMarginGiB = 3.4; MaxMeasuredArena = 21.0; MinMeasuredArena = 6.0
    PerGiBCompact = (6843 / 20.0); PerGiBFull = (6746 / 21.0); Experts = 14336
}
# tokens/s against arena, four prompts: 1.3.0 at 12 GiB, 1.4.0 at 17 GiB and at default settings (20.3 to 21.0 GiB)
$Speed = @( @(12.0, 76.17), @(17.0, 108.16), @(20.3, 117.41), @(21.0, 117.41) )

function Get-SpeedAt([double]$Arena) {
    # linear between measured points; $null outside them
    if ($Arena -lt $Speed[0][0] - 0.01 -or $Arena -gt $Speed[-1][0] + 0.01) { return $null }
    for ($i = 1; $i -lt $Speed.Count; $i++) {
        $a = $Speed[$i - 1]; $b = $Speed[$i]
        if ($Arena -le $b[0] + 0.01) { return $a[1] + ($b[1] - $a[1]) * ([math]::Max(0, $Arena - $a[0]) / ($b[0] - $a[0])) }
    }
    return $Speed[-1][1]
}

# ---------------------------------------------------------------------------------------------- the advice for one machine
function Get-Fit([double]$Vram, [double]$Ram, $HasAvx512, [bool]$IsThisPc, [double]$AvailNow = -1) {
    $r = [ordered]@{ Vram = $Vram; Ram = $Ram; Verdict = ''; Measured = $false; Lines = New-Object System.Collections.Generic.List[string]; RamGb = $null; Reserve = 1024; Ctx = 262144; Exp2 = ''; Speed = '' }
    $r.Measured = ([math]::Abs($Vram - 16) -lt 1.2 -and [math]::Abs($Ram - 32) -lt 1.5 -and $HasAvx512 -ne $false)
    $est = if ($r.Measured) { 'measured' } else { 'estimate' }
    if ($Vram -lt 11.5) { $r.Verdict = 'cannot work'; $r.Lines.Add(("{0:N0} GB of VRAM: below 12 GB is not supported; the weights that always stay on the GPU take about {1:N1} GiB on their own (estimate)." -f $Vram, $F.DenseGiB)); return $r }
    if ($Ram -lt 15.5) { $r.Verdict = 'cannot work'; $r.Lines.Add(("{0:N0} GB of RAM: below 16 GB is not supported (the smallest arena ever measured is 6 GiB, and Windows needs about {1:N1} GiB beside it)." -f $Ram, $F.OsGiB)); return $r }
    $usable = $Ram * ($F.RefRamGiB / 32.0)
    $avail = $usable - $F.OsGiB
    if ($AvailNow -ge 0) { $avail = $AvailNow }
    # VRAM: expert slots at both reserves
    $tot = $Vram * ($F.RefVramGiB / 16.0)
    $slots1024 = [math]::Max(0, [int]($F.Slots1024 + ($tot - $F.RefVramGiB) / $F.SlotGiB))
    $slots256 = [math]::Max(0, [int]($F.Slots256 + ($tot - $F.RefVramGiB) / $F.SlotGiB))
    # RAM arena
    # the arena that would hold every expert not in VRAM: with full records, and with the compact ones
    $ceilFull = [math]::Ceiling((($F.Experts - $slots1024) / $F.PerGiBFull) * 2) / 2
    $ceilCompact = [math]::Ceiling((($F.Experts - $slots1024) / $F.PerGiBCompact) * 2) / 2
    $arena = [math]::Floor(($avail - $F.PassMarginGiB) * 2) / 2
    $roomy = ($arena -ge $ceilFull)                                                  # RAM enough without compact records
    $useCompact = ($HasAvx512 -ne $false -and -not $roomy)
    $perGiB = if ($useCompact) { $F.PerGiBCompact } else { $F.PerGiBFull }
    $ceiling = if ($useCompact) { $ceilCompact } else { $ceilFull }
    $defArena = $avail - $F.DefaultMarginGiB
    if ($arena -gt $ceiling) { $arena = $ceiling }
    if ($arena -lt 1) {
        $r.Verdict = 'cannot work'
        $r.Lines.Add(("about {0:N1} GiB of RAM available{1}: too little for an expert arena next to the rest." -f $avail, $(if ($AvailNow -ge 0) { ' now' } else { ' (estimate)' })))
        return $r
    }
    $r.RamGb = $arena.ToString([Globalization.CultureInfo]::InvariantCulture)
    $r.Verdict = if ($r.Measured) { 'works (measured)' } elseif ($Vram -lt 15) { $(if ([math]::Abs($Ram - 32) -lt 1.5) { 'simulated, not confirmed' } else { 'might work (never tried)' }) } else { 'should work (estimate)' }
    if ($Vram -lt 15) { $r.Lines.Add('Cards of 12 GB: simulated on a 16 GB card with 32 GB of RAM, not yet confirmed on a real one (docs\TROUBLESHOOTING.md, "Other hardware"). Long prompts are read in smaller parts.') }

    # VRAM reserve
    $r.Reserve = 1024
    $r.Lines.Add(("VRAM: about {0:N0} expert slots with the default 1024 MB reserve, {1:N0} with 256 MB ({2}; reference: 2,528 / 2,900)." -f $slots1024, $slots256, $est))
    if ($Vram -ge 15) { $r.Lines.Add('VRAM reserve: keep 1024 MB (default). 256 MB with --ram-gb 20 gave 118.24 tokens/s on the reference machine, against 117.41 with no option (1.4.0), and only on an otherwise idle card: the card also drives the display.') }
    else { $r.Lines.Add('VRAM reserve: keep 1024 MB; do not lower it on a small card (more risk of running out, no measurement).') }

    # RAM
    $r.Lines.Add(("RAM: about {0:N1} GiB available{1}; the engine's default arena would be about {2:N1} GiB." -f $avail, $(if ($AvailNow -ge 0) { ' now' } else { " on an empty machine ($est)" }), $defArena))
    if ($arena -ge $ceiling) {
        $r.Lines.Add(("--ram-gb {0}: holds every expert that is not in VRAM (about {1:N0} experts per GiB); more RAM brings nothing (estimate: never measured above 22.5 GiB)." -f $r.RamGb, $perGiB))
    } elseif ($arena -gt $F.MaxMeasuredArena) {
        $r.Lines.Add(("--ram-gb {0}: more than was measured with 1.4.0 (1.3.0: 21.5 GiB gave 108.19 tokens/s against 105.36 at 20, short prompts only); leave about 3.4 GiB above the arena for long prompts." -f $r.RamGb))
    } else {
        $r.Lines.Add(("--ram-gb {0}: leaves about 3.4 GiB above the arena, what the pass for long prompts needed on the reference machine. The engine default (available minus 3 GiB) is as fast for short prompts." -f $r.RamGb))
    }
    $sp = $null
    if ([math]::Abs($Vram - 16) -lt 1.2) {
        $sp = Get-SpeedAt ([math]::Min($arena, 21.0))
        if ($sp) {
            $label = if ($r.Measured -and $arena -ge 20.3) { 'measured on the reference machine with version 1.4.0; version 1.5.0 gave 121 there' } else { 'estimate, interpolated between 12 GiB, version 1.3.0, and 17 and 21 GiB, version 1.4.0' }
            $r.Speed = ('about {0:N0} tokens/s ({1})' -f $sp, $label)
            if ($arena -gt 21) { $r.Speed += '; above 21 GiB not measured' }
        } elseif ($arena -lt $F.MinMeasuredArena) { $r.Speed = 'not measured with so little RAM; the smallest arena ever tried, 6 GiB, gave 34.14 tokens/s with version 1.1.0 on one prompt' }
        else { $r.Speed = 'not measured with 1.3.0 or later; 6 GiB gave 34.14 tokens/s with version 1.1.0 on one prompt, 12 GiB gave 76.17 with 1.3.0' }
        if ($r.Speed) { $r.Speed += '. All with AVX-512 and both faster files' + $(if ($HasAvx512 -eq $false) { ': this processor has no AVX-512, so expect less: at 20 GiB the reference machine gave 109.99 tokens/s instead of 118.24 with the AVX2 kernel forced (1.4.0)' } else { '; the small start without these files gave 106.81 tokens/s instead of 118.24 at 20 GiB (1.4.0)' }) }
    } else {
        $r.Speed = if ($Vram -gt 16) { 'no figure: only a 16 GB card was measured (more expert slots in VRAM should help, by an unmeasured amount)' } else { 'no figure: only a 16 GB card was measured (fewer expert slots in VRAM: slower than the 16 GB figures, by an unmeasured amount)' }
    }
    $r.Lines.Add("Speed: $($r.Speed).")

    # context
    if ($Vram -lt 15) {
        $r.Ctx = 65536
        $r.Lines.Add(("Context: --ctx 65536 suggested. Its caches come out of the expert slots (1.36 GB at 259K on the reference card); with about {0:N0} slots a long context leaves few (estimate; 262,144 is validated on the 16 GB card only)." -f $slots1024))
    } else {
        $r.Ctx = 262144
        $r.Lines.Add('Context: 262,144 tokens by default, up to 1,048,576 with --ctx 1048576. On the reference machine a prompt of 1,045,097 tokens was read in 8.7 minutes with --ram-gb 17 (one run); it left 5.3 GB of RAM free at the lowest, so start nothing else beside it.')
    }

    # second expert file
    if ($HasAvx512 -eq $false) {
        $r.Exp2 = 'no'; $r.Lines.Add('Second expert file: not built by default: this processor has no AVX-512, and the gain was measured only with it. The engine can use the file (install.ps1 -ExpertFile2 PATH, 46.5 GB of disk): the same RAM then holds about 6 % more experts.')
    } elseif ($roomy) {
        $r.Exp2 = 'no'; $r.Lines.Add(("Second expert file: little or nothing to gain: {0} GiB already holds every expert with full records (estimate); leave it out (-FastFiles -SkipExpertFile2) and keep 46.5 GB of disk." -f $r.RamGb))
    } else {
        $r.Exp2 = if ($HasAvx512 -eq $true) { 'yes' } else { 'probably' }
        $r.Lines.Add(("Second expert file: worth it{0}: the same RAM holds more experts (6,843 in 20 GiB with it, 6,746 in 21 GiB without). It costs 46.5 GB of disk and about 110 GB free while it is built." -f $(if ($HasAvx512 -eq $true) { '' } else { ' if the processor has AVX-512 (F, BW, VL, VBMI, VNNI; the engine checks at start)' })))
    }
    return $r
}

function Get-StartLine($r) {
    if (-not $r.RamGb) { return '' }
    $ea = @()
    if ($r.Ctx -ne 262144) { $ea += "--ctx $($r.Ctx)" }
    $line = ".\start.bat -RamGB $($r.RamGb)"
    if ($ea.Count) { $line += " -EngineArgs '$($ea -join ' ')'" }
    return $line
}

# ---------------------------------------------------------------------------------------------- the grid
if ($Table) {
    Write-Host ''; Write-Host 'ChonkStream: settings by machine (only 16 GB VRAM + 32 GB RAM was measured; every other cell is an estimate)' -ForegroundColor Cyan
    Write-Host 'Processor with AVX-512 assumed; without it the second expert file is not built by default, the same RAM then holds about 6 % fewer experts, and the reference machine gave 109.99 instead of 118.24 tokens/s at 20 GiB (1.4.0). Speeds: of 1.4.0, with both faster files.' -ForegroundColor DarkGray
    Write-Host ''
    Write-Host ('  {0,-6} {1,-6} {2,-26} {3,-9} {4,-8} {5,-6} {6}' -f 'VRAM', 'RAM', 'verdict', '--ram-gb', 'ctx', 'exp2', 'speed')
    foreach ($v in @(12, 16, 24)) {
        foreach ($m in @(16, 24, 32, 48, 64, 96, 128)) {
            $r = Get-Fit $v $m $true $false
            $sp = if ($r.Speed -match '^about (\d+) tokens/s') { $num = $Matches[1]; $(if ($r.Speed -match 'above 21') { '>=' } else { '~' }) + "$num tok/s" + $(if ($r.Measured) { ' (measured)' } elseif ($r.Speed -match 'above 21') { ' (estimate; >21 GiB not measured)' } else { ' (estimate)' }) } elseif ($r.Speed -match 'version 1\.1\.0 on one') { 'not measured (34 tok/s at 6 GiB with 1.1.0)' } elseif ($r.Speed) { 'not measured' } else { '' }
            $ctx = if ($r.RamGb) { if ($r.Ctx -eq 262144) { '256K-1M' } else { '64K' } } else { '' }
            Write-Host ('  {0,-6} {1,-6} {2,-26} {3,-9} {4,-8} {5,-6} {6}' -f "$v GB", "$m GB", $r.Verdict, $(if ($r.RamGb) { $r.RamGb } else { '' }), $ctx, $r.Exp2, $sp) -ForegroundColor $(if ($r.Measured) { 'Green' } elseif ($r.Verdict -eq 'cannot work') { 'Red' } else { 'Gray' })
        }
    }
    Write-Host ''
    Write-Host '  --ram-gb leaves about 3.4 GiB above the arena (what long prompts needed); the engine default (available minus 3 GiB) is fine for short prompts.' -ForegroundColor DarkGray
    Write-Host '  RAM figures assume an otherwise empty machine (about 6.7 GiB for Windows, as on the reference machine); a browser or a game takes more.' -ForegroundColor DarkGray
    Write-Host '  12 GB cards: simulated on a 16 GB card with 32 GB of RAM, not yet confirmed on a real one.' -ForegroundColor DarkGray
    exit 0
}

# ---------------------------------------------------------------------------------------------- a given or this machine
function Read-Amount([string]$Text, [string]$Name) {
    # "12,5" and "12.5" are the same amount: PowerShell alone reads the first one as 125
    $t = $Text.Trim()
    if (-not $t) { return 0.0 }
    if ($t -notmatch '^\d{1,5}([.,]\d+)?$') { Write-Host "$Name $Text is not an amount in GB: write $Name 12 or $Name 12.5" -ForegroundColor Red; exit 1 }
    return [double]::Parse($t.Replace(',', '.'), [Globalization.CultureInfo]::InvariantCulture)
}
$vramAsked = Read-Amount $VramGB '-VramGB'; $ramAsked = Read-Amount $RamGB '-RamGB'
if ($vramAsked -gt 0 -or $ramAsked -gt 0) {
    if ($vramAsked -le 0) { $vramAsked = 16 }; if ($ramAsked -le 0) { $ramAsked = 32 }
    $a5 = if ($Avx512 -eq 'yes') { $true } elseif ($Avx512 -eq 'no') { $false } else { $null }
    $r = Get-Fit $vramAsked $ramAsked $a5 $false
    Write-Host ''; Write-Host ("ChonkStream fit for {0} GB of VRAM and {1} GB of RAM: {2}" -f $vramAsked, $ramAsked, $r.Verdict) -ForegroundColor Cyan
    foreach ($l in $r.Lines) { Write-Host "  $l" }
    $sl = Get-StartLine $r; if ($sl) { Write-Host ''; Write-Host "  Suggested: $sl" -ForegroundColor Cyan }
    if (-not $r.Measured) { Write-Host '  Everything above is an estimate from the reference machine (16 GB card, 32 GB RAM): no other configuration was measured.' -ForegroundColor Yellow }
    exit 0
}

Write-Host ''; Write-Host 'ChonkStream fit for this PC' -ForegroundColor Cyan; Write-Host ''
# GPU
$gpu = $null
$smi = $null
$c = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($c) { $smi = $c.Source } elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
if ($smi) {
    $out = & $smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -eq 0 -and $out) { $parts = (@($out)[0] -split ',') | ForEach-Object { $_.Trim() }; $gpu = [pscustomobject]@{ Name = $parts[0]; TotalGiB = [double]$parts[1] / 1024; FreeGiB = [double]$parts[2] / 1024 } }
}
$cap = 0.0      # compute capability, asked alone: an old driver does not know this field (0 = not known)
if ($gpu -and [string]@(& $smi --query-gpu=compute_cap --format=csv,noheader 2>$null)[0] -match '^\s*(\d+\.\d+)\s*$') { $cap = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture) }
if ($gpu) { Write-Host ('  GPU        {0}, {1:N1} GiB VRAM ({2:N1} GiB free now)' -f $gpu.Name, $gpu.TotalGiB, $gpu.FreeGiB) }
else {
    $vc = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'NVIDIA' })
    if ($vc.Count) { Write-Host "  GPU        $($vc[0].Name) (nvidia-smi did not answer: VRAM unknown, 16 GB assumed below)" -ForegroundColor Yellow }
    else { Write-Host '  GPU        no NVIDIA graphics card found: ChonkStream cannot work on this PC (it needs an NVIDIA GPU).' -ForegroundColor Red; exit 1 }
}
# CPU
$cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
$avx2 = $null; $cpu512 = $null
try {
    if (-not ('NcFit.Cpu' -as [type])) { Add-Type -Namespace NcFit -Name Cpu -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint f);' -ErrorAction Stop }
    $avx2 = [NcFit.Cpu]::IsProcessorFeaturePresent(40); $cpu512 = [NcFit.Cpu]::IsProcessorFeaturePresent(41)
} catch {}
$cpuName = if ($cpu) { $cpu.Name.Trim() } else { 'unknown processor' }
$cores = if ($cpu) { "$($cpu.NumberOfCores) cores / $($cpu.NumberOfLogicalProcessors) threads" } else { '' }
$feat = if ($avx2 -eq $false) { 'no AVX2' } elseif ($cpu512 -eq $true) { 'AVX2, AVX-512 F (the engine checks BW, VL, VBMI, VNNI at start)' } elseif ($cpu512 -eq $false) { 'AVX2, no AVX-512' } else { 'features not readable' }
Write-Host "  CPU        $cpuName ($cores; $feat)"
# RAM
$cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
$osm = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$ramTot = if ($cs) { $cs.TotalPhysicalMemory / 1GB } else { 0 }
$ramFree = if ($osm) { $osm.FreePhysicalMemory * 1KB / 1GB } else { -1 }
$ramInstalled = 0
try { $ramInstalled = (@(Get-CimInstance Win32_PhysicalMemory -ErrorAction Stop) | Measure-Object -Property Capacity -Sum).Sum / 1GB } catch {}
if (-not $ramInstalled) { $ramInstalled = [math]::Round($ramTot) }
Write-Host ('  RAM        {0:N0} GB installed, {1:N1} GiB usable, {2:N1} GiB available now' -f $ramInstalled, $ramTot, $ramFree)
# disk
$saved = $null
$sf = Join-Path $Root 'start.settings.json'
if (Test-Path -LiteralPath $sf) { try { $saved = Get-Content -LiteralPath $sf -Raw | ConvertFrom-Json } catch {} }
$places = [ordered]@{ 'project' = $Root }
if ($saved -and $saved.ModelDir) { $places['model'] = $saved.ModelDir }
if ($saved -and $saved.ExpertFile) { $places['expert file'] = Split-Path $saved.ExpertFile }
if ($saved -and $saved.ExpertFile2) { $places['second expert file'] = Split-Path $saved.ExpertFile2 }
$drv = [ordered]@{}
foreach ($k in $places.Keys) { try { $d = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($places[$k])); if (-not $drv.Contains($d)) { $drv[$d] = @() }; $drv[$d] += $k } catch {} }
foreach ($d in $drv.Keys) {
    try { $di = New-Object IO.DriveInfo $d; Write-Host ('  Disk {0}    {1:N0} GB free ({2})' -f $d, ($di.AvailableFreeSpace / 1e9), ($drv[$d] -join ', ')) } catch {}
}
$e1 = if ($saved -and $saved.ExpertFile) { $saved.ExpertFile } else { Join-Path $Root 'data\experts.ncx' }
$e2 = if ($saved -and $saved.ExpertFile2) { $saved.ExpertFile2 } else { Join-Path $Root 'data\experts2.ncx' }
$have1 = Test-Path -LiteralPath $e1; $have2 = Test-Path -LiteralPath $e2
Write-Host ''

if ($cap -gt 0 -and $cap -lt 8) { Write-Host ("  Verdict: cannot work. This graphics card has compute capability {0}, and ChonkStream needs 8.0 or higher (GeForce RTX 30 series, RTX A series, or newer)." -f $cap.ToString('0.0', [Globalization.CultureInfo]::InvariantCulture)) -ForegroundColor Red; exit 1 }
if ($avx2 -eq $false) { Write-Host '  Verdict: cannot work. ChonkStream needs an x86-64-v3 processor (AVX2, FMA, BMI2).' -ForegroundColor Red; exit 1 }
$vram = if ($gpu) { $gpu.TotalGiB * (16.0 / $F.RefVramGiB) } else { 16 }
$vramClass = if ($vram -lt 11.5) { $vram } elseif ($vram -lt 14) { 12 } elseif ($vram -lt 20) { 16 } else { [math]::Round($vram) }
$r = Get-Fit $vramClass $ramInstalled $cpu512 $true
$r2 = $null
if ($r.Verdict -ne 'cannot work' -and $ramFree -ge 0) { $r2 = Get-Fit $vramClass $ramInstalled $cpu512 $true $ramFree }
Write-Host ("  Verdict: {0}" -f $r.Verdict) -ForegroundColor $(if ($r.Verdict -eq 'cannot work') { 'Red' } elseif ($r.Measured) { 'Green' } else { 'Yellow' })
foreach ($l in $r.Lines) { Write-Host "  - $l" }
if ($r.Verdict -eq 'cannot work') { exit 1 }
if ($r2 -and $r2.RamGb -and [double]$r2.RamGb -lt [double]$r.RamGb) {
    Write-Host ("  - Now, with {0:N1} GiB available, the same rule gives --ram-gb {1}: close programs for the figure above, or let the engine choose (default)." -f $ramFree, $r2.RamGb) -ForegroundColor Yellow
}
if ($cpu -and $cpu.NumberOfCores -lt 4) { Write-Host "  - $($cpu.NumberOfCores) cores: the compact records of the second expert file need at least 3 CPU expert threads; thread placement was measured on 8 cores only." -ForegroundColor Yellow }
# disk for what is not built yet
$need = @()
if (-not $have1) { $need += 'the first: 49.6 GB, about 110 GB free while it is built' }
if (-not $have2 -and $r.Exp2 -in 'yes', 'probably') { $need += 'the second: 46.5 GB, about 110 GB free while it is built' }
if (-not ($saved -and $saved.ModelDir)) { Write-Host '  - Disk: about 75 GB free to begin (a download of 63.4 GB), on an NVMe SSD.' }
if ($need.Count) { Write-Host "  - Faster files, optional, now or later (.\install.ps1 -FastFiles): $($need -join '; ')." }
elseif ($have2 -and $r.Exp2 -eq 'no') { Write-Host "  - The second expert file is built but brings little here; .\tools\storage.ps1 -Reclaim ExpertFile2 frees 46.5 GB." -ForegroundColor DarkGray }
$sl = Get-StartLine $r
if ($sl) { Write-Host ''; Write-Host "  Suggested: $sl" -ForegroundColor Cyan; Write-Host '  (or no option at all: the engine sizes the arena itself from the RAM free at start)' -ForegroundColor DarkGray }
if (-not $r.Measured) { Write-Host ''; Write-Host '  This PC is not the measured configuration (16 GB card, 32 GB RAM, AVX-512): every figure above is an estimate.' -ForegroundColor Yellow }
exit 0
