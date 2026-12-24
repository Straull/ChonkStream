# Assembles the stand-alone engine in dist\ : nc.exe, the map of its expert guess, its library of routings, and the two NVRTC DLLs it loads at start-up.
# The Python package goes along as dist\python (source files only).
# dist\ needs nothing else (no toolchain, no environment variable): the NVIDIA driver provides nvcuda.dll. The same two DLLs are also put next to build\nc.exe.
#   & tools\make_dist.ps1
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\..\env.ps1"
$exe = Join-Path $env:NC_ROOT 'build\nc.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw 'build\nc.exe not found: build it first (& .\build.ps1 nc)' }
if (-not $env:NC_NVRTC -or -not (Test-Path -LiteralPath $env:NC_NVRTC)) { throw 'the NVRTC DLL of the toolchain is missing (NC_NVRTC): run tools\setup_toolchain.ps1 again' }
$dlls = @(Get-ChildItem (Split-Path $env:NC_NVRTC) -Filter 'nvrtc*.dll' | Where-Object { $_.Name -notmatch '\.alt\.' })
if (-not ($dlls | Where-Object { $_.Name -like 'nvrtc64_*' }) -or -not ($dlls | Where-Object { $_.Name -like 'nvrtc-builtins*' })) {
    throw "the NVRTC folder of the toolchain does not hold both nvrtc64_*.dll and nvrtc-builtins*.dll: run tools\setup_toolchain.ps1 again"
}
$dist = Join-Path $env:NC_ROOT 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
Copy-Item -LiteralPath $exe $dist -Force
# the tool sandbox: nc.exe starts scripts and local MCP servers only through it, and refuses to run them without it
$sbx = Join-Path $env:NC_ROOT 'build\nc-sandbox.exe'
if (Test-Path -LiteralPath $sbx) { Copy-Item -LiteralPath $sbx $dist -Force } else { Write-Warning 'build\nc-sandbox.exe not found: the program tools and local MCP servers will be refused' }
# the DLLs go next to both copies of nc.exe: dist\nc.exe runs anywhere, build\nc.exe runs without NC_NVRTC
# (without the toolchain's own copy, env.ps1 names the DLLs of dist\ itself: a file is not copied onto itself)
foreach ($d in $dist, (Split-Path $exe)) { foreach ($f in $dlls) { if ($f.DirectoryName -ine $d) { Copy-Item -LiteralPath $f.FullName $d -Force } } }
# the map of the expert guess (nc --warm-guess); the engine works without it, a little slower
$map = Join-Path $env:NC_ROOT 'assets\experts-guess.bin'
if (Test-Path -LiteralPath $map) { Copy-Item -LiteralPath $map $dist -Force } else { Write-Warning 'assets\experts-guess.bin not found: the engine will run without its guess of the next experts, a little slower' }
# the library of expert routings (nc --topics); the same
$lib = Join-Path $env:NC_ROOT 'assets\experts-topics.bin'
if (Test-Path -LiteralPath $lib) { Copy-Item -LiteralPath $lib $dist -Force } else { Write-Warning 'assets\experts-topics.bin not found: the engine will run without its library of routings, a little slower' }
$py = Join-Path $dist 'python'
if (Test-Path -LiteralPath $py) { Remove-Item -LiteralPath $py -Recurse -Force }
foreach ($f in Get-ChildItem (Join-Path $env:NC_ROOT 'python') -Recurse -File -Include '*.py', '*.md', '*.toml') {
    $to = Join-Path $py $f.FullName.Substring((Join-Path $env:NC_ROOT 'python').Length + 1)
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    Copy-Item -LiteralPath $f.FullName $to
}
Get-ChildItem $dist | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}} | Format-Table -AutoSize
