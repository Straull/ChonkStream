# Recreates the build toolchain of the engine in a directory with a SHORT path (Windows' 260-character limit breaks
# pip and deep toolchain trees when the project itself lives under a long path).
#
#   powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 [-Dir C:\nc-tc]
#
# It downloads (about 300 MB in total):
#   * llvm-mingw (clang + MinGW-w64/UCRT, self-contained zip)   https://github.com/mstorsjo/llvm-mingw/releases
#   * a Python venv with numpy and NVIDIA's NVRTC runtime compiler  (pip: numpy, nvidia-cuda-nvrtc-cu12)
# Nothing is installed system-wide. Afterwards set $env:NC_TC to the directory (env.ps1 reads it) and rebuild:
#   $env:NC_TC = 'C:\nc-tc'; . .\env.ps1; & .\build.ps1 nc; & tools\make_dist.ps1
# Only needed to REBUILD the engine: the dist\ folder (nc.exe + the two NVRTC DLLs) runs on its own.
param(
    [string]$Dir = 'C:\nc-tc',
    [string]$LlvmMingwTag = '20261215',
    [string]$NvrtcVersion = '12.9.86'
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Dir | Out-Null

if (-not (Test-Path "$Dir\llvm-mingw\bin\clang++.exe")) {
    $zipName = "llvm-mingw-$LlvmMingwTag-ucrt-x86_64"
    $zip = Join-Path $Dir "$zipName.zip"
    Write-Host "downloading $zipName.zip (about 190 MB) ..."
    Invoke-WebRequest -Uri "https://github.com/mstorsjo/llvm-mingw/releases/download/$LlvmMingwTag/$zipName.zip" -OutFile $zip
    tar -xf $zip -C $Dir
    Rename-Item (Join-Path $Dir $zipName) 'llvm-mingw'
    Remove-Item $zip -Confirm:$false
}
& "$Dir\llvm-mingw\bin\clang++.exe" --version | Select-Object -First 1

if (-not (Test-Path "$Dir\venv\Scripts\python.exe")) {
    Write-Host 'creating the Python environment ...'
    py -3 -m venv "$Dir\venv"
}
& "$Dir\venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check numpy "nvidia-cuda-nvrtc-cu12==$NvrtcVersion"
$nvrtc = Get-ChildItem "$Dir\venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_*.dll" | Where-Object { $_.Name -notmatch '\.alt\.' } | Select-Object -First 1
if (-not $nvrtc) { throw 'NVRTC DLL not found after pip install' }
Write-Host "toolchain ready in $Dir"
Write-Host "  compiler: $Dir\llvm-mingw\bin\clang++.exe"
Write-Host "  NVRTC   : $($nvrtc.FullName)"
Write-Host "next:  `$env:NC_TC = '$Dir'; . .\env.ps1; & .\build.ps1 nc; & tools\make_dist.ps1"
