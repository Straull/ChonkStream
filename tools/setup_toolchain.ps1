# Recreates the build toolchain of the engine in a directory with a SHORT path (Windows' 260-character limit breaks
# pip and deep toolchain trees when the project itself lives under a long path).
#
#   powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 [-Dir C:\nc-tc] [-NoPython]
#
# It downloads:
#   * llvm-mingw (clang + MinGW-w64/UCRT, self-contained zip, ~191 MB)  https://github.com/mstorsjo/llvm-mingw/releases
#   * NVIDIA NVRTC runtime compiler (nvidia-cuda-nvrtc-cu12, ~76 MB)
#     - with -NoPython: extracted directly from NVIDIA's PyPI wheel in PowerShell (no Python required)
#     - default       : installed into a Python venv alongside numpy (needed for tests, ref\ncref.py and bench\plot.py)
# Nothing is installed system-wide. Afterwards set $env:NC_TC to the directory (env.ps1 reads it) and rebuild:
#   $env:NC_TC = 'C:\nc-tc'; . .\env.ps1; & .\build.ps1 nc; & tools\make_dist.ps1
# Only needed to REBUILD the engine: the dist\ folder (nc.exe + the two NVRTC DLLs) runs on its own.
param(
    [string]$Dir = 'C:\nc-tc',
    [string]$LlvmMingwTag = '20261215',
    [string]$NvrtcVersion = '12.9.86',
    [switch]$NoPython
)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 6 -and -not $env:PSModulePath.StartsWith("$PSHOME\Modules")) { $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath" }      # started through PowerShell 7: its module folders would hide Get-FileHash
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
New-Item -ItemType Directory -Force $Dir | Out-Null

$PinnedLlvmSha256 = @{
    '20261215' = '3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797'
}

if (-not (Test-Path "$Dir\llvm-mingw\bin\clang++.exe")) {
    $zipName = "llvm-mingw-$LlvmMingwTag-ucrt-x86_64"
    $zip = Join-Path $Dir "$zipName.zip"
    Write-Host "downloading $zipName.zip (about 191 MB) ..."
    Invoke-WebRequest -Uri "https://github.com/mstorsjo/llvm-mingw/releases/download/$LlvmMingwTag/$zipName.zip" -OutFile $zip
    if ($PinnedLlvmSha256.ContainsKey($LlvmMingwTag)) {
        $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
        if ($got -ne $PinnedLlvmSha256[$LlvmMingwTag]) {
            Remove-Item $zip -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for $zipName.zip (expected $($PinnedLlvmSha256[$LlvmMingwTag]), got $got)"
        }
    }
    tar -xf $zip -C $Dir
    Rename-Item (Join-Path $Dir $zipName) 'llvm-mingw'
    Remove-Item $zip -Confirm:$false
}
& "$Dir\llvm-mingw\bin\clang++.exe" --version | Select-Object -First 1

if ($NoPython) {
    & (Join-Path $PSScriptRoot 'get_nvrtc.ps1') -OutDir (Join-Path $Dir 'nvrtc') -Yes
    $nvrtc = Get-ChildItem "$Dir\nvrtc\nvrtc64_*.dll" | Where-Object { $_.Name -notmatch '\.alt\.' } | Select-Object -First 1
} else {
    if (-not (Test-Path "$Dir\venv\Scripts\python.exe")) {
        Write-Host 'creating the Python environment ...'
        py -3 -m venv "$Dir\venv"
    }
    & "$Dir\venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check numpy "nvidia-cuda-nvrtc-cu12==$NvrtcVersion"
    $nvrtc = Get-ChildItem "$Dir\venv\Lib\site-packages\nvidia\cuda_nvrtc\bin\nvrtc64_*.dll" | Where-Object { $_.Name -notmatch '\.alt\.' } | Select-Object -First 1
}
if (-not $nvrtc) { throw 'NVRTC DLL not found after toolchain setup' }
Write-Host "toolchain ready in $Dir"
Write-Host "  compiler: $Dir\llvm-mingw\bin\clang++.exe"
Write-Host "  NVRTC   : $($nvrtc.FullName)"
Write-Host "next:  `$env:NC_TC = '$Dir'; . .\env.ps1; & .\build.ps1 nc; & tools\make_dist.ps1"
