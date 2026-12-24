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
$Dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir)
if ($Dir.Length -gt 3) { $Dir = $Dir.TrimEnd('\') }
# checked before anything is downloaded: a folder of this name that is not the compiler belongs to somebody else
$haveClang = Test-Path -LiteralPath "$Dir\llvm-mingw\bin\clang++.exe"
if (-not $haveClang -and (Test-Path -LiteralPath "$Dir\llvm-mingw")) { throw "$Dir\llvm-mingw exists, but holds no bin\clang++.exe. It is left as it is: choose another folder with -Dir, or rename that one." }
if (-not $NoPython -and -not (Test-Path -LiteralPath "$Dir\venv\Scripts\python.exe") -and -not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Python with its launcher (py) was not found. Without Python (enough to build and run nc.exe) add -NoPython.' }
New-Item -ItemType Directory -Force $Dir | Out-Null

$PinnedLlvmSha256 = @{
    '20261215' = '3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797'
}

if (-not $haveClang) {
    $zipName = "llvm-mingw-$LlvmMingwTag-ucrt-x86_64"
    $pin = $PinnedLlvmSha256[$LlvmMingwTag]
    # what this script puts there ends in .part until it is in place (as in install.ps1); a .zip is somebody else's: used when
    # it is the right file, never deleted. An archive that is there already is not downloaded again.
    $part = Join-Path $Dir "$zipName.zip.part"
    $zip = @((Join-Path $Dir "$zipName.zip"), $part | Where-Object { $pin -and (Test-Path -LiteralPath $_ -PathType Leaf) -and (Get-FileHash -Algorithm SHA256 -LiteralPath $_).Hash -ieq $pin })[0]
    if (-not $zip) {
        $zip = $part
        Write-Host "downloading $zipName.zip (about 191 MB) ..."
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/mstorsjo/llvm-mingw/releases/download/$LlvmMingwTag/$zipName.zip" -OutFile $zip
        if ($pin) {
            $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
            if ($got -ne $pin) {
                Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
                throw "SHA-256 mismatch for $zipName.zip (expected $pin, got $got)"
            }
        }
    }
    $unpacked = Join-Path $Dir "$zipName.part"
    New-Item -ItemType Directory -Force $unpacked | Out-Null
    # the tar of Windows, not the first one on the PATH: the one of Git reads C: as the name of a computer
    $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
    if (-not (Test-Path -LiteralPath $tar -PathType Leaf)) { $tar = 'tar' }
    & $tar -xf $zip -C $unpacked --strip-components 1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath "$unpacked\bin\clang++.exe" -PathType Leaf)) { throw "$tar could not unpack $zip (exit code $LASTEXITCODE)" }
    Rename-Item -LiteralPath $unpacked -NewName 'llvm-mingw'
    if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force -Confirm:$false }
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
