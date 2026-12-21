# Installing ChonkStream and chatting with Mistral 5 Nano on your PC

This guide takes you from an empty folder to your first answer in the chat page with a single PowerShell command
(`install.ps1`). You do not need Python, Visual Studio, the CUDA toolkit, or administrator rights. Nothing is installed
system-wide.

ChonkStream is an independent project. It is not made, endorsed or supported by Mistral AI. It does not include the
model or NVIDIA's proprietary NVRTC libraries: `install.ps1` announces every external source, its size and its pinned
SHA-256 hash, and asks for your confirmation before downloading anything. The program you run is `nc.exe`: ChonkStream
(`nc.exe`) is the same thing throughout this guide.

**Contents**

- [What you need](#what-you-need)
- [One-command installation](#one-command-installation)
- [Daily use](#daily-use)
- [Updating](#updating)
- [Uninstalling](#uninstalling)
- [Troubleshooting](#troubleshooting)
- [Appendix: Manual step-by-step installation](#appendix-manual-step-by-step-installation)

---

## What you need

| | Needed | Notes |
|---|---|---|
| Operating system | Windows 11, 64-bit | Windows 10 has never been tried. Nothing else is supported. |
| Graphics card | NVIDIA, **16 GB of VRAM**, recent driver | Tested on an RTX 5070 Ti. Smaller cards were never tried and will very likely not load the model. |
| Processor | x86-64-v3 (**AVX2, FMA, BMI2**); **AVX-512** (F, BW, VL, VBMI, VNNI) recommended | The default build runs on both: at start-up it selects the AVX-512 kernel for the experts in RAM, or the AVX2 fallback when the processor or Windows does not provide AVX-512, with identical results. Developed and measured on AMD Zen 5 (Ryzen 9000 series) only: no processor without AVX-512 has been tried, the AVX2 kernel was run forced on that machine ([TROUBLESHOOTING.md](TROUBLESHOOTING.md#other-hardware)). CPUs without AVX2, FMA or BMI2 cannot run ChonkStream. |
| Memory | **32 GB of RAM** | Less was never tried. More free RAM = faster answers. |
| Disk | an **NVMe SSD** with about **225 GB free** if everything is on one drive (about 175 GB without the second expert file) | 63.3 GB for the model; if you build from source, about 1.3 GB for the compiler and build. The optional expert file needs 49.6 GB plus a 60 GB margin (about 110 GB) free while it is built; the optional second expert file, built after it, needs about 110 GB free too (its largest possible size, 49.7 GB, plus a 60 GB margin) and keeps 46.5 GB. Afterwards about 160 GB stay used (113 GB without the second file). A hard disk (HDD) is far too slow. |
| Internet | for installation downloads only | 63.3 GB (model from Hugging Face) + 76 MB (NVIDIA NVRTC wheel) + 191 MB (compiler, only when building from source). ChonkStream (`nc.exe`) itself never connects to the internet. |
| Software | Windows PowerShell 5.1 (built into Windows) | **No Python needed** to install or run ChonkStream. Python 3 is only required for the test suite, NumPy reference and benchmark plotting scripts. |

**How to open PowerShell in a folder.** In File Explorer, open the folder, click in the address bar, type
`powershell` and press Enter. A blue (or black) window opens in that folder. All commands below are typed there.

**About scripts.** Windows does not run PowerShell scripts by default. Each command below either starts with
`powershell -ExecutionPolicy Bypass -File ...`, or uses `start.bat` (which runs `start.ps1` the same way), or follows
`Set-ExecutionPolicy -Scope Process Bypass`; none of them changes a system setting.

---

## One-command installation

1. **Get ChonkStream** into a folder with a **short path**, for example `C:\nc`:
   - **Prebuilt release (no compiler needed), when one is published for your version:** download
     `ChonkStream-<version>-win-x64.zip` from the Releases page and unpack it into `C:\nc`. Its `nc.exe` is the
     default x86-64-v3 build: it chooses the AVX-512 or the AVX2 kernel at start-up, like a build from source.
   - **From source:** download the repository ZIP (**Code > Download ZIP**) or clone it with git into `C:\nc`.
2. **Preview the plan (`-DryRun`)** in PowerShell inside `C:\nc` — downloads nothing and writes nothing:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano -DryRun
```

   Replace `D:\models\nano` with any folder on an NVMe SSD where you want the 63.3 GB model stored (if omitted, it
   defaults to `C:\nc\models\nano`).

3. **Run the installer:**

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano
```

**What `install.ps1` does (and resumes if interrupted):**

1. **Hardware check** (`doctor.ps1`): verifies GPU, driver, CPU and RAM before downloading anything.
2. **Upfront confirmation:** lists every external URL, exact size and pinned SHA-256 digest, reminds you of the
   Mistral 5 Ecosystem Open-Weight License (`https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview`) and
   NVIDIA's NVRTC terms, and asks `[y/N]` before any network request. No user data is sent.
3. **Model download (63.3 GB):** downloads the 7 files of `mistralai/NemoChonk-Nano-95B-A7B-Preview` at pinned
   revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` with HTTP `Range` resume (`.part` files) and SHA-256
   verification on every file. Verified files are recorded in `install.state.json` next to the script so reruns do not
   re-download or re-hash them; the model folder itself holds only the 7 model files.
4. **NVIDIA NVRTC DLLs (76 MB, no Python):** calls `tools\get_nvrtc.ps1` to download NVIDIA's
   `nvidia-cuda-nvrtc-cu12==12.9.86` wheel directly from PyPI, verifies its pinned SHA-256, and extracts
   `nvrtc64_120_0.dll` and `nvrtc-builtins64_129.dll` into `dist\`.
5. **Engine (`dist\nc.exe`):**
   - If you downloaded a prebuilt release ZIP, `dist\nc.exe`, `dist\xf_expfile.exe` and `dist\xf_expfile2.exe` are
     already present — no compiler is downloaded.
   - If you downloaded the source repository, `install.ps1` downloads `llvm-mingw-20261215-ucrt-x86_64.zip` (191 MB,
     pinned SHA-256) into `C:\nc-tc` (changeable with `-ToolchainDir`), builds `nc.exe`, `xf_expfile.exe` and
     `xf_expfile2.exe`, and copies `nc.exe` into `dist\`.
6. **The two optional expert files**, built one after the other from the model files (both resumable if
   interrupted, both verified after the build):
   - **First expert file (`data\experts.ncx`, 49.6 GB, ~8.5 min on NVMe):** runs `xf_expfile selftest`, builds
     `data\experts.ncx` and verifies its checksums. Pass `-SkipExpertFile` to skip it (and the second file, which is
     built from it); if less than ~110 GB are free on its drive, `install.ps1` skips it automatically and the engine
     runs directly from the checkpoint.
   - **Second expert file (`data\experts2.ncx`, 46.5 GB):** `xf_expfile2` reads the first file and writes every
     expert again as a [compact record](HOW-IT-WORKS.md#compact-expert-records), which lets more experts fit in the
     RAM given to the engine, with identical results (about 8.5 minutes to build and verify on the development
     machine, measured while other work was running). It needs about 110 GB free on its drive when it starts. The engine uses compact records only with its AVX-512 CPU kernel,
     so on a processor without AVX-512 `install.ps1` skips this file. Pass `-SkipExpertFile2` to skip only this file;
     the choice is remembered in `start.settings.json`, and giving `-ExpertFile2 PATH` on a later run builds it after
     all.
7. **Start and chat:** saves your folders in `start.settings.json`, launches `start.ps1`, loads the model (~15 s with
   the expert file), and opens the chat page at `http://127.0.0.1:8080/` in your browser.

**Useful options:**

| Option | Effect |
|---|---|
| `-DryRun` | Show the complete plan (URLs, sizes, SHA-256 hashes, resume status) without downloading or changing anything |
| `-ModelDir D:\models\nano` | Choose where the 63.3 GB model files live (or point to an existing download to verify & reuse it) |
| `-ExpertFile E:\nc-data\experts.ncx` | Place the 49.6 GB expert file on another NVMe drive |
| `-SkipExpertFile` | Skip building `data\experts.ncx`, and therefore the second file too (in development measurements of 1.0 the first file made generation 6 % faster at 17 GiB of RAM for experts and 16 % at 6 GiB) |
| `-ExpertFile2 E:\nc-data\experts2.ncx` | Place the 46.5 GB second expert file on another NVMe drive (saved for `start.bat`, which passes it to the engine); also cancels a remembered `-SkipExpertFile2` |
| `-SkipExpertFile2` | Skip building `data\experts2.ncx` only; remembered in `start.settings.json` until a run with `-ExpertFile2` (skipped anyway on a processor without AVX-512) |
| `-ToolchainDir C:\nc-tc` | Where to install `llvm-mingw` when building from source (keep the path short) |
| `-NoStart` | Complete installation and save `start.settings.json` without launching `start.ps1` |
| `-HfToken <token>` | Hugging Face access token (also read from `$env:HF_TOKEN`), sent only to `huggingface.co`. Needed only if the model page asks you to log in or accept conditions: do that on the page first, then pass a token of your account |

**What you should see** when `start.ps1` launches the engine (from the development machine; your figures differ):

```text
ChonkStream: starting Mistral 5 Nano (model files: D:\models\nano)
Loading the model onto the GPU...
  GPU found, 15.77 GB of VRAM free.
  dense part loaded in 4.42 s.
Loading the experts into VRAM and RAM (RAM given to experts: 20.37 GB)...
  using the expert file (faster SSD reads).
  experts loaded: 100 %
  experts placed: 2568 in VRAM, 6542 in RAM, 5226 read from the SSD when needed.

Ready after 15 s.
  Chat page:  http://127.0.0.1:8080/
  API (OpenAI-compatible, for other programs):  http://127.0.0.1:8080/v1
  Keep this window open while you chat. Press Ctrl+C here (or close the window) to stop the engine.
  Press O to open the chat page again.

Preparing the GPU kernels... done.
```

Then your browser opens the chat page. Type a message and press Enter.

- **The window must stay open** while you chat: it is the engine. Minimise it if you like.
- The chat page is a normal web page served by your own PC at `http://127.0.0.1:8080/`. Nothing leaves your
  computer. You can bookmark it.
- **The first answers are slower.** The engine learns which experts your conversations use and keeps them in
  memory next time (`usage.bin` next to `nc.exe`). On the development PC with version 1.0.1, a 21 GiB arena and a
  256 MB VRAM reserve, generation ran at 62.16 tokens/s on ten new prompts from a fresh installation and 69.87 once
  the engine had learnt from eight short conversations; version 1.1.0 ran at 80.65 over the four benchmark prompts
  at that configuration and 78.50 at default settings. The first start compiles the engine's GPU
  kernels, once: about 3 s more at start-up and about 8.6 s more on the first long prompt (measured at
  `--ram-gb 17`). They are kept in `dist\kernel-cache\`, so later starts do not pay it.
- To check the whole installation without the browser, run `.\start.bat -SelfTest`: it starts the engine, sends a
  short question and a cancelled one through the chat page's address, prints `PASS` or `FAIL` for each, and stops.

---

## Daily use

| You want to | Do this |
|---|---|
| Start | double-click `start.bat` (or `.\start.ps1` in PowerShell) |
| Stop | press **Ctrl+C** in the engine window, or close it. The engine saves its statistics and exits. |
| Reopen the chat page | press **O** in the engine window, or open `http://127.0.0.1:8080/` |
| Start a new conversation | **New conversation** in the page (the current one is deleted) |
| Stop an answer | **Stop** button, or **Esc** |
| Chat without the browser | `.\start.bat -Console` (`/reset` = new conversation, `/exit` or an empty line = quit) |
| Give the experts less RAM (to keep RAM for other programs) | `.\start.bat -RamGB 12` (default: free RAM minus 3 GB; less is slower) |
| Use all the memory (nothing else running) | `.\start.bat -RamGB 21 -EngineArgs '--vram-reserve-mb 256'`: read [USAGE.md, Using all the memory](USAGE.md#using-all-the-memory) first |
| Use another port | `.\start.bat -Port 8090` |
| Use expert files in another place | `.\start.bat -ExpertFile E:\nc-data\experts.ncx` and `-ExpertFile2 E:\nc-data\experts2.ncx` (remembered) |
| See what `start.bat` would run | `.\start.bat -PrintOnly` |
| See the engine's technical log | `.\start.bat -ShowLog`, or read `logs\engine.log` |
| Forget the remembered folders | `.\start.bat -Forget` |
| Use ChonkStream from another program | the server speaks the OpenAI chat API: base URL `http://127.0.0.1:8080/v1`, any API key. Details in [USAGE.md](USAGE.md#the-local-server). |

Before a long session, close games, video editors and other AI tools: the engine measures free VRAM and RAM when
it starts and uses what it finds.

---

## Updating

1. Replace the project files with the new version (unpack the new release ZIP over `C:\nc`, or `git pull`). Your
   `start.settings.json`, `install.state.json`, `data\`, `dist\usage.bin` and `logs\` are not part of the download
   and stay.
2. If using a source checkout, rebuild the engine: `.\start.bat -Rebuild`. (With a prebuilt release ZIP, `dist\nc.exe`
   is already updated; re-run `.\install.ps1` only if NVRTC needs refreshing.)
3. Keep the expert files. If a new version changes their layout, the engine says at start-up
   `the expert file is not used: ...` (or, for the second file, `the second expert file is not used: ...`) and runs
   without it; then delete that file and re-run `.\install.ps1`. Coming from 1.0.1: `data\experts.ncx` stays valid;
   re-run `.\install.ps1` once to build the new `data\experts2.ncx` (46.5 GB more; on a processor with AVX-512 only),
   or pass `-SkipExpertFile2`.
4. The first start after an update compiles the GPU kernels again, once (`dist\kernel-cache\` keeps them).

---

## Uninstalling

ChonkStream installs nothing in Windows: no service, no registry entry, no system setting. To remove everything,
delete:

| What | Where | Size |
|---|---|---|
| the project, with the engine, expert files, kernel cache, usage statistics, logs and remembered settings | `C:\nc` | up to about 97 GB |
| the build tools (only if built from source) | `C:\nc-tc` | about 1 GB |
| the model files | your model folder, e.g. `D:\models\nano` | 63.3 GB |
| the saved conversation | in the chat page: **Settings > Delete the saved conversation** (before deleting the rest), or clear the site data of `127.0.0.1` in your browser | small |

---

## Troubleshooting

The engine stops with a line starting with `fatal:`; `start.bat` shows the last lines and a hint. The most
common cases (more in [TROUBLESHOOTING.md](TROUBLESHOOTING.md)):

| You see | Why | What to do |
|---|---|---|
| `running scripts is disabled on this system` | Windows blocks `.ps1` files by default | use `start.bat`, or `powershell -ExecutionPolicy Bypass -File .\install.ps1` |
| `SHA-256 mismatch for ...` during `install.ps1` | corrupted download or unexpected upstream file | re-run `install.ps1` to re-download the affected file; if it persists, check the model revision and your network |
| `fatal: this nc.exe was built for ...; this CPU lacks ...` | the engine was built for another CPU (with `NC_MARCH` set) | if the line says to rebuild: remove `NC_MARCH` (the default build runs on every supported CPU) or set `$env:NC_MARCH = 'native'`, then `.\start.bat -Rebuild` (manual step 4); if it says the processor is not supported, it lacks AVX2, FMA or BMI2 and cannot run ChonkStream |
| `fatal: GPU out of memory: wanted ... MB, ... MB free` | another program holds VRAM | close games, video and AI programs; run `.\doctor.ps1` to see the VRAM in use |
| `fatal: tiers: cannot pin the RAM arena: ...` | not enough free RAM at start-up | close large programs, or `.\start.bat -RamGB 8` |
| `fatal: NVRTC not found: put nvrtc64_*.dll ...` | the engine cannot find NVIDIA's kernel compiler DLLs | run `powershell -ExecutionPolicy Bypass -File tools\get_nvrtc.ps1 -OutDir dist` (or `.\install.ps1`) |
| `fatal: nvcuda.dll not found: an NVIDIA driver is required` | no NVIDIA driver | install the current driver from nvidia.com |
| `fatal: CUDA error ...` or `NVRTC compile failed` | driver too old or GPU in a bad state | update the NVIDIA driver; restart the PC |
| `fatal: checkpoint: ... truncated download?`, `no *.safetensors file in ...`, `has no params.json` | model folder wrong or incomplete | run `powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -ModelDir <folder>`, or re-run `.\install.ps1` to resume/verify |
| `no expert file found` / `the expert file is not used: ...` | expert file not built yet, or does not match these model files | the engine runs anyway, a little slower; build or rebuild the file (`.\install.ps1` or manual step 5 below) |
| `the second expert file is not used: ...` | second expert file not built yet, damaged, or built from another first file, or the engine runs fewer than 3 CPU expert threads or the AVX2 kernel | the engine runs anyway with full records in RAM, a little slower; rebuild it (`.\install.ps1` or manual step 5 below) |
| `Port 8080 is used by another program` | another server uses that port | `.\start.bat -Port 8090` |
| The page says **Server not reachable** or **The engine is not running** | the engine window was closed or the engine stopped | start it again; the conversation is kept in the page |
| The page says **Loading the model...** | the engine is still loading | wait; the window shows the progress |
| **This conversation is now longer than the model's context window** | the conversation exceeds 262,144 tokens | **New conversation** |
| **The answer reached the length limit**, or "used the whole length limit for thinking" | the limit in Settings is too low | raise **Answer length limit** or choose lighter **Thinking**, then **Regenerate** |
| **The engine is busy with other requests** | another program is using the same engine | wait a moment; the engine answers one request at a time |
| `the Host header must name this machine (localhost)` | opened through another name or address | use `http://127.0.0.1:8080/` or `http://localhost:8080/` |
| Answers are much slower than usual | other programs use the GPU, RAM or SSD, or cold usage statistics | close them; keep `dist\usage.bin` |
| The screen freezes or flickers after you lowered `--vram-reserve-mb` | the display needs the VRAM left free (1 GB by default) | go back to the default ([USAGE.md](USAGE.md#using-all-the-memory)) |

Still stuck: run `.\doctor.ps1` and `.\start.bat -SelfTest`, and include their output and `logs\engine.log` when
you ask for help. Check first that they contain nothing you want to keep private (they show your folder names).

---

## Appendix: Manual step-by-step installation

Every step of the original manual workflow remains fully supported if you prefer to download, build and assemble each
piece yourself (or if you are setting up a development environment with Python and NumPy for `ref\ncref.py`, tests and
benchmarks).

### Step 1. Get ChonkStream and check your PC

1. Clone or unpack this repository into a folder with a short path (for example `C:\nc`).
2. Run the doctor (changes nothing):

```powershell
powershell -ExecutionPolicy Bypass -File .\doctor.ps1
```

**If you see** `This PC cannot run ChonkStream`: the lines marked `MISSING` say why (no NVIDIA GPU, no AVX2, too little
memory). There is no workaround for those today.

### Step 2. Download the model files

The model is published by Mistral AI in **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (tested revision
`8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`). Read and accept the model's licence on its Hugging Face page before
downloading. Put **only** these 7 files in one folder (for example `D:\models\nano`, on an NVMe SSD):

| File | Size | SHA-256 |
|---|---|---|
| `consolidated-00001-of-00004.safetensors` | 19,998,636,842 B (20.0 GB) | `f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e` |
| `consolidated-00002-of-00004.safetensors` | 19,978,548,978 B (20.0 GB) | `6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e` |
| `consolidated-00003-of-00004.safetensors` | 19,998,712,196 B (20.0 GB) | `c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5` |
| `consolidated-00004-of-00004.safetensors` | 3,314,684,526 B (3.3 GB) | `259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54` |
| `consolidated.safetensors.index.json` | 5,169,469 B (5.2 MB) | `9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c` |
| `params.json` | 3,908 B (4 KB) | `71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297` |
| `tekken.json` | 33,528,416 B (33.5 MB) | `27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c` |

Do not place any other `.safetensors` file in the same folder. Check with:

```powershell
powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -ModelDir D:\models\nano
```

### Step 3. Set up the build tools

Without Python (enough to build and run `nc.exe`):

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 -Dir C:\nc-tc -NoPython
```

With Python + NumPy (needed to run `ref\ncref.py`, `bench\plot.py`, and Python-based tests; requires Python 3 with the
`py` launcher):

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 -Dir C:\nc-tc
```

Or to fetch only NVIDIA's NVRTC DLLs into `dist\` for a prebuilt `nc.exe` (no compiler, no Python):

```powershell
powershell -ExecutionPolicy Bypass -File tools\get_nvrtc.ps1 -OutDir dist
```

### Step 4. Build the engine

```powershell
Set-ExecutionPolicy -Scope Process Bypass
$env:NC_TC = 'C:\nc-tc'
. .\env.ps1
& .\build.ps1 nc            # compiles the engine: build\nc.exe
& tools\make_dist.ps1       # dist\ = nc.exe + the two NVRTC DLLs it needs
```

**Which CPU the build targets.** Nothing to set: the default build targets x86-64-v3 (AVX2, FMA, BMI2) and chooses
the AVX-512 or the AVX2 kernel when it starts (the doctor's `CPU` line says which one this PC will use). To build
for one processor instead, set `NC_MARCH` in the same PowerShell window, before `. .\env.ps1`:

```powershell
$env:NC_MARCH = 'znver5'     # AMD Zen 5; or 'native' for the CPU you build on
```

Then build (or run `.\start.bat -Rebuild`). CPUs other than Zen 5 are untested. An engine built for one processor
stops at once on a CPU that lacks one of its instruction sets, with one line that names them and says how to rebuild.
The build notices a new `NC_MARCH` by itself (every file is recompiled when the compiler flags change), also in a
window where `. .\env.ps1` already ran.

### Step 5. Build the expert files (recommended)

Two files, both optional: the first, `data\experts.ncx`, built from the model files; then the second,
`data\experts2.ncx`, built from the first. `install.ps1` runs this step for you (its own steps 4 and 5).

The first expert file needs ~110 GB free on its drive while building; 49.6 GB remain used afterwards (~8.5 min on
NVMe, resumable if interrupted):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
$env:NC_TC   = 'C:\nc-tc'
$env:NC_CKPT = 'D:\models\nano'
. .\env.ps1
& .\build.ps1 xf_expfile
build\xf_expfile.exe selftest
New-Item -ItemType Directory -Force data | Out-Null
build\xf_expfile.exe build
build\xf_expfile.exe verify --checksums
```

To place the expert file on another drive, add `--out E:\nc-data\experts.ncx` to `build` and
`--file E:\nc-data\experts.ncx` to `verify`, then start once with `.\start.bat -ExpertFile E:\nc-data\experts.ncx`.

The engine uses the file only with the model files it was built from. It recognises them by an identity computed
from the shard sizes, the tensor layout and three of the experts; model files that share these have the same
identity, so the check does not tell them apart.

Then the second expert file (optional, 46.5 GB, built from the first; needs about 110 GB free on its drive when it
starts). It is useful only on a processor with AVX-512: the engine uses compact records only with its AVX-512 CPU
kernel, and `install.ps1` skips this file on other processors. `build` works for a limited time per run (170 s by
default, `--budget-s S`) and then exits with code 3, "not finished": run it again until it exits with 0. The loop
below does that, and also resumes a build that was interrupted:

```powershell
& .\build.ps1 xf_expfile2
build\xf_expfile2.exe selftest
do { build\xf_expfile2.exe build } while ($LASTEXITCODE -eq 3)
build\xf_expfile2.exe verify
```

`verify` checks every record against the first file (exit code 4 on any difference or if the file is refused). On a
processor without AVX-512 it skips only the comparison of the two fast CPU kernels, says so in one line, and runs
every other check. To place it on another drive,
add `--out E:\nc-data\experts2.ncx` to `build` and `--file E:\nc-data\experts2.ncx` to `verify` (and `--src` with
the first file's path if that one is not `data\experts.ncx`), then start once with
`.\start.bat -ExpertFile2 E:\nc-data\experts2.ncx`. Format and checks: [EXPFILE.md](EXPFILE.md#9-the-second-file-dataexperts2ncx-compact-records).

### Step 6. Start and chat

```powershell
.\start.bat -ToolchainDir C:\nc-tc -ModelDir D:\models\nano
```

Later, just `.\start.bat` or double-click it.
