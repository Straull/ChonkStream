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
- [Storage](#storage)
- [Uninstalling](#uninstalling)
- [Troubleshooting](#troubleshooting)
- [Appendix: Manual step-by-step installation](#appendix-manual-step-by-step-installation)

---

## What you need

| | Needed | Notes |
|---|---|---|
| Operating system | Windows 11, 64-bit | Windows 10 has never been tried. Nothing else is supported. |
| Graphics card | NVIDIA GeForce RTX 30 series, RTX A series or newer, **16 GB of VRAM**, recent driver | Tested on an RTX 5070 Ti. Older cards (compute capability below 8.0) cannot run the engine. Cards of 12 GB: simulated on a 16 GB card, not yet confirmed on a real one ([what was tried](TROUBLESHOOTING.md#other-hardware)). Smaller ones are not supported. |
| Processor | x86-64-v3 (**AVX2, FMA, BMI2**); **AVX-512** (F, BW, VL, VBMI, VNNI) recommended | The default build runs on both: at start-up it selects the AVX-512 kernel for the experts in RAM, or the AVX2 fallback when the processor or Windows does not provide AVX-512, with identical results. Developed and measured on AMD Zen 5 (Ryzen 9000 series) only: no processor without AVX-512 has been tried, the AVX2 kernel was run forced on that machine ([TROUBLESHOOTING.md](TROUBLESHOOTING.md#other-hardware)). CPUs without AVX2, FMA or BMI2 cannot run ChonkStream. |
| Memory | **32 GB of RAM** | Less was never tried. More free RAM = faster answers. |
| Disk | an **NVMe SSD** with about **75 GB free** to begin | [How much, step by step](#how-much-disk-space). The two files that make generation faster are optional and take 96 GB more, at once or on any later day. A hard disk (HDD) is far too slow. |
| Internet | for installation downloads only | 63.3 GB (model from Hugging Face) + 76 MB (NVIDIA NVRTC wheel) + 191 MB (compiler, only when building from source). ChonkStream (`nc.exe`) never connects to the internet by itself; its web tools do only when you turn them on. |
| Software | Windows PowerShell 5.1 (built into Windows) | **No Python needed** to install or run ChonkStream. Python 3 is only required for the test suite, NumPy reference and benchmark plotting scripts. |

**How to open PowerShell in a folder.** In File Explorer, open the folder, click in the address bar, type
`powershell` and press Enter. A blue (or black) window opens in that folder. All commands below are typed there.

**About scripts.** Windows does not run PowerShell scripts by default. Each command below either starts with
`powershell -ExecutionPolicy Bypass -File ...`, or uses `start.bat` (which runs `start.ps1` the same way), or follows
`Set-ExecutionPolicy -Scope Process Bypass`; none of them changes a system setting.

### How much disk space

Sizes of the files as released, 1 GB = 1,000,000,000 bytes. "Free at the start" is what the installer and the two builders check.

| Stage | Free at the start | Stays used |
|---|---|---|
| **Small start** (the normal installation): the 7 model files | 64.3 GB: the files and 1 GB. About 75 GB is better: the rest is room for Windows and its page file | 63.3 GB |
| NVIDIA's NVRTC, the engine, compiled kernels | included above | well under 1 GB; the compiler and the build, if you build from source, about 1.3 GB |
| `-FastFiles`, first expert file | 109.6 GB: the file and a margin of 60 GB | 49.6 GB |
| `-FastFiles`, second expert file (AVX-512 only), after the first | 109.7 GB: its largest possible size and 60 GB | 46.5 GB |
| **Both faster files on one drive**, with the model already there | 159.3 GB | 96.1 GB |
| **Everything at once on one drive** | 222.7 GB | 159.5 GB |

---

## One-command installation

1. **Get ChonkStream** into a **new folder of its own** with a **short path**, for example `C:\nc` (the ZIP holds no folder:
   unpacked straight into Downloads, its files would lie among yours). Spaces are fine; square brackets are not:
   - **Prebuilt release (no compiler needed):** download `ChonkStream-<version>-win-x64.zip` from the
     [newest release](https://github.com/Straull/ChonkStream/releases/latest) (under *Assets*) and unpack it into `C:\nc`. Its
     `nc.exe` is the default x86-64-v3 build: it chooses the AVX-512 or the AVX2 kernel at start-up, like a build from source.
     The programs are not signed: Windows may warn.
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
   re-download or re-hash them; the model folder itself holds only the 7 model files. A file of your own with one of these
   names is never deleted: it is kept as `.old`, `.old2` and so on, and the plan says so. Another `.safetensors` file in
   that folder is named with a warning, because the engine would read it too.
4. **NVIDIA NVRTC DLLs (76 MB, no Python):** calls `tools\get_nvrtc.ps1` to download NVIDIA's
   `nvidia-cuda-nvrtc-cu12==12.9.86` wheel directly from PyPI, verifies its pinned SHA-256, and extracts
   `nvrtc64_120_0.dll` and `nvrtc-builtins64_129.dll` into `dist\`.
5. **Engine (`dist\nc.exe`):**
   - If you downloaded a prebuilt release ZIP, `dist\nc.exe`, `dist\nc-sandbox.exe`, `dist\xf_expfile.exe` and
     `dist\xf_expfile2.exe` are already present — no compiler is downloaded.
   - If you downloaded the source repository, `install.ps1` downloads `llvm-mingw-20261215-ucrt-x86_64.zip` (191 MB,
     pinned SHA-256) into `C:\nc-tc` (changeable with `-ToolchainDir`; if that folder already holds an `llvm-mingw` that
     is not this compiler, it stops before any download and touches nothing), builds `nc.exe`, `xf_expfile.exe` and
     `xf_expfile2.exe`, and copies `nc.exe` and `nc-sandbox.exe` into `dist\`.
6. **Start and chat:** saves your folders in `start.settings.json`, launches `start.ps1`, loads the model, and opens the chat
   page at `http://127.0.0.1:8080/` in your browser. This is the small start: the engine reads the experts straight from the model
   files.

### The faster files, whenever you want

Two more files make generation faster: 118.24 instead of 106.81 tokens/s on the test PC with four short prompts, 1.4.0 and 20 GiB of RAM
for the experts ([conditions](PERFORMANCE.md#generation)). The answers stay the same. The installer never builds them by itself; it tells you this
command at the end, and `start.bat` repeats it in one line while they are missing:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -FastFiles
```

It remembers your folders, checks the space first, and downloads nothing that is there already. You can give `-FastFiles` with the
first installation too. Stop the engine before; it uses the files from its next start.

- **What it builds**, one file after the other, each verified after the build:
   - **First expert file (`data\experts.ncx`, 49.6 GB, ~8.5 min on NVMe):** runs `xf_expfile selftest`, builds
     `data\experts.ncx` and verifies its checksums.
   - **Second expert file (`data\experts2.ncx`, 46.5 GB):** `xf_expfile2` reads the first file and writes every expert
     again as a [compact record](HOW-IT-WORKS.md#compact-expert-records), which lets more experts fit in the RAM given
     to the engine, with identical results (about 8.5 minutes to build and verify on the development machine, measured
     while other work was running). It needs about 110 GB free on its drive when it starts. The engine uses compact
     records only with its AVX-512 CPU kernel, so on a processor without AVX-512 `install.ps1` skips this file. Add
     `-SkipExpertFile2` to leave out only this file; `start.bat` then no longer mentions it, and a later `-FastFiles` or
     `-ExpertFile2 PATH` builds it after all.
- **If it is interrupted**, run `.\install.ps1` again, with or without `-FastFiles`: it goes on where it stopped and needs no more
  free space, because the file already holds its place. To give it up instead, delete the unfinished file, or run
  `.\tools\storage.ps1 -Reclaim ExpertFile2` or `ExpertFile`; no later run begins it again by itself.
- **Without the space**, it says how much is missing, builds nothing and leaves nothing behind.
- **An installation of 1.4.0 or earlier** keeps the files it has. One that has only the first file, or none, gets the offer.

**Leaving it alone for the night.** The PC does not go to sleep by itself while the installer works; the screen may switch off,
and closing the lid of a laptop can still suspend it. A download that is cut goes on where it stopped, as often as needed while it
advances. After about half an hour without a single new byte the installer stops: run the same command again. The folders and
`-FastFiles` are remembered from your yes on. What it did is in `logs\install.log`: steps, file names, sizes and errors, with
folders, names and the token replaced. Nothing is sent.

**Useful options:**

| Option | Effect |
|---|---|
| `-DryRun` | Show the complete plan (URLs, sizes, SHA-256 hashes, resume status) without downloading or changing anything |
| `-ModelDir D:\models\nano` | Choose where the 63.3 GB model files live (or point to an existing download to verify & reuse it) |
| `-FastFiles` | Build the two [faster files](#the-faster-files-whenever-you-want) too, now or later (in development measurements of 1.0 the first one alone made generation 6 % faster at 17 GiB of RAM for experts and 16 % at 6 GiB) |
| `-ExpertFile E:\nc-data\experts.ncx` | Place the 49.6 GB expert file on another NVMe drive. Naming a place where the file is not there yet asks for the files, like `-FastFiles`; naming a complete file only says where it is |
| `-ExpertFile2 E:\nc-data\experts2.ncx` | Place the 46.5 GB second expert file on another NVMe drive (saved for `start.bat`, which passes it to the engine); also cancels a remembered `-SkipExpertFile2` |
| `-SkipExpertFile2` | With `-FastFiles`: leave out `data\experts2.ncx`; remembered in `start.settings.json` until a run with `-FastFiles` or `-ExpertFile2` (left out anyway on a processor without AVX-512) |
| `-SkipExpertFile` | Give up an unfinished build. Not needed for the small start; accepted as before |
| `-ToolchainDir C:\nc-tc` | Where to install `llvm-mingw` when building from source (keep the path short) |
| `-NoStart` | Complete installation and save `start.settings.json` without launching `start.ps1` |
| `-HfToken <token>` | Hugging Face access token (also read from `$env:HF_TOKEN`), sent only to `huggingface.co`. Needed only if the model page asks you to log in or accept conditions: do that on the page first, then pass a token of your account |

**What you should see** when `start.ps1` launches the engine (from the development machine, with both faster files; your figures
differ, and without the files it says `experts read from the model files (the small start)`):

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
- **The first answers are slower.** The engine learns which experts your conversations use and keeps them in memory
  next time (`usage.bin` next to `nc.exe`). The first start also compiles the engine's GPU kernels, once. They are
  kept in `dist\kernel-cache\`.
- **Your chats are stored on this PC**, in clear text, in `dist\data\` ([what is stored
  where](SECURITY-MODEL.md#what-is-stored-on-your-disk)).
- To check the whole installation without the browser, run `.\start.bat -SelfTest`: it starts the engine, sends a
  short question and a cancelled one through the chat page's address, prints `PASS` or `FAIL` for each, and stops.

---

## Daily use

| You want to | Do this |
|---|---|
| Start | double-click `start.bat` (or `.\start.ps1` in PowerShell) |
| Stop | press **Ctrl+C** in the engine window, or close it. The engine saves its statistics and exits. |
| Reopen the chat page | press **O** in the engine window, or open `http://127.0.0.1:8080/` |
| Start a new conversation | **New chat** in the page; the others stay in the list |
| Delete a conversation | the cross in the chat list, or the menu of the chat: it shows everything made from the chat, then deletes it |
| Stop an answer | **Stop** button, or **Esc** |
| Chat without the browser | `.\start.bat -Console` (`/reset` = new conversation, `/exit` or an empty line = quit) |
| Give the experts less RAM (to keep RAM for other programs) | `.\start.bat -RamGB 12` (default: free RAM minus 3 GB; less is slower; `12.5` and `12,5` are the same) |
| Use all the memory (nothing else running) | `.\start.bat -RamGB 20 -EngineArgs '--vram-reserve-mb 256'`: read [USAGE.md, Using all the memory](USAGE.md#using-all-the-memory) first |
| Use another port | `.\start.bat -Port 8090` |
| Keep your options in a file | [`nc.toml`](USAGE.md#a-configuration-file), and `.\start.bat -Profile NAME` |
| Try the experimental [speculative head](USAGE.md#the-speculative-head) (off by default) | `.\start.bat -EngineArgs '--mtp-spec on'` |
| Use it from another computer at home | a key first: [how, and what it does not protect](USAGE.md#use-the-engine-from-another-computer) |
| Turn on MCP servers | `.\start.bat -EngineArgs '--mcp on'` ([MCP servers](USAGE.md#mcp-servers)) |
| See the state of the engine beside the clock | [the notification-area icon](USAGE.md#the-notification-area-icon) |
| See what a PC can run | `powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1`: a verdict, settings and an estimate from the published measurements |
| See the disk space used, check the files | `powershell -ExecutionPolicy Bypass -File .\tools\storage.ps1` ([below](#storage)) |
| Use expert files in another place | `.\start.bat -ExpertFile E:\nc-data\experts.ncx` and `-ExpertFile2 E:\nc-data\experts2.ncx` (remembered when the file is there) |
| See what `start.bat` would run | `.\start.bat -PrintOnly` |
| See the engine's technical log | `.\start.bat -ShowLog`, or read `logs\engine.log` |
| Forget the remembered folders | `.\start.bat -Forget` |
| Use ChonkStream from another program | the server speaks the OpenAI chat API: base URL `http://127.0.0.1:8080/v1`, any API key. Details in [API.md](API.md). |

Before a long session, close games, video editors and other AI tools: the engine measures free VRAM and RAM when
it starts and uses what it finds.

---

## Updating

**With a release ZIP**, `update.ps1` does the work and can undo it:

```powershell
powershell -ExecutionPolicy Bypass -File .\update.ps1 E:\ChonkStream-v1.6.0-win-x64.zip -DryRun   # shows the plan
powershell -ExecutionPolicy Bypass -File .\update.ps1 E:\ChonkStream-v1.6.0-win-x64.zip
powershell -ExecutionPolicy Bypass -File .\update.ps1 -Rollback
```

- It compares the ZIP with the checksum file beside it (`<zip>.sha256` or `SHA256SUMS`, or `-Sums FILE`), and asks
  when there is none. This finds a damaged file, not a forged one: the releases are not signed.
- It lists the files it replaces, adds and removes. The replaced files go to `data\previous-version\`; one previous
  version is kept.
- It never touches the model, `data\`, `dist\data\`, `usage.bin`, session files, the kernel cache, logs and benchmark
  results. `start.settings.json` keeps its values and gains new keys.
- It says what has to be rebuilt afterwards, and runs none of it.
- `-Fetch -Version vX.Y.Z` downloads that release first, after a question. This was never tried.
- The engine must be stopped. `-Yes` answers every question.
- If the update is cut (power, closed window), the folder holds files of both versions. The next start and the next run of
  `update.ps1` say so: run the same command again to finish, or `-Rollback`. A `-Rollback` that was cut or could not
  replace a file is announced too, and has to be finished before the next update. `-Rollback` leaves the remembered folders and the port as they are now, so files
  that you moved after the update are still found. An update made by `update.ps1` of 1.3.0 or
  earlier leaves no such notice; there, run `-Rollback` first, then the update again.

An installation of 1.1.0 has no `update.ps1`: take it from the new ZIP, or unpack the new ZIP over the folder once.

**With a source checkout**, stop the engine, run `git pull`, then `.\start.bat -Rebuild`.

**If you installed from the repository ZIP** (**Code > Download ZIP**), use `update.ps1` with the repository ZIP of the new
version, then `.\start.bat -Rebuild`. The release ZIP works too, but it renews the finished engine and the scripts, not
the sources: `-Rebuild` then stops until the sources are of the same version.

Then:

1. Keep the expert files; those of 1.1.0 stay valid. If a later version changes their layout, the engine says at
   start-up `the expert file is not used: ...` (or `the second expert file is not used: ...`) and runs without it.
   Delete that file then and run `.\install.ps1 -FastFiles`. Coming from 1.0.1, the same command builds
   `data\experts2.ncx` (46.5 GB more, on a processor with AVX-512 only).
2. Coming from 1.3.1 or older, the first start compiles the GPU kernels again, once, and is slower; from 1.4.0 it does not. With
   1.3.0 such a start was ready after about 20 s instead of 14, and its first long prompt (4K tokens) took about 19 s instead of 4
   (one run). Later starts are normal.
3. **If you start the server with `--allow-remote` and have no key, add one before the update**: since 1.3.0 it does not start without
   a key of at least 20 characters. `dist\nc.exe newkey` of the new version makes one; put it in `NC_API_KEY`
   ([how](USAGE.md#use-the-engine-from-another-computer)). Visitors then get the model and nothing else.
4. Snapshots saved in the library of the page fit only the build that wrote them. Read those documents again.
5. Since 1.4.0 two data files lie beside `nc.exe`: `experts-guess.bin` (23 MB) and `experts-topics.bin` (2 MB). `update.ps1` brings
   them, and a source checkout has them in `assets\`. Without them the engine works, a little slower, and says so.

The chat page of 1.5.0 looks different: [where things are now](USAGE.md#new-page-where-things-are-now).

What changes in behaviour: [with 1.6.0](../CHANGELOG.md#before-you-update-to-160), [with 1.5.0](../CHANGELOG.md#before-you-update-to-150),
[with 1.4.0](../CHANGELOG.md#before-you-update-to-140), [with 1.3.1](../CHANGELOG.md#131-2026-12-23),
[with 1.3.0](../CHANGELOG.md#before-you-update-to-130), and [with 1.2.0](../CHANGELOG.md#know-this-before-you-update) if you come
from an older version.

## Storage

`tools\storage.ps1` shows the size and place of everything ChonkStream keeps, and whether it can be made again. It
changes nothing without a question.

| Option | What it does |
|---|---|
| `-Verify` | computes the SHA-256 of the model and of the expert files, in the background; can be stopped and continued |
| `-Reclaim Safe` | deletes the kernel cache, the logs and the benchmark results, and nothing else that lies in these folders. Other names: `SmallPython` (the copy for [Calculate with Python](USAGE.md#calculate-with-python), made again when needed), `Build`, `ExpertFile`, `ExpertFile2`, `Toolchain` (needed again only to build the engine: `tools\setup_toolchain.ps1 -NoPython`) |
| `-MoveData -Destination DIR` | moves the expert files to another folder or drive, with `-IncludeModel` also the model (its own files only; what else is in that folder stays and is named); copies are checked before the original is deleted. If it is stopped, run the same command again. The copy was tested within one drive only |
| `-WhatIf` | shows what would happen |

---

## Uninstalling

ChonkStream installs nothing in Windows: no service, no registry entry, no system setting. Uninstalling is deleting
files.

```powershell
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -DryRun      # sizes and files of each group
powershell -ExecutionPolicy Bypass -File .\uninstall.ps1              # one question for each group
```

| Group | What | By default |
|---|---|---|
| `Engine` | the files of the release, logs, settings and update backups (with the sources in the folder: only the build outputs and local files), and the small copy of Python in `%LOCALAPPDATA%\Programs\ChonkStream Python` | asked |
| `Toolchain` | the build tools, about 1 GB, if you built from source: `llvm-mingw`, `nvrtc` and the `venv` of `setup_toolchain.ps1`, not the rest of that folder | asked |
| `KernelCache` | the compiled GPU kernels | asked |
| `ExpertFiles` | both expert files, 96 GB, and a [guess map](USAGE.md#switches-of-the-token-path) of your own in `data\` | asked |
| `Sessions` | your chats, snapshots, recorded runs, tool settings, session files and learnt statistics | kept unless named |
| `Model` | the 63.3 GB of model files | kept unless named |

**Only files ChonkStream put there are deleted.** Anything else in these folders stays, whatever you answer, and the script
names it before it asks. Links to other folders are not followed. `nc.toml` stays too: you wrote it.

> **Do not run the `uninstall.ps1` of 1.3.0 or earlier.** It deletes the whole folder the ZIP was unpacked into, and the
> whole toolchain folder, with your own files in them; `tools\storage.ps1 -Reclaim Toolchain` does the same with the
> latter. Update first, or take `uninstall.ps1` from a newer ZIP: it works on its own.

`-Remove Engine,Sessions` names groups; `Program` stands for the first four. If you used the notification-area icon,
run `.\tools\tray\install_shortcuts.ps1 -Remove` first (it comes with the sources, not with the ZIP). A chat kept in the browser (version 1.1.0 and earlier) goes
with the site data of `127.0.0.1`. The sandbox keeps a small list in `ChonkStream\sandbox` in the local
application-data folder of your Windows account; it can be deleted.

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
| `fatal: this graphics card is too old for ChonkStream` | the card is older than the RTX 30 series | none: the engine needs compute capability 8.0 or higher |
| `fatal: CUDA error ...` or `NVRTC compile failed` | driver too old or GPU in a bad state | update the NVIDIA driver; restart the PC |
| `fatal: checkpoint: ... truncated download?`, `no *.safetensors file in ...`, `has no params.json` | model folder wrong or incomplete | run `powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -ModelDir <folder>`, or re-run `.\install.ps1` to resume/verify |
| `no expert file found` / `the expert file is not used: ...` | expert file not built yet, or does not match these model files | the engine runs anyway, a little slower; build or rebuild the file (`.\install.ps1 -FastFiles` or manual step 5 below) |
| `the second expert file is not used: ...` | second expert file not built yet, damaged, or built from another first file, or the engine runs fewer than 3 CPU expert threads or the AVX2 kernel | the engine runs anyway with full records in RAM, a little slower; rebuild it (`.\install.ps1 -FastFiles` or manual step 5 below) |
| `Port 8080 is used by another program` | another server uses that port | `.\start.bat -Port 8090` |
| The page says that the server is not reachable | the engine window was closed or the engine stopped | start it again; the conversations are saved |
| The page shows the loading of the model | the engine is still loading | wait |
| The conversation is longer than the context window | it exceeds `--ctx`, 262,144 tokens by default | **Compact** (in the menu under the name of the chat), a new chat, or a [larger window](USAGE.md#long-contexts) |
| The answer reached the length limit | you set a limit, and it is too low | **Continue**, or raise it or leave it empty (Settings > Answers > Longest answer) |
| **The engine is busy with other requests** | another program is using the same engine | wait a moment; the engine answers one request at a time |
| `host_not_allowed` | the page was opened through another name or address | use `http://127.0.0.1:8080/` or `http://localhost:8080/`, or start with `--allow-host NAME` |
| `dist\nc.exe is missing from this release folder` | it was not unpacked, or the antivirus took it (the program is not signed) | look into the quarantine of the antivirus, unpack the ZIP again |
| `tensor "..." appears twice` | the model folder holds other weights beside the model | move every other `.safetensors` file out of it |
| Answers are much slower than usual | other programs use the GPU, RAM or SSD, or cold usage statistics | close them; keep `dist\usage.bin` |
| The first start or the first long prompt is slow | installation or update: the GPU kernels are compiled once | wait; the next start is normal |
| `would be open to other computers` | `--allow-remote` without a good key | make one with `dist\nc.exe newkey` ([how](USAGE.md#use-the-engine-from-another-computer)) |
| The screen freezes or flickers after you lowered `--vram-reserve-mb` | the display needs the VRAM left free (1 GB by default) | go back to the default ([USAGE.md](USAGE.md#using-all-the-memory)) |

Still stuck: stop the engine and run `.\start.bat -SelfTest`, then `powershell -ExecutionPolicy Bypass -File .\tools\bugreport.ps1`. The
script shows every file of the report in full and writes it only after your yes; it sends nothing. It keeps only the
engine's own status lines, so no prompt and no answer, and replaces names, folders, addresses and keys. Read the files
before you share them.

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
& tools\make_dist.ps1       # dist\ = nc.exe, nc-sandbox.exe, the guess map, the library of routings, the two NVRTC DLLs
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
`data\experts2.ncx`, built from the first. `install.ps1 -FastFiles` runs this step for you (its own steps 4 and 5).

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
every other check. To place it on another drive, add `--out E:\nc-data\experts2.ncx` to `build` and `--file
E:\nc-data\experts2.ncx` to `verify` (and `--src` with the first file's path if that one is not `data\experts.ncx`),
then start once with `.\start.bat -ExpertFile2 E:\nc-data\experts2.ncx`. Format and checks:
[EXPFILE.md](EXPFILE.md#9-the-second-file-dataexperts2ncx-compact-records).

### Step 6. Start and chat

```powershell
.\start.bat -ToolchainDir C:\nc-tc -ModelDir D:\models\nano
```

Later, just `.\start.bat` or double-click it.
