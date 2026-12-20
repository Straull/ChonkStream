# Installing ChonkStream and chatting with Mistral 5 Nano on your PC

This guide takes you from an empty folder to your first answer in the chat page. You do not need to know C++ or
to have built a program before: every step gives the exact command, how long it takes, what it downloads or
writes, what you should see, and what to do if you see something else.

ChonkStream is an independent project. It is not made, endorsed or supported by Mistral AI. It does not include the
model: you download the model files yourself (step 2). The program you build and run is `nc.exe`: ChonkStream (nc.exe)
is the same thing throughout this guide.

**Contents**

- [What you need](#what-you-need)
- [Step 1. Get ChonkStream and check your PC](#step-1-get-chonkstream-and-check-your-pc)
- [Step 2. Download the model files](#step-2-download-the-model-files)
- [Step 3. Set up the build tools](#step-3-set-up-the-build-tools)
- [Step 4. Build the engine](#step-4-build-the-engine)
- [Step 5. Build the expert file (recommended)](#step-5-build-the-expert-file-recommended)
- [Step 6. Start and chat](#step-6-start-and-chat)
- [Daily use](#daily-use)
- [Updating](#updating)
- [Uninstalling](#uninstalling)
- [Troubleshooting](#troubleshooting)

---

## What you need

| | Needed | Notes |
|---|---|---|
| Operating system | Windows 11, 64-bit | Windows 10 has never been tried. Nothing else is supported. |
| Graphics card | NVIDIA, **16 GB of VRAM**, recent driver | Tested on an RTX 5070 Ti. Smaller cards were never tried and will very likely not load the model. |
| Processor | x86-64-v3 (**AVX2, FMA, BMI2**); **AVX-512** (F, BW, VL, VBMI, VNNI) recommended | The default build runs on both: at start-up it selects the AVX-512 kernel for the experts in RAM, or the AVX2 fallback when the processor or Windows does not provide AVX-512, with identical results. Developed and measured on AMD Zen 5 (Ryzen 9000 series) only: no processor without AVX-512 has been tried, the AVX2 kernel was run forced on that machine ([TROUBLESHOOTING.md](TROUBLESHOOTING.md#other-hardware)). CPUs without AVX2, FMA or BMI2 cannot run ChonkStream. |
| Memory | **32 GB of RAM** | Less was never tried. More free RAM = faster answers. |
| Disk | an **NVMe SSD** with about **175 GB free** if everything is on one drive | 63.3 GB for the model and about 1.3 GB for the build tools and the build; then the expert file's builder refuses to start unless the file's 49.6 GB plus a 60 GB margin (about 110 GB) are free on its drive. Afterwards the model and the expert file use 113 GB (the margin is given back). A hard disk (HDD) is far too slow. |
| Internet | for the downloads only | 63.3 GB (model) + about 300 MB (build tools). ChonkStream (nc.exe) itself never connects to the internet. |
| Python 3 | **required** | The build tools' installer (step 3) and the benchmark and test scripts need it; the engine itself does not. Get it from python.org and keep the "py launcher" option ticked. |

You do not need Visual Studio, the CUDA toolkit or administrator rights. Nothing is installed system-wide.

**How to open PowerShell in a folder.** In File Explorer, open the folder, click in the address bar, type
`powershell` and press Enter. A blue (or black) window opens in that folder. All commands below are typed there.

**About scripts.** Windows does not run PowerShell scripts by default. Each command below either starts with
`powershell -ExecutionPolicy Bypass -File ...`, or uses `start.bat` (which runs `start.ps1` the same way), or follows
the line below; none of them changes a system setting. The line below lasts until you close the window:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

---

## Step 1. Get ChonkStream and check your PC

**Time:** 2 minutes. **Downloads:** a few MB.

1. Download this repository (on its page: **Code > Download ZIP**), or clone it with git.
2. Unpack it into a folder with a **short path**, for example `C:\nc`. Long paths (deep inside Downloads or
   Documents) can break the build tools.
3. Open PowerShell in `C:\nc` and run the doctor:

```powershell
powershell -ExecutionPolicy Bypass -File .\doctor.ps1
```

**What you should see:** one line per check, each `OK`, `WARNING` or `MISSING`, then a line starting with
`Next step:`. On a fresh PC it is normal to see `MISSING` for the model files, the build tools and the engine:
the next steps add them. The doctor changes nothing on your PC; run it whenever you want.

**If you see** `This PC cannot run ChonkStream`: the lines marked `MISSING` say why (no NVIDIA GPU, no AVX2, too little
memory). There is no workaround for those today.

---

## Step 2. Download the model files

**Time:** depends on your connection (63.3 GB: about 1.5 hours at 100 Mbit/s). **Writes:** 63.3 GB.

The model is published by Mistral AI in the repository **`mistralai/NemoChonk-Nano-95B-A7B-Preview`**. You obtain
the files yourself, under the model's own licence: read it on the repository page before you download. If the
page asks you to accept conditions or to log in, do that first.

You need exactly these 7 files, all in **one folder** (for example `D:\models\nano`, on an NVMe SSD):

| File | Size |
|---|---|
| `consolidated-00001-of-00004.safetensors` | 20.0 GB |
| `consolidated-00002-of-00004.safetensors` | 20.0 GB |
| `consolidated-00003-of-00004.safetensors` | 20.0 GB |
| `consolidated-00004-of-00004.safetensors` | 3.3 GB |
| `consolidated.safetensors.index.json` | 5.2 MB |
| `params.json` | 4 KB |
| `tekken.json` | 33.5 MB |

The repository may contain other files (for example another copy of the weights in a different format): do not
put them in this folder. The engine loads every `.safetensors` file it finds there and stops if a tensor appears
twice.

**Two ways to download:**

- **In the browser:** open the repository's file list and download the 7 files one by one into the folder.
- **With Python** (resumes if interrupted). Install the downloader once, then download only the 7 files:

```powershell
py -3 -m pip install --user huggingface_hub
py -3 -c "from huggingface_hub import snapshot_download; snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview', local_dir=r'D:\models\nano', allow_patterns=['consolidated*.safetensors', 'consolidated.safetensors.index.json', 'params.json', 'tekken.json'])"
```

  If it answers that you must be logged in, run `py -3 -c "from huggingface_hub import login; login()"`, paste
  an access token from your account settings on the model site, and start the download again.

**Check:** run the doctor with your folder. The `Model files` line must say `OK`:

```powershell
powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -ModelDir D:\models\nano
```

**If you see** `... is incomplete (N of M bytes)`: that file was cut short; download it again. `... is missing`:
the file is not in that folder (check the name and the folder).

ChonkStream only reads these files; it never changes them.

---

## Step 3. Set up the build tools

**Time:** about 5 minutes. **Downloads:** about 300 MB. **Writes:** about 1 GB in `C:\nc-tc`.

ChonkStream is built from its source code on your PC. This script fetches the compiler (llvm-mingw release
`20261215`, about 190 MB) and a small Python environment with numpy and NVIDIA's runtime kernel compiler
(`nvidia-cuda-nvrtc-cu12==12.9.86`) into one folder; the parameters `-LlvmMingwTag` and `-NvrtcVersion` change these
versions. It installs nothing system-wide.

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 -Dir C:\nc-tc
```

Keep `-Dir` short (`C:\nc-tc` is a good choice): Windows' 260-character path limit breaks pip and deep toolchain
trees. It needs the `py` launcher of Python 3 (see "What you need") and Windows' built-in `tar`.

**What you should see:** `downloading llvm-mingw-...zip (about 190 MB) ...`, then a `clang version ...` line,
`creating the Python environment ...`, and finally `toolchain ready in C:\nc-tc`.

**If you see** `py: The term 'py' is not recognized`: install Python 3 from python.org with the "py launcher"
option, open a new PowerShell window and run the command again. A download error: check your connection and run
the same command again (finished parts are kept).

---

## Step 4. Build the engine

**Time:** about 30 seconds on the development machine (8 cores; 33 files, two compiled at a time), longer on a
smaller CPU. **Writes:** about 300 MB in `C:\nc\build` and `C:\nc\dist`.

The simplest way is to let the start script do it: it notices that the engine is missing, says so, builds it, and
then starts it. Go to step 6 and run `.\start.bat -ToolchainDir C:\nc-tc` (you give the folder once; it is
remembered).

To build by hand instead (same result):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
$env:NC_TC = 'C:\nc-tc'
. .\env.ps1
& .\build.ps1 nc            # compiles the engine: build\nc.exe
& tools\make_dist.ps1       # dist\ = nc.exe + the two NVRTC DLLs it needs
```

**What you should see:** a line per compiled file, `built build\nc.exe`, then a small table listing `nc.exe`,
`nvrtc64_120_0.dll` and `nvrtc-builtins64_129.dll` in `dist\`.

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

**If you see** `set NC_TC to the directory created by tools\setup_toolchain.ps1`: step 3 is not done, or you
chose another folder: set `$env:NC_TC` to it. `COMPILE FAILED`: send the lines that follow it with your report.

---

## Step 5. Build the expert file (recommended)

**Time:** about 5 minutes on the development machine's NVMe SSD, longer on a slower one. **Writes:** 49.6 GB.
**Needs:** about 110 GB free on that drive when it starts (the file's 49.6 GB plus a 60 GB margin; it refuses to
start with less). Only the 49.6 GB stay used afterwards.

The model has 14,336 "experts" (3.3 MB each); only a few are used per word, and those not already in memory are
read from the SSD while the model writes. The expert file stores every expert once, already in the layout the
engine computes with, so each read is one straight copy. The engine works without it, but it is faster with it:
6 % faster with 17 GiB of RAM for the experts, 16 % faster with 6 GiB (measured on the development machine). It is
made from your model files, on your PC, and is only valid for them.

```powershell
Set-ExecutionPolicy -Scope Process Bypass
$env:NC_TC   = 'C:\nc-tc'
$env:NC_CKPT = 'D:\models\nano'          # your model folder
. .\env.ps1
& .\build.ps1 xf_expfile                 # the tool: build\xf_expfile.exe
build\xf_expfile.exe selftest            # a few seconds; must end with "selftest: ok"
New-Item -ItemType Directory -Force data | Out-Null   # the tool does not create folders
build\xf_expfile.exe build               # writes data\experts.ncx (49.6 GB)
build\xf_expfile.exe verify --checksums  # reads it back: about 8 s on the development machine
```

The file goes to `C:\nc\data\experts.ncx`, where the engine finds it by itself. To put it on another drive, create
the folder first (`New-Item -ItemType Directory -Force E:\nc-data`), add `--out E:\nc-data\experts.ncx` to `build`
and `--file E:\nc-data\experts.ncx` to `verify`, then start once with `.\start.bat -ExpertFile E:\nc-data\experts.ncx`
(it is remembered). That drive needs the 110 GB free instead.

**What you should see:** `build` prints the free space it found, then its progress; `verify --checksums` ends with
`VERIFY OK`. The doctor's `Expert file` line then says `OK`.

**If** `build` stops (power cut, window closed) or exits with code 3: run the same `build` command again, it
resumes where it stopped. `refusing to start: not enough free space`: free space on that drive, or use `--out`
with a folder on another drive. `cannot open ... (error 3)`: the target folder does not exist; create it as shown
above. `verify` exits with code 4: the file is damaged; delete `data\experts.ncx` and build it again.

---

## Step 6. Start and chat

**Time:** about 15 seconds to load the model on the development machine, with the expert file (the window shows the
progress).

Double-click **`start.bat`** in `C:\nc`, or in PowerShell:

```powershell
.\start.bat
```

The first time, it asks for your model folder (type `D:\models\nano`, or wherever you put the files) and remembers
it in `start.settings.json` next to the script. If you set up the build tools somewhere other than `C:\nc-tc`,
add `-ToolchainDir <folder>` the first time.

**What you should see** in the window (from the development machine; your figures differ):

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
  memory next time (it records this in `usage.bin` next to `nc.exe`). On the development PC, with a 21 GiB arena and
  a 256 MB VRAM reserve, generation ran at 63.21 tokens per second on ten new prompts from a fresh installation (the
  expert file built, no usage file yet) and 70.30 once the engine had learnt from eight short conversations (256
  tokens, one run per prompt; a token is about three quarters of a word). The speed also depends on the topic: 65.71
  to 78.07 tokens per second over four kinds of prompt with learnt statistics (medians of 3 runs); at default settings
  71.57 over the four. The first long prompt after building can take about 8 seconds more, once.
- The strip above the conversation shows the engine's live statistics: the speed now and for the whole answer, the
  time to the first token, the share of experts served from memory (VRAM or RAM) and the SSD reads per token.
  To hide it, untick **Settings > Show the statistics strip**.
- The model thinks before it answers. Its thinking appears folded ("Thinking"); click it to read it. In
  **Settings** you choose how much it thinks (Light / Normal / Deep), the style (Precise / Balanced / Creative),
  the answer length limit and optional instructions (for example "Answer in French").

To check the whole installation without the browser, run `.\start.bat -SelfTest`: it starts the engine, sends a
short question and a cancelled one through the chat page's address, prints `PASS` or `FAIL` for each, and stops.

---

## Daily use

| You want to | Do this |
|---|---|
| Start | double-click `start.bat` (or `.\start.bat` in PowerShell) |
| Stop | press **Ctrl+C** in the engine window, or close it. The engine saves its statistics and exits. |
| Reopen the chat page | press **O** in the engine window, or open `http://127.0.0.1:8080/` |
| Start a new conversation | **New conversation** in the page (the current one is deleted) |
| Stop an answer | **Stop** button, or **Esc** |
| Chat without the browser | `.\start.bat -Console` (`/reset` = new conversation, `/exit` or an empty line = quit) |
| Give the experts less RAM (to keep RAM for other programs) | `.\start.bat -RamGB 12` (default: free RAM minus 3 GB; less is slower) |
| Use all the memory (nothing else running) | `.\start.bat -RamGB 21 -EngineArgs '--vram-reserve-mb 256'`: read [USAGE.md, Using all the memory](USAGE.md#using-all-the-memory) first |
| Use another port | `.\start.bat -Port 8090` |
| See what start.bat would run | `.\start.bat -PrintOnly` |
| See the engine's technical log | `.\start.bat -ShowLog`, or read `logs\engine.log` |
| Forget the remembered folders | `.\start.bat -Forget` |
| Use ChonkStream from another program | the server speaks the OpenAI chat API: base URL `http://127.0.0.1:8080/v1`, any API key. Details in [USAGE.md](USAGE.md#the-local-server). |

Before a long session, close games, video editors and other AI tools: the engine measures free VRAM and RAM when
it starts and uses what it finds.

---

## Updating

1. Replace the project files with the new version (download the ZIP again and unpack it over `C:\nc`, or
   `git pull`). Your `start.settings.json`, `data\`, `dist\usage.bin` and `logs\` are not part of the download
   and stay.
2. Rebuild the engine: `.\start.bat -Rebuild`.
3. Keep the expert file. If a new version changes its layout, the engine says at start-up
   `the expert file is not used: ...` and runs without it; then delete `data\experts.ncx` and redo step 5.

---

## Uninstalling

ChonkStream installs nothing in Windows: no service, no registry entry, no system setting. To remove everything,
delete:

| What | Where | Size |
|---|---|---|
| the project, with the built engine, the expert file, your usage statistics, the logs and the remembered settings | `C:\nc` | up to about 50 GB |
| the build tools | `C:\nc-tc` | about 1 GB |
| the model files | your model folder, e.g. `D:\models\nano` | 63.3 GB |
| the saved conversation | in the chat page: **Settings > Delete the saved conversation** (before deleting the rest), or clear the site data of `127.0.0.1` in your browser | small |

If you installed Python only for ChonkStream, remove it in **Windows Settings > Apps**. The Python download helper of step
2 can be removed with `py -3 -m pip uninstall huggingface_hub`.

---

## Troubleshooting

The engine stops with a line starting with `fatal:`; `start.bat` shows the last lines and a hint. The most
common cases (more in [TROUBLESHOOTING.md](TROUBLESHOOTING.md)):

| You see | Why | What to do |
|---|---|---|
| `running scripts is disabled on this system` | Windows blocks `.ps1` files by default | use `start.bat`, or `powershell -ExecutionPolicy Bypass -File .\start.ps1` |
| `fatal: this nc.exe was built for ...; this CPU lacks ...` | the engine was built for another CPU (with `NC_MARCH` set) | if the line says to rebuild: remove `NC_MARCH` (the default build runs on every supported CPU) or set `$env:NC_MARCH = 'native'`, then `.\start.bat -Rebuild` (step 4); if it says the processor is not supported, it lacks AVX2, FMA or BMI2 and cannot run ChonkStream |
| `fatal: GPU out of memory: wanted ... MB, ... MB free` | another program holds VRAM | close games, video and AI programs; run the doctor to see the VRAM in use |
| `fatal: tiers: cannot pin the RAM arena: ...` | not enough free RAM at start-up | close large programs, or `.\start.bat -RamGB 8` |
| `fatal: NVRTC not found: put nvrtc64_*.dll ...` | the engine cannot find NVIDIA's kernel compiler DLLs | run `tools\make_dist.ps1` (step 4), or start with `-ToolchainDir C:\nc-tc` |
| `fatal: nvcuda.dll not found: an NVIDIA driver is required` | no NVIDIA driver | install the current driver from nvidia.com |
| `fatal: CUDA error ...` or `NVRTC compile failed` | driver too old or GPU in a bad state | update the NVIDIA driver; restart the PC |
| `fatal: checkpoint: ... truncated download?`, `no *.safetensors file in ...`, `has no params.json` | model folder wrong or incomplete | run `powershell -ExecutionPolicy Bypass -File .\doctor.ps1 -ModelDir <folder>`; download what it lists (step 2) |
| `no expert file found` / `the expert file is not used: ...` | step 5 not done, or the file does not match these model files | the engine runs anyway, a little slower; build or rebuild the file (step 5) |
| `Port 8080 is used by another program` | another server uses that port | `.\start.bat -Port 8090` |
| The page says **Server not reachable** or **The engine is not running** | the engine window was closed or the engine stopped | start it again; the conversation is kept in the page |
| The page says **Loading the model...** | the engine is still loading | wait; the window shows the progress |
| **This conversation is now longer than the model's context window** | the conversation exceeds the engine's context window (262,144 tokens, its default and the largest it is configured and validated for) | **New conversation** |
| **The answer reached the length limit**, or "used the whole length limit for thinking" | the limit in Settings is too low for this question | raise **Answer length limit** or choose lighter **Thinking**, then **Regenerate** |
| **The engine is busy with other requests** | another program is using the same engine | wait a moment; the engine answers one request at a time |
| `the Host header must name this machine (localhost)` | the page was opened through another name or address | use `http://127.0.0.1:8080/` or `http://localhost:8080/` |
| Answers are much slower than usual | other programs use the GPU, RAM or SSD, or the first runs of a new kind of conversation | close them; keep `dist\usage.bin` (deleting it makes the engine start cold) |
| The screen freezes or flickers after you lowered `--vram-reserve-mb` | the display needs the VRAM the engine leaves free (1 GB by default) | go back to the default; lower it only as in [USAGE.md](USAGE.md#using-all-the-memory) |

Still stuck: run the doctor (step 1) and `.\start.bat -SelfTest`, and include their output and `logs\engine.log` when
you ask for help. Check first that they contain nothing you want to keep private (they show your folder names).
