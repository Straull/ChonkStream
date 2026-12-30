# Troubleshooting, FAQ and other hardware

Fixes for the messages and symptoms you may meet when building or running ChonkStream (nc.exe), answers to common
questions, and what to expect on hardware other than the tested machine. Messages shown by `start.ps1`, `doctor.ps1`
and the chat page are covered in [INSTALL.md, Troubleshooting](INSTALL.md#troubleshooting).

## Contents

- [Build and start-up](#build-and-start-up)
- [While it runs](#while-it-runs)
- [Questions](#questions)
- [Other hardware](#other-hardware)

## Build and start-up

**`env.ps1` says "set NC_TC to the directory created by tools\setup_toolchain.ps1".**
Set `$env:NC_TC` to the `-Dir` you gave the toolchain script, in the same PowerShell, before `. .\env.ps1`.

**"running scripts is disabled on this system".**
Run `Set-ExecutionPolicy -Scope Process Bypass` in that window first. It affects that window only.

**"no checkpoint directory: pass --ckpt DIR or set NC_CKPT".**
Each new PowerShell window starts without `NC_CKPT`. Set it again, or add `--ckpt D:\models\nano`.

**The engine stops at start-up with a message about a tensor that "appears twice" or about the shard index.**
The model folder holds more than the seven files of the checkpoint. The engine loads every `.safetensors` file it
finds there: move every other weight file (for example a second copy of the model in another layout) out of it.

**`fatal: this nc.exe was built for ...; this CPU lacks ...`.**
The program was built for another processor (for example with `$env:NC_MARCH = 'znver5'`); the start-up check stops it
before it can crash. If the line says to rebuild: unset `NC_MARCH` (or set `$env:NC_MARCH = 'x86-64-v3'` for the
portable dynamic AVX-512 / AVX2 build, or `'native'` for this CPU) before `. .\env.ps1` and build again (the build
notices the new flags and recompiles everything), or run `.\start.bat -Rebuild`. If it says the processor is not
supported, a required x86-64-v3 set (AVX2, FMA, BMI2, etc.) is missing and no build can run. A line ending with "the
operating system has not enabled their registers (XCR0)" means the processor has the sets but Windows does not allow
them (for example in some virtual machines).

**`serve: cannot read --page ...`, or `--page ... is not valid UTF-8`.**
The chat page file given to `nc serve --page` (by `start.ps1`: `web\chat.html`) is missing, empty, over 4 MB or not
UTF-8. The server checks it before loading the model. Restore `web\chat.html` from the repository.

**`xf_expfile build` stops with "cannot open ... (error 3)".**
The folder of the expert file does not exist; the tool does not create folders. Create it
(`New-Item -ItemType Directory -Force data`), then run the same command again.

**The engine stops with "cannot pin the RAM arena".**
Not enough free physical memory for the arena it computed or that you asked for. The message gives the largest
`--ram-gb` that would work at that moment. Close programs, or pass a smaller `--ram-gb`. If it says the arena was
reduced, the run continues with fewer experts in RAM and is slower.

**"expert file ... not used: ...; experts are read from the checkpoint shards".** The file is incomplete, damaged or was built
from another checkpoint. The engine works without it, about 6 % slower at 17 GiB and 14 % slower at 6 GiB; the JSON report says
`degraded` when a file was found but is not in use (a missing file is not reported as degraded: the start-up log says `expert
file: none found`). Check it from the ChonkStream folder with `dist\xf_expfile.exe info` and `dist\xf_expfile.exe verify
--checksums` (built from source: `build\` instead of `dist\`; a file in another place: add `--file E:\nc-data\experts.ncx`). If a
build was interrupted, run `install.ps1 -FastFiles`: it completes the file. The engine checks only a few records when it opens the
file: after copying or moving it, run `verify --checksums`, or run the engine with `--expfile-verify` (each record checked as it
is read; a bad record is re-read from the checkpoint and the file is dropped).

**"compact file ... not used: ...; the RAM arena holds raw records", or "compact records: not used (...)".** The
second expert file (`data\experts2.ncx`) is missing, incomplete, damaged, or was built from another first file or
checkpoint; or the engine does not meet its conditions (at least 3 CPU expert threads with the AVX-512 kernel,
`--rank-sum on`). The engine runs with full records in the RAM arena, as 1.0.1 did: same results, fewer experts in
RAM, a little slower. On a processor without AVX-512 the installer does not build the second file by default
(`-ExpertFile2 PATH` builds it, and the engine then uses it). Check the file with `dist\xf_expfile2.exe info` and `verify` (built from source: `build\`; another place: `--file`); if a build was interrupted,
run `install.ps1 -FastFiles`, or `xf_expfile2.exe build` until it exits with code 0 (code 3 means "not finished"; [INSTALL.md, step
5](INSTALL.md#step-5-build-the-expert-files-recommended)). A warning that the compact file is "no longer used after a
failed read" means a read failed while the engine ran: that run goes on, slower, with identical results and a
`degraded` report; verify or rebuild the file before the next run, or start with `--expfile2 off`.

## While it runs

**Text appears in small jumps instead of token by token.** Since 1.2.0 the engine checks four tokens at a time before
it shows them ([the draft head](HOW-IT-WORKS.md#the-draft-head)). `--draft-head off` shows every token by itself, a
little slower.

**A program gets 403 `foreign_origin`, `host_not_allowed` or `invalid_token`.** The server refuses what looks like a
web page of another site. `foreign_origin`: the program sends an `Origin` header, as browser extensions and programs
built on a browser do; it cannot be used today. `host_not_allowed`: the address uses another name than `localhost` or
`127.0.0.1`; add it with `--allow-host`. `invalid_token`: `/api/` routes need the token of the running server
([API.md](API.md#access)). `/v1/` routes need none.

**The engine says that it "would be open to other computers" and stops.** `--allow-remote` now needs a good key. Make one with
`nc.exe newkey` and put it in `NC_API_KEY` ([how](USAGE.md#use-the-engine-from-another-computer)).

**403 `not_open` or `closed_to_remote`, or 429 `too_many_wrong_keys`.** `not_open`: a proxy or tunnel passed on a request of another
computer, and the server is for this computer only; also a proxy in a container counts as another computer. Start it with
`--allow-remote` and a key. `closed_to_remote`: that part is not open to other computers; the message names the option.
`too_many_wrong_keys`: wait the seconds that the message gives.

**"Other programs use the VRAM", or 503 `context_vram_unavailable`.** The conversation grew, the experts had already left the
card, and a game or another program holds the rest. Close it, then use Continue or send the message again. The server
keeps running.

**`Tiers: cannot allocate the RAM arena`, or "Windows gives this program less memory than there is free RAM".** RAM and page
file together are the limit for all programs, and what the engine puts on the graphics card counts too. The page file is
off, or fixed at a small size: let Windows manage it (System > About > Advanced system settings > Performance > Advanced > Virtual
memory), or set at least 16 GB. Until then the engine starts with fewer experts in RAM and answers more slowly.

**"the usage history could not be read" or "was not saved".** Another program held `usage.bin`, or the folder of `nc.exe`
cannot be written. The answers are not affected; the next start may be slower. Give another place with `--usage FILE`.

**A program gets 503 `model_loading`.**
Since 1.2.0 the port is open while the model loads. Wait until `/health` says `"status":"ok"`.

**A script or a local MCP server is refused.** `nc-sandbox.exe` must lie next to `nc.exe` (`& .\build.ps1 nc`, then `&
tools\make_dist.ps1`). A program in Desktop, Downloads or Documents itself is refused too: put it in a folder of its
own.

**An MCP server stays in the state `failed`, `new` or `changed`.** `new` and `changed` wait for your review in the settings of the
page (Tools and web > MCP servers). `failed`: read `<data>\logs\mcp-<name>.log`. A server that ended four times stays `failed` until
`nc serve` starts again. During its first start a server has no network and no folder, so one that needs them to list its tools
cannot be approved ([why](SECURITY-MODEL.md#mcp-servers-approved-once-then-pinned)). `npx` and `uvx` are refused: install the server
and start the installed file.

**Every tool call asks, although I chose "always allow".** The conversation holds text from outside, or MCP servers
are on. This is on purpose ([why](SECURITY-MODEL.md#text-from-outside-untrusted-text)). Start a new conversation for a
task without outside text.

**A snapshot in the library is marked as incompatible, or a request gets 409 `session_incompatible`.**
It was saved by another build, checkpoint or `--kv`. Read the document again.

**The engine stopped with `fatal: Tiers::set_heat: inside a pending step`.** A fault of 1.2.0 with long messages,
corrected in 1.2.1 ([who is affected](../CHANGELOG.md#121-2026-12-22)). Update, or start 1.2.0 with `--ingest-heat
legacy`.

**The engine stopped with `fatal: expert slab: slot ... out of range`.** A fault of 1.4.0 with long prompts, repaired in 1.5.0. Update.

**I cannot find a button in the new chat page.** 1.5.0 moved most of them: [where things are now](USAGE.md#new-page-where-things-are-now).

**The server stopped with exit code 3.** The GPU was lost: a driver reset, or a device error. `start.ps1` starts the
server again by itself, at most 3 times in 10 minutes. If it happens again, update the driver, go back to the default
`--vram-reserve-mb`, and check the temperature: click on **Ready** in the message box of the page.

**The PC feels sluggish.**
By default the engine leaves only about 3 GB of RAM to everything else (2.8 to 3.0 GB measured during generation).
Give it less with `--ram-gb`, or keep more free with `--reserve-gb 6`. Each GiB given back cost roughly 0.4 ms per
token between the default arena and 17 GiB (`code` prompt: 63.45 tokens/s at the default arena of version 1.0, 58.18
at 17 GiB), more below.

**The screen froze or flickered, or Windows reported that the display driver stopped responding.**
The GPU also drives the desktop. The engine leaves 1 GB of VRAM free for it (`--vram-reserve-mb 1024`). If you lowered
the reserve, go back to the default. The 256 MB reserve of the maximum configuration ran without any display or
driver event on the test machine, with nothing else using the GPU; during development, filling the VRAM from a
second program once froze the machine. Keep the default on a card that drives a screen unless the engine is the
only program using the GPU ([USAGE.md](USAGE.md#using-all-the-memory)), and do not start GPU-heavy programs
(games, video editing, other AI tools) while the engine runs. If another program needs VRAM at the same time, give
the engine a smaller slab with `--vram-gb X`.

**Text sent to or received from the server shows garbled accents or quotes.**
Requests must be UTF-8, and answers are UTF-8. In Windows PowerShell 5.1, decode answers as in the
[request example](USAGE.md#a-request-from-powershell).

**A prompt file gives a nonsense answer.**
The file is probably UTF-16 (what `>` writes in Windows PowerShell 5.1). Save it as UTF-8
([USAGE.md](USAGE.md#interactive-chat)).

**The first tokens are slow.** Expected in four cases: the very first conversations (no usage file yet); the start of
any conversation on a new topic (more misses until the placement follows it); a long prompt (ingestion time, then a
few slower tokens while the expert slab fills again); and the first start after installation, or after an update of
the engine or of the NVIDIA driver. That start compiles the GPU kernels: with 1.3.0 it was ready after about 20 s
instead of 14, and its first 4K prompt took about 19 s instead of 4 (one run, `--ram-gb 17`). The engine keeps them in
`kernel-cache\` next to `nc.exe`, so later starts, from any folder, are not affected (1.0.1 compiled them again at
every first start from a new folder). If every start is slow again: check that the folder of `nc.exe` can be written
(otherwise the engine uses `ChonkStream\kernel-cache` in the local application-data folder of the Windows account),
that no `CUDA_CACHE_DISABLE` is set in the environment, and that the load log's `kernel cache:` line names the folder
you expect. Figures: [PERFORMANCE.md](PERFORMANCE.md#prompt-ingestion); how it works:
[HOW-IT-WORKS.md](HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache).

**A long prompt is very slow (minutes instead of seconds), and a line `warning: N prompt tokens fed token by token
(much slower): too little RAM for the ingestion pass (...)` appears.**
The fast layer-major pass was refused because too little RAM was available: it plans 0.7 to 0.9 GB of host memory
with its default reader, and runs only when at least `--ingest-keep-gb` (1.5 GB by default) stays available after
that. 1.1.0 first tries three smaller readers (down to about 0.16 GB at 4K, `--ingest-budget graded`), so this line
means that even the smallest did not fit. The prompt was then fed
token by token, about ten times slower (a 64K prompt: about 17 minutes instead of 52 s). Give the engine a smaller
`--ram-gb` (or leave `--ram-gb` out: the default arena leaves enough), close programs opened since the engine
started, or, on a machine with nothing else running, lower the margin with `--ingest-keep-gb 1` (at least 0.5). The
run report says `"result": "not_run"` under `ingest`, with the reason in `note`; the server says
`"ingest": "not_run"` in each answer's `usage.engine`. With an arena above about 21 GiB on a 32 GB machine (the
trade-off described in [USAGE.md](USAGE.md#using-all-the-memory)) this is expected for long prompts. Version 1.0 kept
2.5 GB, refused the pass at the default settings of a 32 GB machine for every prompt of 150 tokens or more, and said
so only in a log line (`ingest: N tokens NOT ingested by the pass (host memory: ...)`, absent with `--quiet`); 1.0.1
keeps 1.5 GB.

**The PC runs out of memory while a very long prompt is read.** The engine keeps at least `--ingest-keep-gb` (1.5 GB) of RAM
available when the pass starts, but other programs can take it meanwhile: with a million tokens and 1.3.0, 2.9 GB were
left at the lowest with `--ram-gb 20` (more than 24 GiB free at the start) and 2.4 GB with `--ram-gb 17` (21.3 GiB free). Close other programs, or give the experts less with `--ram-gb`.

**A grey line says that `experts-guess.bin` or `experts-topics.bin` is missing.** These two data files of 1.4.0 belong beside
`nc.exe`. The answers are the same without them, a little slower. Take them from the release ZIP, or run `update.ps1` with it
again.

**A line says that generation goes on without `--mtp-spec`.** The [speculative head](USAGE.md#the-speculative-head) did not
get its VRAM, or a request uses something it does not work with. The answer is the same.

**Generation is very slow and the load log's `cpu experts (...)` line shows many threads.**
An explicit `--threads N` above the number of logical CPUs the process may use is accepted without a warning and is
much slower (20 threads on 16 logical CPUs: 13.9 against 37.5 tokens/s). Leave `--threads` out. The same applies to
`--thread-placement off` when the process may not use logical CPU 0.

**Generation is much slower than the README's benchmarks.**
Check the `tiers:` line at start-up (how much RAM was available, how many experts went to VRAM) and the SSD misses
per token at the end. Typical causes: other programs holding RAM or VRAM at start-up, another program reading or
writing the SSD (updates, backups, cloud synchronisation, antivirus scans: one run disturbed by other SSD activity in
a development series fell to 48 tokens/s, against 64 to 67 for the same conversation undisturbed), a missing expert
file, or a very long context.

**I changed something and the output changed.**
The seed, the cache format, 12-bit packing and the ingestion path change the text; the memory settings and the expert
file do not ([CORRECTNESS.md](CORRECTNESS.md#reproducibility)).

## Questions

**Can I put the model or the expert file on a hard disk or a USB drive?**
It will run, very slowly: every miss is a random 3.3 MB read. Only an NVMe SSD was tested. Put both on your fastest
NVMe drive: misses are read from the expert file (from the checkpoint when there is no expert file).

**Does the PC have to stay awake during a long run?** `nc serve` asks Windows not to sleep while a request is worked
on. If you put the PC to sleep yourself, the request should go on after the wake-up; this was not tested with a real
sleep.

**Can I use my own client (Open WebUI, an OpenAI library)?** The server follows the OpenAI chat-completions layout,
tool calls included, but was not tested with any third-party client. Use the base URL `http://127.0.0.1:8080/v1`;
[CLIENTS.md](CLIENTS.md) has the other settings.
Clients must send back `reasoning_content` for the conversation reuse to work; a client that drops it gets correct
answers, but every turn ingests the whole conversation again ([USAGE.md](USAGE.md#behaviour-to-know)).

**Can it read PDF files?**
Not in this version. Paste the text, or attach images of the pages.

**Does anything leave my PC?** Not by itself. The web tools, web search and MCP servers can send data when you turn
them on and allow them ([SECURITY-MODEL.md](SECURITY-MODEL.md)).

**Where are my files?** Chats, attachments, snapshots, recorded runs, logs and tool settings in `dist\data\` ([the
data folder](USAGE.md#the-data-folder)), in clear text; `usage.bin` next to `nc.exe` (per-expert statistics, no text;
do not publish it); session files where you saved them; the expert files in `data\` or where you put them; the
compiled GPU kernels in `kernel-cache\` next to `nc.exe` (a few MB per engine and driver version, at most 512 MB; safe
to delete, they are compiled again at the next start); the small copy of Python for [Calculate with
Python](USAGE.md#calculate-with-python) in `%LOCALAPPDATA%\Programs\ChonkStream Python`; nothing is written into the model folder.

**Why must the toolchain path be short?**
Windows' 260-character path limit breaks pip and deep toolchain trees. `C:\nc-tc` works.

## Other hardware

Everything below is untested unless stated. The engine sizes itself from what it finds at start-up, so it will try
to run on other configurations, but no speed can be promised.

| If you have | What to expect, and what to try |
|---|---|
| **More RAM (48 or 64 GB)** | A larger default arena, fewer misses: on the 32 GB machine each GiB above 17 removed about 0.4 ms per token up to the 20.6 GiB of the default arena (version 1.0), and 22.5 GiB still gave 69.81 tokens/s against 67.42 at 21 GiB (prompt `code`, 1.0.1). Holding every expert that is not in VRAM would take an arena of about 40 GB. Not measured |
| **Less RAM (16 GB)** | A small arena and many misses. On the 32 GB machine a 6 GiB arena gave 34.14 tokens/s with version 1.1.0 (prompt `code`, against 65.44 at 17 GiB); less RAM than that has not been tried. Close everything else and keep the expert file |
| **A 24 GB or larger card** | More expert slots; less waiting for the CPU and the SSD. Not tried. A card that does not drive a screen could also use a smaller `--vram-reserve-mb` |
| **A 12 GB card** | **Simulated on a 16 GB card, not yet confirmed on a real one.** The simulation (`bench\sim12gb.ps1`): the engine leaves 5 GB of VRAM free instead of 1; for loading, one conversation and one picture also a helper program that really holds 4 GB. On an RTX 5070 Ti with 32 GB of RAM and AVX-512. The four reference conversations, with the speculative head off and on, the answers after 4K, 16K and 64K tokens and the answer to a picture had the same token ids as with 16 GB; by what the card reported, at least 1,774 MB would have stayed free on 12 GB. The dense weights need the same 6.1 GB whatever the card, so 1,248 experts fit in VRAM (1,056 with the head) instead of about 2,500, and more work falls on the CPU and the SSD: 94.97 tokens/s, 96.03 with the head (median of the four conversations of 500 tokens, one run each, `--ram-gb 20`, both expert files, the program of 1.5.0 before its changes to generation). A 64K prompt is read in 4 parts instead of 2 and took 38.9 s to the first token; with the head on, 8 parts and 50.9 s (one run each, `--ram-gb 14`). No 12 GB card has the speed of this one: expect less. Close other programs that use the card: when they take more than about 1.5 GB (1 GB with the speculative head on), prompts of 150 tokens or more no longer fit in the fast pass and are read token by token, about ten times slower (calculated, not tried); `--ingest-long-reserve-mb 512` then lets the pass use half of the reserve. Below 12 GB the model is not expected to fit with a useful slab |
| **A processor without AVX-512 (x86-64-v3: AVX2, FMA, BMI2)** | Supported by the default `x86-64-v3` build through the AVX2 fallback kernel (chosen automatically at start-up via CPUID and XCR0; bit-identical to the canonical arithmetic and to the AVX-512 kernel). **The engine was not tried on such a processor**; its CPU kernels were, on a Ryzen 5 5600X (`t_avx2`, `t_compact`). Measured on the development machine (Ryzen 7 9800X3D) with the fallback forced (`NC_CPU_KERNEL=avx2`): the kernel alone, on records that left the caches, takes 183 to 190 µs per expert on one thread against 95 to 111 with AVX-512 (about 1.9 times slower; `tools\bench_kernel.cpp` on synthetic records and the same measurement on real ones) and is 5 to 27 % slower on 7 threads, where memory bandwidth limits both kernels; with the 1.0.1 engine, generation over the four reference conversations gave 64.62 against 64.67 tokens/s at a 17 GiB arena (12 paired runs) and 72.55 against 72.86 at 21 GiB with `--vram-reserve-mb 256` (8 paired runs), with 2 to 3.5 % more time in the CPU experts, and a 4,113-token prompt reached its first token in 7.0 s with either kernel. With 1.4.0 at 20 GiB the difference is larger: 109.99 against 118.24 tokens/s ([PERFORMANCE.md](PERFORMANCE.md#generation)). A processor with fewer cores or slower memory may lose more. After 1.6.0 the AVX2 kernel also evaluates the compact records of the second expert file: 8 to 12 % less time per expert than full records on the Ryzen 5 5600X with 1 to 5 threads (`t_compact --bench`, synthetic records), and more experts in the same RAM. Generation with it was not measured, and all the figures above are with full records. Processors older than x86-64-v3 (lacking AVX2, FMA or BMI2) are not supported and `nc.exe` says so in one line at start-up |
| **Another AVX-512 processor** (other Zen generations, some Intel) | The default `x86-64-v3` build detects AVX-512 F/BW/VL/VBMI/VNNI at start-up and uses the AVX-512 kernel automatically. You can also build with `$env:NC_MARCH = 'native'` (or `'znver5'` for the Zen 5 benchmark reference). Expect different speeds: the CPU evaluates the RAM experts |
| **Fewer cores** | Tested by restricting the process to 1 to 4 logical CPUs and to masks without CPU 0: the engine runs correctly and places its threads inside the mask; speed depends on the expert threads. Leave `--threads` at its default |
| **A hybrid processor, two core complexes, more than 64 logical CPUs** | Untested. On a hybrid processor the engine thread goes to the last performance core and `--pool-tail auto` turns itself on. With two core complexes the engine thread may be on the other one; try `--thread-placement off` and compare |
| **A faster SSD, or two** | Misses are about 97 % SSD transfer time, so a faster drive helps directly. Two drives are not used by the engine today |
| **A SATA SSD, a hard disk, two-drive setups** | Untested; every miss is a 3.3 MB random read, and the speed figures assume reads of about 1 ms each |
| **A GPU of another generation** | Kernels are compiled at start-up for the card found, but only the RTX 5070 Ti was tested. The card needs compute capability 8.0 or higher (GeForce RTX 30 series, RTX A series, or newer): on an older one, such as a Titan RTX, a Quadro RTX or a Tesla T4, the engine says so and ends before it loads the model |
| **Linux, macOS, AMD or Intel graphics** | Not supported |
