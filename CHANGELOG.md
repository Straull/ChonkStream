# Changes

## 1.1.0 (2026-12-21)

Faster generation, the same tokens: every change to the engine below gives logits byte-identical to those of 1.0.1
and the same generated tokens for the same prompt, options and seed. Generation speed at `--ram-gb 21
--vram-reserve-mb 256`: 80.65 tokens/s (1.0.1: 72.46), four prompts x 3 runs
([PERFORMANCE.md](docs/PERFORMANCE.md#generation)); at default settings 78.50 tokens/s (1.0.1: 71.39).

### Engine

- **Compact expert records in the RAM arena** (`--expfile2 auto|off|PATH`, default `auto`; environment variable
  `NC_EXPFILE2`). A second derived file, `data\experts2.ncx` (about 46.5 GB, built from `data\experts.ncx` by the
  new tool `xf_expfile2.exe`), stores every expert without its all-zero hidden units and with its scale bytes as
  small palettes. The RAM arena holds these records, so more experts fit in the same RAM and a miss reads fewer
  bytes; the CPU kernel evaluates them directly, with the same bits as the full records
  ([why](docs/HOW-IT-WORKS.md#compact-expert-records)). Used with the AVX-512 kernel, at least 3 CPU expert threads
  and `--rank-sum on`; a missing or refused file leaves the arena as in 1.0.1, in one line. Every record read is
  checked for structure; `--expfile2-verify` also checks its checksum, `--expfile2-spot N` sets the records checked
  at start-up. A read that fails falls back to the first file, then to the checkpoint. `--expfile v1` gives the
  1.0.1 arena exactly. Format: [EXPFILE.md](docs/EXPFILE.md#9-the-second-file-dataexperts2ncx-compact-records).
- **Doorbell with queue-ahead** (`--bell on|off`, default on). In a layer with CPU experts, the GPU work up to the
  next layer's shared expert is queued before the CPU experts finish, behind a gate kernel that the host opens with
  one store; the GPU no longer waits for a new submission. A gate waits at most `--bell-limit-us` (default 4000);
  then the queued work does nothing and is queued again, so a late CPU never changes a result
  ([details](docs/HOW-IT-WORKS.md#the-doorbell-with-queue-ahead)). Measurement options: `--bell-sleep-ns`,
  `--bell-submit one|two`, `--bell-blocks all|nomiss|miss`.
- **Two-pass output head** (`--head2 on|off`, default on with `--pack12 on`). The head is stored as two
  complementary planes in the same VRAM; a coarse pass over the first plane, with a proven error bound, selects every
  row the sampler can keep, and only those are computed exactly. Same candidates, same logits for the rows it
  returns, same tokens; commands that need whole rows run the full pass. `--head2-verify` checks every step against
  the full pass ([details](docs/HOW-IT-WORKS.md#the-two-pass-output-head)).
- **Dense feed-forward layers and shared experts in one launch each** (`--ffn1 on|off`, default on). The second
  matrix is stored by columns (same bytes) and the columns of hidden units that are exactly zero are not read;
  bit-identical results ([details](docs/HOW-IT-WORKS.md#dense-feed-forward-layers-in-one-launch)).
- **The engine's own kernel cache** (`--kernel-cache auto|driver|DIR`, default `auto`; environment variable
  `NC_KERNEL_CACHE`). The compiled GPU kernels are kept in `kernel-cache\` next to `nc.exe` (else
  `ChonkStream\kernel-cache` in the local application-data folder of the Windows account, at most 512 MB) instead of the driver's folder shared by every CUDA
  program, and their compile no longer depends on the folder `nc.exe` is started from (the run-time compiler now
  always runs from one fixed folder, so its cache entries are the same for every start). In 1.0.1 every first start
  from a new folder compiled the kernels again (6 to 7 s more on its first long prompt); in 1.1.0 they are compiled
  once after installation or an update (about 3 s more at start-up and about 8.6 s more on the first 4,113-token
  prompt, measured at `--ram-gb 17`; a later start from another folder compiles nothing) ([details](docs/HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)).
- **Graded ingestion reader** (`--ingest-budget graded|fixed`, default graded). When the RAM available does not
  leave `--ingest-keep-gb` next to the default SSD reader of the layer-major pass, three smaller readers are tried
  before the prompt is fed token by token (about ten times slower). Same results; the run report records the reader
  used (`ingest.io_*`) ([details](docs/HOW-IT-WORKS.md#the-graded-ingestion-reader)).
- **Heat weighting after ingestion** (`--ingest-heat legacy|exact|mix`, default legacy; `--ingest-heat-alpha X`,
  default 0.75, mix only; `--heat-snapshot FILE`, a diagnostic). How the routing of a prompt ingested by the pass
  counts in the expert placement for the generation after it. The default is 1.0.1's rule; the generated tokens do
  not depend on the choice.
- **Early start of the CPU experts** (`--early-cpu on|off`, default on): in a layer with experts in RAM, the CPU
  threads start on them right after the routing, before the GPU experts are queued; identical results (no separate speed figure is published: the
  generation figures above include it).
  **Early flush** (`--early-flush on|off`, default off, superseded by the doorbell) is kept for comparison.
  `--gap-probe on|off` measures the GPU idle time around the kernels after the CPU experts.
- **`nc abbench`**: paired timing of several option sets on one loaded engine. The state of the tiers is saved after
  a warm-up and restored before every run, so each run replays the same conversation from the same state; runs
  disturbed by other processes are left out ([USAGE.md](docs/USAGE.md#other-commands)).
- The run report adds `effective.compact_arena`, `effective.expfile2_in_use`, `effective.kernel_cache_dir`, the two-pass head's state
  and the ingestion reader; `status` is `degraded` when a second expert file was found but is not in use.
- **`xf_expfile2.exe`** (`& .\build.ps1 xf_expfile2`; commands `build`, `verify`, `info`, `open`, `selftest`, `bench`,
  `sizes`, `poke`): builds, checks and describes the second expert file. `build` is resumable and works for a limited
  time per run (exit code 3: run it again). `verify` checks every record against the first file; on a processor
  without AVX-512 (or with `NC_CPU_KERNEL=avx2`) it skips only the comparison of the two fast CPU kernels, says so in
  one line and runs every other check. `selftest` needs no AVX-512 and no model ([EXPFILE.md](docs/EXPFILE.md#94-tool-xf_expfile2exe--buildps1-xf_expfile2)).
- **Tests.** New test programs `t_compact`, `t_cxadv`, `t_cxtier` (compact records), `t_belladv` (doorbell),
  `t_earlyadv` (early start of the CPU experts), `t_ffn1`, `t_ffn1adv` (single-launch feed-forward layers), `t_head2`,
  `t_h2adv` (two-pass output head), `t_ingadv` (heat weighting and graded reader), `t_tsnap`, `t_abadv` (the state
  snapshot behind `nc abbench`); `t_avx2` also covers the start / join of the CPU experts. `build.ps1 check` now also
  runs `t_avx2`, `t_compact --no-real`, `t_ffn1` and `t_head2` ([CORRECTNESS.md](docs/CORRECTNESS.md#test-programs)).

### CPU support

- **AVX2 fallback kernel and dynamic CPU dispatch.** A single `x86-64-v3` binary (the new default for `NC_MARCH`) now
  starts on any x86-64-v3 processor (AVX2, FMA, BMI2) and selects either the AVX-512 kernel (when CPUID and XCR0 report
  AVX-512 F, BW, VL, VBMI and VNNI) or a bit-exact AVX2 fallback kernel at start-up (`NC_CPU_KERNEL=avx2` forces the
  AVX2 path for testing and benchmarking). Measured on the development machine with the 1.0.1 engine (paired runs of
  the four reference conversations, identical generated ids): the default build is within the noise (-0.06 % at a
  17 GiB arena over 12 pairs, -0.06 % at 21 GiB over 8 pairs); with the AVX2 kernel forced, generation is 0.1 %
  (17 GiB) and 0.4 % (21 GiB) slower, the kernel alone about 1.9 times slower on one thread and 5 to 27 % slower on
  7 threads. No processor without AVX-512 has been tried. With the AVX2 kernel the RAM arena holds full records (the
  compact records need the AVX-512 kernel).
- **Separate AVX-512 translation units (`*_avx512.cpp`) and AVX2 units (`*_avx2.cpp`)** for the CPU expert kernel,
  record converter, `direct.cpp` and `sampler.cpp`. Setting `$env:NC_MARCH = 'znver5'` (or `'native'`) keeps the
  all-AVX-512 reference build unchanged.
- **Updated start-up check (`src/common/cpucheck.cpp`) and `doctor.ps1`** for x86-64-v3 baseline requirements and
  clearer diagnostics distinguishing unsupported CPUs from rebuildable target mismatches. The x86-64-v3 sets are
  required by every build, whatever `NC_MARCH` says (the AVX2 units are always compiled for them).
- **AVX2 test suite (`tests/t_avx2.cpp`) and kernel throughput benchmark (`tools/bench_kernel.cpp`)**: verifies
  bit-for-bit identity against `canon::eval_canonical` (and against AVX-512 when available) on synthetic Nano experts
  and adversarial inputs, tests `NC_CPU_KERNEL=avx2`, and measures experts/s at 1 and 7 threads.

### Installation and release

- **Single-command installer (`install.ps1`).** Chains hardware checks, resumable Hugging Face model download with
  pinned SHA-256 verification (revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`), NVIDIA NVRTC DLL extraction,
  optional engine build, optional resumable expert-file creation, and launching the chat page. Resumes cleanly where
  it stopped, prints every external URL/size/SHA-256 upfront, asks for confirmation before downloading anything, and
  supports `-DryRun` to inspect the full plan without downloading or writing anything.
- **The second expert file in the installer.** After the first expert file, `install.ps1` builds and verifies
  `data\experts2.ncx` (46.5 GB more, resumable); it skips it on a processor without AVX-512, where the engine does not
  use compact records. `-SkipExpertFile2` skips it (remembered; a later `-ExpertFile2` asks for it again),
  `-ExpertFile2 PATH` places it elsewhere, and `start.bat -ExpertFile2 PATH` passes it to the engine. `start.ps1`
  passes `--expfile2 auto` when it gives the engine the first file by its path, so an installed second file is used.
  Disk: about 225 GB free to start on one drive, about 160 GB used afterwards ([INSTALL.md](docs/INSTALL.md#what-you-need)).
- **No Python required for end users (`tools\get_nvrtc.ps1`).** Downloads NVIDIA's `nvidia-cuda-nvrtc-cu12==12.9.86`
  wheel directly in Windows PowerShell 5.1, verifies its pinned SHA-256, and extracts `nvrtc64_120_0.dll` and
  `nvrtc-builtins64_129.dll` via .NET `System.IO.Compression`. `tools\setup_toolchain.ps1` also verifies the pinned
  SHA-256 of `llvm-mingw-20261215-ucrt-x86_64.zip` and adds `-NoPython`.
- **Prebuilt Windows x64 release workflow (`.github/workflows/release.yml`).** Builds `dist\nc.exe`,
  `dist\xf_expfile.exe` and `dist\xf_expfile2.exe` for the default `x86-64-v3` target with `llvm-mingw`, so the
  prebuilt engine uses the runtime AVX-512 / AVX2 dispatch above (the workflow stops if `src\common\cpudispatch.cpp`
  is missing), runs CPU-only checks, and packages the release ZIP with all required third-party static-runtime
  notices (`LICENSE`, `NOTICE`, MinGW-w64 runtime, winpthreads, LLVM) while strictly excluding proprietary NVIDIA
  NVRTC DLLs and model weights.

### Documentation

- `docs/INSTALL.md` and `README.md` rewritten around the single-command installer; the manual six-step installation
  path remains available in full in the appendix of `docs/INSTALL.md`.
- `docs/HOW-IT-WORKS.md` explains each new mechanism; `docs/EXPFILE.md` describes the second file; every figure is
  labelled with the version that measured it, and the 1.0.1 figures are kept beside the 1.1.0 ones.

## 1.0.1

- **The fast ingestion pass now runs at default settings.** In 1.0 the layer-major pass required 2.5 GB of RAM to
  stay available after the host memory it plans (0.7 to 0.9 GB). The default RAM arena (available RAM minus
  `--reserve-gb`, 3 GiB) leaves about 3 GB available on a quiet 32 GB machine, so at default settings every prompt of
  150 tokens or more was fed token by token, about ten times slower (a 64K prompt: about 17 minutes instead of 52 s).
  The margin is now 1.5 GB. `--reserve-gb` stays 3, so generation speed at default settings does not change.
- **`--ingest-keep-gb X`**: the RAM, in GB, that must stay available while the pass runs (default 1.5, at least 0.5).
  Recorded as `config.ingest_keep_gb` in the run report.
- **A refused pass is visible.** When the pass is refused for lack of RAM, the engine prints one line starting with
  `warning:` that names the remedy (a smaller `--ram-gb`, closing programs, or a lower `--ingest-keep-gb`), also with
  `--quiet`. The server adds `ingest` (`pass`, `token_steps` or `not_run`) and, when refused, `ingest_note` to each
  answer's `usage.engine`.
- **Benchmark suite** (`bench\run_bench.ps1`): `-RamMarginGb X`, the RAM that must be free beyond the arena before a
  run (default 4.5, as before; at least 1.5), and `-EngineArgs '...'`, extra engine options added to every run. Both
  are recorded in `env.json` (`ram_margin_gb`, `engine_args`). `-RamGb default` measures the engine's own arena (no
  `--ram-gb`).
- **`start.ps1 -EngineArgs '...'`**: further engine options passed through, for example `'--vram-reserve-mb 256'`.
- **Charts** (`bench\plot.py`): a memory chart can hold several series (for example two VRAM reserves), with a
  legend and one marker shape per series; optional label placement, decimals and axis start.
- **Reference measurements at the maximum memory configuration** (`--ram-gb 21 --vram-reserve-mb 256`) and at
  default settings, replacing the 17 GiB arena of the first measurement run as the main setting of the documents.

## 1.0

First release.
