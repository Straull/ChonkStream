# Changes

## Unreleased

- **AVX2 fallback kernel and dynamic CPU dispatch.** A single `x86-64-v3` binary (the new default for `NC_MARCH`) now
  starts on any x86-64-v3 processor (AVX2, FMA, BMI2) and selects either the AVX-512 kernel (when CPUID and XCR0 report
  AVX-512 F, BW, VL, VBMI and VNNI) or a bit-exact AVX2 fallback kernel at start-up (`NC_CPU_KERNEL=avx2` forces the
  AVX2 path for testing and benchmarking). Measured on the development machine against 1.0.1 (paired runs of the four
  reference conversations, identical generated ids): the default build is within the noise (-0.06 % at a 17 GiB arena
  over 12 pairs, -0.06 % at 21 GiB over 8 pairs); with the AVX2 kernel forced, generation is 0.1 % (17 GiB) and 0.4 %
  (21 GiB) slower, the kernel alone about 1.9 times slower on one thread and 5 to 27 % slower on 7 threads. No
  processor without AVX-512 has been tried.
- **Separate AVX-512 translation units (`*_avx512.cpp`) and AVX2 units (`*_avx2.cpp`)** for the CPU expert kernel,
  record converter, `direct.cpp` and `sampler.cpp`. Setting `$env:NC_MARCH = 'znver5'` (or `'native'`) keeps the
  all-AVX-512 reference build unchanged.
- **Updated start-up check (`src/common/cpucheck.cpp`) and `doctor.ps1`** for x86-64-v3 baseline requirements and
  clearer diagnostics distinguishing unsupported CPUs from rebuildable target mismatches. The x86-64-v3 sets are
  required by every build, whatever `NC_MARCH` says (the AVX2 units are always compiled for them).
- **AVX2 test suite (`tests/t_avx2.cpp`) and kernel throughput benchmark (`tools/bench_kernel.cpp`)**: verifies
  bit-for-bit identity against `canon::eval_canonical` (and against AVX-512 when available) on synthetic Nano experts
  and adversarial inputs, tests `NC_CPU_KERNEL=avx2`, and measures experts/s at 1 and 7 threads.
- **Single-command installer (`install.ps1`).** Chains hardware checks, resumable Hugging Face model download with
  pinned SHA-256 verification (revision `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`), NVIDIA NVRTC DLL extraction,
  optional engine build, optional resumable expert-file creation, and launching the chat page. Resumes cleanly where
  it stopped, prints every external URL/size/SHA-256 upfront, asks for confirmation before downloading anything, and
  supports `-DryRun` to inspect the full plan without downloading or writing anything.
- **No Python required for end users (`tools\get_nvrtc.ps1`).** Downloads NVIDIA's `nvidia-cuda-nvrtc-cu12==12.9.86`
  wheel directly in Windows PowerShell 5.1, verifies its pinned SHA-256, and extracts `nvrtc64_120_0.dll` and
  `nvrtc-builtins64_129.dll` via .NET `System.IO.Compression`. `tools\setup_toolchain.ps1` also verifies the pinned
  SHA-256 of `llvm-mingw-20261215-ucrt-x86_64.zip` and adds `-NoPython`.
- **Prebuilt Windows x64 release workflow (`.github/workflows/release.yml`).** Builds `dist\nc.exe` and
  `dist\xf_expfile.exe` for the default `x86-64-v3` target with `llvm-mingw`, so the prebuilt engine uses the runtime
  AVX-512 / AVX2 dispatch above (the workflow stops if `src\common\cpudispatch.cpp` is missing), runs CPU-only checks,
  and packages the release ZIP with
  all required third-party static-runtime notices (`LICENSE`, `NOTICE`, MinGW-w64 runtime, winpthreads, LLVM) while
  strictly excluding proprietary NVIDIA NVRTC DLLs and model weights.
- **Documentation (`docs/INSTALL.md`, `README.md`).** Rewritten around the single-command installer; the manual
  six-step installation path remains available in full in the appendix of `docs/INSTALL.md`.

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
