# Figures and statements to fill in on the final 1.2.0 build

The documents hold `@@NAME@@` where a figure of the final build belongs. Four measurements give all of them. Nothing is
published while one is left: `git grep '@@'` must find none outside this file. Then delete this file.

## Measurements

All with the release build, both expert files, the machine otherwise idle, one run at a time. Runs A to C start from the
learnt statistics that the 1.1.0 runs used (`usage_warm.bin`). Run the engine once before, so that no run compiles kernels.

**A. Generation at the maximum configuration** (12 runs, about 10 minutes)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 21 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -Scenarios gen `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\120-max
```

**B. Generation at default settings** (12 runs): the same with `-RamGb default`, without `-EngineArgs` and `-RamMarginGb`,
`-OutDir bench\results\120-default`.

**C. Long prompts at the maximum configuration** (3 runs): as A with `-Scenarios shapes`, `-OutDir bench\results\120-shapes`.

**D. A prompt of a million tokens** (one run, about 25 minutes): the 1,045,097 token ids of the window test, in four parts
of about 261,000 with a session in between, at the maximum configuration; then the answer, greedy.

```powershell
dist\nc.exe run --ctx 1048576 --ram-gb 21 --vram-reserve-mb 256 --ids-file part1.ids --max-tokens 0 --save-session a.ses --json d1.json
dist\nc.exe run --ctx 1048576 --ram-gb 21 --vram-reserve-mb 256 --load-session a.ses --ids-file part2.ids --max-tokens 0 --save-session b.ses --json d2.json
# part 3 the same; part 4 with --max-tokens 400 --temp 0
```

## Placeholders

| Placeholder | Value | From | Files |
|---|---|---|---|
| `@@GEN_MAX@@`, `@@GEN_DEF@@` | median tokens/s, number only | A, B | README, CHANGELOG, USAGE, PERFORMANCE |
| `@@GEN_MAX_RANGE@@`, `@@GEN_DEF_RANGE@@` | min to max; add the number of runs when some were left out | A, B | README |
| `@@TTFT_MAX@@`, `@@TTFT_DEF@@` | median (min to max) s | A, B | README |
| `@@HITS_MAX@@`, `@@HITS_DEF@@` | lookups without a demand read, with the sign % | A, B | README |
| `@@MISS_MAX@@`, `@@MISS_DEF@@` | SSD misses per token, number only | A, B | README |
| `@@HELD_MAX@@`, `@@SPLIT_MAX@@` | experts in VRAM and RAM together; shares served from VRAM and from RAM, in words | A | README |
| `@@GEN_TABLE@@` | the per-prompt table, with the columns of the 1.1.0 table below it, the median time between tokens left out | A, B (`summary.md`) | PERFORMANCE |
| `@@INGEST_4K@@`, `@@INGEST_16K@@`, `@@INGEST_64K@@` | time to first token, with the unit s | C | README, PERFORMANCE |
| `@@INGEST_1M@@` | sum of the four ingestion times, in minutes, with the unit | D | README, CHANGELOG, PERFORMANCE |
| `@@GEN_1M@@` | speed of the answer, with the unit tokens/s and the number of tokens | D | README, PERFORMANCE |
| `@@BENCH_DATE@@` | date of the runs | | README, PERFORMANCE |

When `@@GEN_MAX@@` is rounded in the headline of the README, round it there only.

## Statements to confirm on the final build

These are written as facts, because each change was checked on its own build. The build that holds all of them must
confirm them:

1. **The tokens are those of 1.1.0**: the four 500-token reference conversations give `127858a998403ae7`, `18987368ad747b4e`,
   `807ddd7f8bb1604a` and `0039b0ee6327c38d` (README, CHANGELOG, CORRECTNESS). **Confirmed** at 17 GiB, code also with the
   AVX2 kernels; logits byte-identical to 1.1.0 (packing on, off, ingestion pass); 256 tokens after 4K, 16K and 64K prompts
   the same.
2. **The options**: `nc help` of the final build lists no option that `docs/USAGE.md` does not describe (the CI checks it), and
   the defaults named in USAGE and CHANGELOG are still those of the help text. **Confirmed** for the options (0 of 198 missing).
3. **Fewer experts in VRAM** (USAGE, "Using all the memory"; HOW-IT-WORKS, "The draft head"): the load log gives the number of
   slots; the documents say about 32 fewer than 2,784 and 2,528. **Confirmed** at the default reserve (2,496).
4. **Free VRAM with the 256 MB reserve**: no display or driver event in A, C and D, with the draft head and the read-ahead on
   (USAGE, "Using all the memory").
5. **The release ZIP** holds what INSTALL names: `nc-sandbox.exe`, `update.ps1`, `uninstall.ps1`, the scripts of `tools\`, the
   documents, `python\`. `nc_tray.exe` is not in the ZIP; the documents say to build it.
6. The date and the title of the entry in `CHANGELOG.md`.
