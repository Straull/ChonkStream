# Changes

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
