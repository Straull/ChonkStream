# Changes

## Unreleased (UI redesign, workspace & Pixtral vision)

- **Native Pixtral vision encoder on GPU** (`src/vision/vision.*`, `src/vision/img_decode.*`): encodes images on CUDA
  using the checkpoint's 3.34 GB Pixtral ViT + `PatchMerger` + `VisionLanguageAdapter` weights by borrowing temporary
  VRAM from the expert slab (`Engine::borrow_vram_begin` / `borrow_vram_end`) and streaming one ViT layer at a time
  (zero permanent VRAM or RAM overhead for text-only conversations). Decodes PNG/JPEG/BMP/GIF/WebP/TIFF without third-party
  dependencies via Windows Imaging Component (isolated behind `#ifdef _WIN32`).
- **Multimodal ingestion & OpenAI `image_url` API**: `Engine::ingest`, `prefill::Request` and `Engine::step_embed`
  accept precomputed `[dim]` fp32 patch vectors at `[IMG]` token positions alongside `[IMG_BREAK]` / `[IMG_END]`.
  `POST /v1/chat/completions` accepts OpenAI `{"type":"image_url","image_url":{"url":"data:image/...;base64,..."}}`
  parts when the loaded model includes vision weights, with an in-memory LRU image embedding cache and multimodal-safe
  prefix caching.
- **Local on-disk workspace API** (`src/server/store.*`, `--workspace-dir DIR|off`, default `data\workspace`):
  `/api/projects`, `/api/conversations` and `/api/files` with atomic writes, strict ID validation and Bearer key support.
- **Refreshed minimalist chat UI** (`web/chat.html`): collapsible sidebar with conversation manager (search, rename,
  delete, export MD/JSON), project manager (shared system instructions and shared project files), file & image attachments
  via picker, drag-and-drop or clipboard paste (`Ctrl+V`), image lightbox, and live engine telemetry.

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
