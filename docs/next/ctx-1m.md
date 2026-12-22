# Context windows up to 1,048,576 tokens: measured on the real model

The engine reads prompts of up to 1,048,576 tokens (1M) with `--ctx 1048576` and answers questions about every part of
them. This note gives the measurements of one run per window size: 262,144 (the default window, as a control),
524,288, 786,432 and 1,048,576 tokens. Every step fits on the reference machine (RTX 5070 Ti 16 GB, 32 GB of RAM) at
`--ram-gb 17`, and every step recalled all five planted facts. The default window stays 262,144 tokens. With default
options the generated tokens are the same as 1.1.0.

## How it was measured

* **Prompt.** Distinct local text: the source, test, tool, benchmark and documentation files of the project, each file
  once (identical files dropped, generated tables and files over 300 KB left out), in a fixed order, each with a header
  line naming the file. The text is never repeated to reach the length. Five invented sentences were planted between
  files near the start, at 25 %, 50 %, 75 % and at the very end. Each has a unique code word and a number, for
  example "the warehouse keeper whose code word is AMBERFINCH counted exactly 4817 copper lanterns". Every step used
  its own five code words. The prompt ends with one question that names the five code words and asks for the five
  numbers. The prompt is tokenized with `--effort low`, and the window is filled to about 99 %. That leaves room for
  the answer.
* **Ingestion.** The ids were split into equal parts of about 260,000 tokens. Each part was fed by its own process
  through the layer-major pass, with a session file in between (`--max-tokens 0 --save-session`, then
  `--load-session` in the next process). This is how the 256K measurement of the performance document was made. The
  last process generated the answer greedily (`--temp 0`, at most 400 tokens).
* **Settings.** The official checkpoint and expert files, `--ram-gb 17`, the default VRAM reserve (1024 MB), FP8
  caches (the default), and a private copy of the learnt usage statistics shared by the parts of one step. One run per
  step. The ingestion time is the sum of the engine's own prefill times of the parts. The model load of each process
  (about 15 s) and the session save and load are left out.

## Results

| window (`--ctx`) | prompt tokens | processes | ingestion | rate | segment size per part | generation after it |
|---|---:|---:|---:|---:|---|---:|
| 262,144 | 260,314 | 2 | 237.6 s | 1,096 tok/s | 65,079 / 65,079 | 41.6 tok/s |
| 524,288 | 521,457 | 2 | 539.9 s (9.0 min) | 966 tok/s | 65,182 / 65,183 | 29.4 tok/s |
| 786,432 | 777,776 | 3 | 922.6 s (15.4 min) | 843 tok/s | 64,814 / 64,815 / 32,407 | 25.1 tok/s |
| 1,048,576 | 1,045,097 | 4 | 1,596.0 s (26.6 min) | 655 tok/s | 65,318 / 32,659 / 16,329 / 4,082 | 22.2 tok/s |

Ingestion rate of each process (each about 260,000 tokens; it falls as the context behind it grows):

| window | part 1 | part 2 | part 3 | part 4 |
|---|---:|---:|---:|---:|
| 262,144 | 1,151 | 1,046 | | |
| 524,288 | 1,155 | 830 | | |
| 786,432 | 1,163 | 875 | 643 | |
| 1,048,576 | 1,166 | 869 | 676 | 382 |

The generation speeds are those of the short answers (44 to 127 tokens), measured right after the ingestion.

Memory at the end of each step:

| window | attention caches (VRAM) | expert slab left in VRAM (of 2,528 slots at load) | experts in RAM | lowest RAM available | session file |
|---|---:|---:|---:|---:|---:|
| 262,144 | 1,312 MB | 2,144 slots (7.17 GB) | 5,698 | 5.31 GiB | 1.38 GB |
| 524,288 | 2,592 MB | 1,760 slots (5.88 GB) | 5,698 | 4.85 GiB | 2.74 GB |
| 786,432 | 3,904 MB | 1,344 slots (4.49 GB) | 5,698 | 4.38 GiB | 4.07 GB |
| 1,048,576 | 5,184 MB | 928 slots (3.10 GB) | 5,698 | 3.78 GiB | 5.45 GB |

"Lowest RAM available" is the lowest value of the whole machine's available RAM, sampled every second during each
process. The engine kept at least 1.1 GB of VRAM free in every step.

## Recall

| window | near the start | 25 % | 50 % | 75 % | near the end |
|---|---|---|---|---|---|
| 262,144 | right (token 2,268) | right (65,509) | right (122,578) | right (193,600) | right (260,205) |
| 524,288 | right (5,548) | right (136,435) | right (271,835) | right (404,983) | right (521,342) |
| 786,432 | right (7,101) | right (195,132) | right (404,950) | right (594,769) | right (777,662) |
| 1,048,576 | right (10,692) | right (271,800) | right (516,067) | right (771,676) | right (1,044,985) |

All 20 answers were exact. The token position of each fact is given in brackets. At 262K and 512K the model thought
briefly (it listed the notes) before answering. At 786K and 1M it answered directly. The answer was the five lines
asked for, every time.

## What a user must set

```
nc tokens --prompt-file long.txt --out long_ids.txt
nc run --ctx 1048576 --ids-file long_ids.txt --max-tokens 0 --save-session long.ncs      # or --prompt-file directly
nc run --ctx 1048576 --load-session long.ncs --prompt "question" --max-tokens 500
```

* `--ctx N` on every process, including the ones that load a session. The prompt plus the answer must fit in N.
* Nothing else is needed. The VRAM for the caches is taken from the expert slab as the context grows.
* A long prompt can be fed in one process. Splitting it in parts with sessions is only a convenience: a part can be
  stopped and resumed, and each process stays short.

## What it costs

* **VRAM.** 5,184 bytes per token (FP8). At 1M that is 5.06 GiB, taken from the expert slab: only 928 expert slots
  (3.1 GB) are left of 2,528. Generation therefore reads more experts from RAM and the SSD. It drops from 41.6 tokens/s
  after 262K to 22.2 tokens/s after 1M.
* **Ingestion time.** The rate falls as the context grows, for two reasons:
  1. The attention of each new token costs more (it grows linearly with the context).
  2. The pass has less VRAM for its segment buffers. The segment size is the largest that fits after the caches for
     the whole request and the VRAM reserve are set aside. It fell from 65,536 to 32K at 786K, and to 16K and then
     4,082 tokens in the last quarter of 1M. Every segment reads every expert once, from RAM or the SSD. The last
     quarter of the 1M prompt therefore read 1.39 TB of expert records (65 segments) and waited 311 s for the SSD.
     That makes it 1.8 times slower than the third quarter.
* **A smaller VRAM reserve helps the last quarter.** The 1M step was run once more with `--vram-reserve-mb 256`
  (everything else the same). The four parts used segments of 65,318 / 65,319 / 32,659 / 16,329 tokens and took
  223.8 + 299.6 + 375.7 + 502.7 = 1,401.8 s (23.4 min, 746 tokens/s, 12 % faster). The last quarter ran at 520 instead
  of 382 tokens/s and read 434 GB instead of 1.39 TB. The answer was again 5 of 5, and generation ran at 24.5 tokens/s
  with 1,152 slots left. The cost is less VRAM headroom for the display: the engine saw at least 0.72 GB free during
  the pass and 0.36 GB at the end, against 1.1 GB with the default. The 256 MB reserve is the one the maximum
  configuration of the performance document already uses. It is a choice for a machine whose display does little
  else during the run. The default stays 1024 MB.
* **RAM.** The window does not change what the engine plans to use. The lowest available RAM fell from 5.3 to
  3.8 GiB over the steps, during the last part of 1M. The pass keeps at least 1.5 GB (`--ingest-keep-gb`).
* **Disk.** A session file takes about 5,190 bytes per token, which is 5.45 GB at 1M. It was saved in 13 s.
