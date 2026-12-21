# Optimisation lane: notes for the documents

One section per change. Each says what it does, why it is exact, what was measured and whether it is the default.

## Kernel probe (measurement only, stage 1)

What: with the environment variable `NC_KPROBE=1` set when the engine starts, every GPU kernel launch is bracketed by
two timing events on its stream. At exit the engine prints to stderr one line per kernel entry point (lines start with
`kprobe:`): calls, total and mean GPU time, the longest call, the bytes of weights the kernel reads per call (matrix-vector
products, the single-launch feed-forward layers and the GPU experts; 0 where not counted) and the resulting bandwidth.

Exact how: the probe only records events around launches that happen anyway; no kernel, argument or stream order changes.
Without the variable nothing is recorded. Checked once on the real model: the generated ids of a 500-token reference run
are unchanged (hash `127858a998403ae7`), and a 200-token run with the probe on gives the same first 200 ids.

Cost: the host side is slower while it is on (about 2.5 ms more per token: 57.9 against 67.6 tokens/s at 17 GiB), and
each kernel's time includes a few microseconds of launch overhead (the shortest kernels show 3.8 us). Use it to compare
kernels with each other and with the memory bandwidth, not to time a whole token. With `--bell on` (the default) the
gate kernels include the time they wait for the CPU; run it with `--bell off`.

Use:

```powershell
$env:NC_KPROBE = '1'; nc run --prompt-file question.txt --max-tokens 200 --bell off 2> probe.txt; Remove-Item Env:NC_KPROBE
```

Default: off (a measurement switch, no command-line option).

## Stage 1 measurements (no behaviour change)

These numbers decide which of the planned optimisations are built. All on the official checkpoint and expert files,
17 GiB arena unless stated.

- Cost of one SSD miss: 0.89 ms per miss at 21 GiB and 0.74 ms at 17 GiB (per-token time against misses per token,
  over earlier benchmark runs whose arenas differ by one or five GiB). The engine's own counters: a read takes 0.79 to
  0.94 ms, of which 0.50 to 0.57 ms is waited for.
- GPU chain before the routing (kernel probe): the packed matrix-vector products reach 624 GB/s, the shared-expert
  feed-forward 585 GB/s, the GPU experts 447 to 480 GB/s, the dense feed-forward layers 863 GB/s and the output head's
  coarse pass 843 GB/s. Summed over the chain, the kernels take 1.9 to 3.2 ms per token more than their bytes need at
  850 GB/s; about 0.66 ms of it is in one-block residual and norm kernels.
- Ingestion of a 4,096-token prompt: 6.53 to 6.56 s at 21 GiB, of which the GPU waits 2.2 s for SSD reads; 7.39 s at
  17 GiB (3.0 s waiting). Shrinking the expert slab before the pass and refilling it after take 0.32 s each, both
  before the first token. At 16K and 64K the reads are hidden.
- Expert records: the 4-bit codes carry 3.89 bits each (11.66 bits per group of three), so lossless entropy coding
  would save under 3 %. The output head is already stored packed.

## Stage 2: SSD reads and expert placement

All numbers: official checkpoint and expert files, `--ram-gb 17`, 1,024 MB VRAM reserve, 500 generated tokens, paired
runs of `nc abbench` on one loaded engine unless stated. "Clean" pairs are those abbench did not mark as disturbed by
other programs. A negative difference is faster. None of these options changes a token: every configuration below gave the
reference ids of its conversation (`127858a998403ae7`, `18987368ad747b4e`, `807ddd7f8bb1604a`, `0039b0ee6327c38d`), and
with the final defaults the teacher-forced logits (rows 480 to 599 of a 600-token text) are byte-identical to the previous
build. They decide where an expert is held and when its bytes are read, never what is computed.

| Option | Difference, ms per token | Pairs | Default |
|---|---|---|---|
| `--promote-margin 10` (was 3) | median -0.36 (-0.45 to -0.07) | 9 clean, all negative; 10 of 15 disturbed ones | **on (10)** |
| `--promote-stream on --promote-tail on` | mean -0.14 (-0.36 to -0.05) | 5 clean, all negative; 13 of 15 disturbed ones | **on** |
| `--ingest-heat auto` (was legacy) | after 64K: +2.2 tokens/s; after 16K: +0.9 | 2 and 2, separate runs, 3 of 4 faster | **auto** |
| `--emb-cache 5120` | about -0.03 | 10 clean, 7 negative | 0 (off) |
| `--ram-classes 3` | under 0.05 (see below) | separate processes | 1 (off) |
| `--lookahead-wrap on` | -0.03 | 8 clean, 5 negative | off |
| `--lookahead-split on` | +0.08 | 4 disturbed, all positive | off |
| lookahead always on, split, one more block ahead, 16 experts | +2.2 | 3 clean, all positive | off |
| `--pf-prio low` | +4.2 | 3 clean, all positive | normal |
| `--miss-io ring` | -0.01 | 4 clean, 2 negative | port |
| `--demote ram` | +0.21 (margin 3) | 3 pairs | off |

### Stricter promotions: `--promote-margin 10`

An expert moves from RAM to VRAM when its heat exceeds 1.5 times that of the coldest VRAM expert plus a margin. With the
old margin of 3 many promotions swapped experts of nearly equal use, and the expert pushed out of VRAM returns to the SSD:
some of those swaps came back as misses. With 10, misses per token fall (3.33 to 2.98, 5.36 to 5.10, 5.35 to 5.31, 4.83 to
4.70 on the four conversations), and so does the wait for the router. After a 64K prompt it is not slower: 62.9 and 63.6
tokens/s against 54.7 and 63.1 with 3 (257 tokens, order 3, 10, 10, 3), although fewer requests hit the VRAM (55 against
58 %). Not measured: a conversation that changes subject half-way. `--promote-margin 3` restores the previous behaviour.

### Promotions off the critical path: `--promote-stream`, `--promote-tail`

Before, a promotion was prepared at the end of the token and its copy went on the engine's main GPU stream, in front of the
first kernels of the next token. Now the preparation runs while the GPU computes the output head (tail) and the copy goes on
a stream of its own (stream). The expert stays a RAM resident until the host has seen the copy finish, and only then moves
to its VRAM slot, so no kernel can read a slot that is still being written.

### Heat after a long prompt: `--ingest-heat auto`

`auto` uses the `mix` weighting (`--ingest-heat-alpha`, 0.75) after prompts of at least `--ingest-heat-tokens` tokens
(default 16,384) and `legacy` after shorter ones; with a RAM arena below 19 GiB it uses `mix` after every prompt, because
there `mix` was faster after 4K prompts too. Measured at 17 GiB, 257 tokens after the prompt, order legacy, auto, auto,
legacy: 16K: 66.2 and 65.0 against 65.9 and 67.1 tokens/s, VRAM hits 60 to 63 %; 64K: 58.4 and 57.2 against 62.0 and 58.0
tokens/s, VRAM hits 50 to 58 %, misses 2.57 to 2.29 %.

### What makes the slowest tokens slow

`nc abbench` now prints, per run, an `abbench p99` line on stderr that compares the slowest 1 % of tokens with all of them.
The slowest tokens (20 to 35 ms) have 18 to 34 SSD misses against 3 to 5 on average and wait 9 to 18 ms for reads. They have
the same two promotions as any other token, which cost 0.04 ms of host time. The tail is bursts of misses, not promotions.

### Options kept, off

- `--emb-cache N`: the embedding rows of the first N token ids and of up to N others stay in RAM, instead of one 6 KB file
  read at the start of each token. The runs above had every row in the Windows file cache already; a row read for the
  first time costs more, so a new text may gain more than this shows. 5,120 rows take 31 MB.
- `--ram-classes N`: the compact RAM arena gets slots of N sizes instead of one size for the largest record. 3 sizes hold 60
  more experts in the same bytes (5,758 against 5,698) and save 0.06 to 0.12 misses per token. Between processes the time
  moved by -0.1 ms in one series and by less than 0.05 ms in the second.
- `--lookahead-wrap on`: the last MoE block predicts the first MoE block of the next token, so its speculative reads run
  during the output head. Misses do not change.
- `--lookahead-split on`: the router output is read back before the prediction is computed. `--lookahead-skip 1`: predict
  one block further ahead. Forcing the lookahead on with 16 experts and 4 reads in flight lowers the
  misses (3.3 to 1.5 and 4.8 to 3.0 per token), but the extra reads delay the needed ones: +1.1 to +2.9 ms per token.
- `--pf-prio low`: speculative reads carry the Windows low I/O priority hint. This is much slower, because an expert
  that turns out to be needed is then waited for at low priority: the slowest 1 % of tokens go from 26-30 to 81-100 ms.
- `--miss-io ring`: needed reads go through a Windows 11 I/O ring. With the arena registered as ring buffers, tokens took
  23 to 39 ms, so it is not registered; without that, the ring is as fast as the completion port and no faster.
