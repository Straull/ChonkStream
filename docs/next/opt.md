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
