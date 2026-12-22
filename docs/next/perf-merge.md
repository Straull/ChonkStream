# The exact optimisations together: merge notes and measurements

This branch holds the draft head (`head.md`), the placement and processor work (`opt.md`) and the ingestion work
(`ingest.md`) in one build. Every part keeps the generated tokens of 1.1.0.

## Merges, in order

1. `lane/opt` up to a7dd78b, on top of the draft head and dev/1.2 at 51b8023.
2. `lane/ingest` up to a27d6c1.

### Conflicts in the text (both in `src/main.cpp`, `parse_args`, the list of options that take a value)

| Merge | Conflict | Solution |
|---|---|---|
| lane/opt | the end of the list: options of 1.2 against the speed options | both kept, the speed options in a group of their own |
| lane/ingest | the line of `--ingest-source`, next to the one with `--draft-head` | `ingest-park` and `ingest-long-reserve-mb` added, `draft-head` and `draft-fault` kept |

The next stages will probably meet in the same list: keep every name of both sides.

### Places git merged by itself, read and judged

- **Two heat counters.** `Tiers::set_heat` takes the heat and the use of this conversation; `TierProvider::ingest_end`
  fills both. `lane/ingest` does not call `set_heat`, so nothing was missing. A new caller must pass both arrays: with one,
  the use takes the values of the heat.
- **RAM slots lent to a pass (`borrow_ram`, `return_ram`, `refill_ram`)** assumed slots of one size. With `--ram-classes`
  the slots have several: the loan now counts slots by their real ends, and the refill takes a free slot the record fits;
  an expert without one stays on the SSD. With one size (the default) the same slots are chosen as before. `--ram-classes`
  with a parked pass was not run.
- **Eviction by use against the lent slots.** The experts that come back keep their use counter, so they are not the first
  to leave. Experts that only fill a gap are chosen by heat and may have no use yet: they leave first.
- **Promotion stream against the loan and the slab.** `ingest_begin` drains the promotions, `borrow_ram` and `refill_ram`
  die when one is outstanding, and `shrink_vram` waits for a copy on its way.
- **Promotion tail against the draft head.** The promotion work starts after the last MoE block; the draft head only queues
  work after it and reads no expert slot. A return to a checkpoint repeats whole steps: they route again and count again
  in the heat, which changes placement only.
- **Pieces of the certified pass** are queued in front of a gate that waits for an SSD read. Fewer misses leave fewer such
  gates; the rest of the pass then runs at the end of a window.
- **`--ingest-heat auto`** is unchanged: the hooks of the ingestion lane run around it, not inside it.

## Checks (one run each)

- Full build. `t_head2`, `t_attnb --tiny`, `t_ingest`, `t_cxtier --part seq`, `t_tier --no-perf`, `t_server`: pass.
- `t_engine`: 245 of 246 checks passed. The one that failed is a negative control of the doorbell test (a doorbell rung too early
  must change the logits, and did not in this run); it depends on timing and has failed once in the same way on 1.1.0.
  `t_engine --bell-only`, run again, passes 28 of 28.
- Logits of rows 480 to 599 of a 600-token text: byte-identical to 1.1.0 with `--pack12 on`, `--pack12 off` and
  `--ingest pass`.
- Default options, 500 tokens: `127858a998403ae7`, `18987368ad747b4e`, `807ddd7f8bb1604a`, `0039b0ee6327c38d`, as 1.1.0.
- 256 sampled tokens after prompts of 4K, 16K and 64K: the same ids as 1.1.0.

## Speed against the 1.1.0 binary

`--ram-gb 17`, the default VRAM reserve of 1,024 MB, separate processes, order old, new, new, old. Not measured at 21 GiB:
24.5 GiB of RAM must be available for it and at most 23.3 were.

| 500 tokens | 1.1.0, ms per token | now | difference | tokens/s |
|---|---:|---:|---:|---:|
| code | 15.25, 15.31 | 13.49, 13.58 | -1.74 | 65.5 -> 73.9 |
| French | 14.44, 14.31 | 13.24, 13.20 | -1.16 | 69.6 -> 75.7 |
| story | 12.33, 12.33 | 11.16, 11.06 | -1.22 | 81.1 -> 90.0 |
| math | 14.25, 14.05 | 12.81, 12.83 | -1.33 | 70.7 -> 78.0 |
| mean | 14.03 | 12.67 | -1.36 | 71.7 -> 79.4 |

Other programs used 13 and 4 seconds of processor time during the two old runs of the code text, 2 during the new ones,
and 13 seconds during the first old run of the math text, 6 and 4 during the new ones. French and story were quiet on both
sides (1 to 2 seconds): their -1.2 ms is the safer figure. The gains measured one by one add up to 1.46 ms (0.14 promotion
stream and tail, 0.36 margin, 0.25 eviction and host work, 0.71 draft head), so 80 to 93 % of them survive together.

| Prompt | time to first token, 1.1.0 | now | generation after it, tokens/s |
|---|---:|---:|---:|
| 4,113 tokens | 7.33 s | 7.36 s | 65.1 -> 69.7 |
| 16,394 tokens | 13.70 s | 13.17 s | 63.8 -> 68.7 |
| 65,536-token text | 52.13 s | 49.75 s | 60.2 -> 67.6 |

One pair each, kernels already compiled. The first use of a prompt length after an update compiles its kernels once.
