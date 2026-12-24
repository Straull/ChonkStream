# EXPFILE — the derived expert-record file `data/experts.ncx`

Without this file an SSD
miss reads an expert's MXFP4 tensors from the shards (817 sectors into a staging buffer, because the tensors start off a
sector boundary) and the I/O thread converts them into the CPU kernel's record layout (`CpuExperts::to_record`,
138-153 µs) before the engine can evaluate it. This file stores every routed expert ONCE, already in the record layout,
at a sector-aligned offset: a miss becomes one unbuffered read of 816 sectors straight into the RAM arena slot.
Estimated before the file existed: 0.16-0.22 ms saved per MoE block that waits for the SSD, about 1.1 ms per token at 9 misses.

**Status (19 Dec 2026): wired into the engine.** The tier manager reads every expert it needs from this file when it is in use
(`nc --expfile auto`, the default; section 8 below and `src/tier/tier.h` "EXPERT FILE"); measured in docs/DESIGN.md "SSD misses served by the derived expert file (19 Dec)".

Files: `src/expfile/expfile.{h,cpp}` (format constants + reader + `write_full`), `tools/expfile/` (the tool
`xf_expfile.exe` and a build script for it and its test), `tests/t_expfile.cpp`, this document; the file itself is `data/experts.ncx`.

**Version 1.1.0** adds a second derived file, `data/experts2.ncx`, built from this one: every expert as a smaller
compact record, read by the engine for its RAM arena. It is described in
[section 9](#9-the-second-file-dataexperts2ncx-compact-records); this file stays as it is and is still needed.

## 1. What is in the file

* Every routed expert of the checkpoint: the 28 trunk MoE ordinals AND the MTP head's block (ordinal 28,
  `mtp_layers.0`). The tier manager can serve the MTP experts (`TierOptions::n_moe = cfg.n_moe + 1`, `src/tier/tier.h`,
  `tprov.h`); the command line runs the trunk only (`to.n_moe = 0` in `src/main.cpp`), but the usage file and the
  checkpoint identity already count 29 ordinals (`n_ord_all`). 29 x 512 = 14,848 records.
* Each record is the exact output of `CpuExperts::to_record(canonical, record)` of the engine (the fast AVX-512 path,
  `ek` layout of `src/cpu/expert_kernel.h`), 3,342,336 bytes = 816 sectors of 4,096. The build tool calls that very
  function compiled from `src/` (no re-implementation); verification compares every record with a fresh
  `shard read + to_record` and, every 16th record, with the independent scalar converter `ek::convert_expert`.
  An independent check repeated the comparison on all 14,848 records with its own code (all identical).

## 2. Layout (format version 1)

All integers little-endian (the engine is x86-64 only; an `endian` marker 0x01020304 makes a big-endian reader refuse
the file instead of misreading it). Every region starts on a 4,096-byte boundary, the unit of every unbuffered read on
this volume (the tier manager already checks that 4,096 is a multiple of the logical sector size, `tier.cpp:657-662`).

| Offset | Size | Content |
|---|---|---|
| 0 | 4,096 | header sector (`struct Header`, `expfile.h`) |
| 4,096 | 32 x n_records (475,136 B for 14,848) | record table (`struct Entry` per record), sector padding zero |
| data_offset = round_up(4,096 + 32 n, 1 MiB) = 1,048,576 | n x stride | records; record i at data_offset + i x stride |

stride = record_bytes rounded up to 4,096 = 3,342,336 (no padding for Nano). File size for the full file:
1,048,576 + 14,848 x 3,342,336 = **49,628,053,504 bytes** (49.6 GB, 46.2 GiB).

### Header (sector 0)

| Off | Field | Value / rule |
|---|---|---|
| 0 | magic[8] | `NCEXPREC` |
| 8 | format_version | 1 |
| 12 | endian | 0x01020304 |
| 16 | header_bytes | 4096 |
| 20 | kind | 1 = FULL (every expert, record index = global id); 2 = PARTIAL (test subset; refused by the engine reader) |
| 24 | state | `BUIL` (0x4C495542) while building; `COMP` (0x504D4F43) written LAST |
| 28 | layout_version | RECORD LAYOUT VERSION of the builder (`expfile::RECORD_LAYOUT_VERSION`, currently 1) |
| 32 | layout_probe | XXH64 of `to_record(probe)`, probe = a fixed 3,342,336-byte pseudo-random canonical record (splitmix64, seed "NCXPROBE") |
| 40 | ident_full | checkpoint identity exactly as the tier manager computes it, content part included (see §4) |
| 48 | ident_layout | the same without the content part |
| 56 | n_ord, n_trunk_ord | 29, 28 (ordinal 28 = the MTP block) |
| 64 | n_experts, latent | 512, 768 |
| 72 | hidden, hash_algo | 4096, 1 (= XXH64, seed 0) |
| 80 | record_bytes | 3,342,336 |
| 88 | record_stride | 3,342,336 |
| 96 | n_records | 14,848 |
| 104 | table_offset | 4096 |
| 112 | entry_bytes | 32 |
| 120 | data_offset | 1,048,576 |
| 128 | file_bytes | 49,628,053,504 |
| 136 | table_hash | XXH64 of the n x 32 table bytes; 0 until complete |
| 144 | complete_time | Unix time of completion |
| 152 | n_scale255 | total scale bytes equal to 255 (to_record's count) over all records |
| 160 | tool[96] | builder id string |
| 4088 | header_hash | XXH64 of bytes [0, 4088) |

### Record table entry (32 bytes)

`hash` (u64, XXH64 of the record's 3,342,336 bytes) · `g` (u32, global expert id) · `n255` (u32, scale bytes equal to 255
in that expert) · `state` (u32, `DONE` = 0x454E4F44 or 0) · `reserved` (u32, 0) · `check` (u64, XXH64 of the 24 bytes
before it).

### Index rule

Record index = global expert id of the tier manager, `g = moe_ord * 512 + e` (`tier.h:13`): moe_ord 0..27 are the trunk
MoE blocks in block order (as `expert_locs(ck, moe_ord)` numbers them), moe_ord 28 is the MTP head. Offset of
(moe_ord, e) = 1,048,576 + (moe_ord x 512 + e) x 3,342,336. In a FULL file `table[i].g == i` is checked at open.

## 3. Decisions and why

* **Checksum: XXH64 (seed 0)**, one per record, plus one over the table and one over the header. 64 bits make an
  undetected random corruption a 2^-64 event; XXH64 is a published, simple algorithm (checked against four reference
  vectors, including one longer than a 32-byte stripe, by `xf_expfile selftest`) and runs at ~10 GB/s on one core,
  faster than the SSD, so `verify --checksums` is I/O-bound. CRC32 is too short for 14,848 records of 3.3 MB; a
  cryptographic hash buys nothing against accidental corruption and costs 5-10x the CPU.
* **Table at the head**, not the tail: its position does not depend on the record count, the reader gets header and
  table in one 1 MiB unbuffered read, and the resumable build updates entries in place in the sectors right after the
  header. 1 MiB keeps the records on a 1 MiB boundary (4 KiB is all that is required).
* **Completion flag written last**: the header is written with state `BUIL` at creation; each record's table entry is
  written only after the record's write-through write has completed (the record is durable before its entry claims
  it); only when every entry is `DONE` does the builder flush, compute the table hash and rewrite the header with
  `COMP`. An interrupted build is therefore never taken for a finished file, and a torn or foreign entry fails its
  `check`.
* **Record layout version + probe hash**: the version is the human contract (must be incremented when `to_record`'s
  output changes; ideally it would live next to the layout in `src/cpu/expert_kernel.h`, which this work may not edit:
  the core chain can move it). The probe hash is the mechanical guard: the reader recomputes it with the engine's own
  `to_record` at open (two 3.3 MB buffers, a few ms) and refuses the file if a single byte of the converter's output
  differs, even if somebody forgot the version.
* **Little-endian, 4,096-byte alignment**: native order of the only target; 4,096 is the unbuffered I/O unit and the
  page size, so a record lands in a page-aligned arena slot with no staging.
* **Never cached**: the file is created and written with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH` and every
  tool and the reader open it with `FILE_FLAG_NO_BUFFERING` only. Unbuffered reads were measured ~140 µs slower in
  bursts while a buffered handle was open on the same file.
* **Scale bytes 255**: the engine dies when `to_record` reports a scale byte equal to 255 for an expert it loads
  (`tier.cpp:555-558`, `:743`, `:924`); with the file that check would be skipped, so the build performs it, stores the
  count per record and in the header, and the reader refuses the whole file if any record has one (the engine then falls
  back to the shards, where it would die on that expert as before). The released checkpoint has none.
* **Preallocation**: the build sets the file size at creation (49.6 GB reserved at once, no fragmentation from growth)
  and writes strictly in ascending order with one write in flight, so the valid data length grows sequentially.

## 4. Checkpoint identity

Replica of the tier manager's computation (`src/tier/tier.cpp`), in `expfile::checkpoint_identity`:
FNV-1a-64 (byte-wise, `fnv` of `tier.cpp:66-69`) over the number of shards, every shard size, n_experts, latent,
exp_hidden, n_ord_all (= 29), then (shard, offset) of the 512 experts of ordinal 0 → `ident_layout`; then the content
part hashes the canonical bytes of experts 0, 256 and 511 of ordinal 0 (read unbuffered) → `ident_full`.
Proof that the replica is exact: `ident_full` = 0x47FBBE6B05BF0F99 = the identity the engine wrote into `build/usage.bin`
(header offset 24). The tier manager only computes the content part when a usage path is set
(`tier.cpp:669-672`); the reader accepts either identity (`Expect::ident_has_content`), the full one is recommended.
The identity covers the shard sizes, the tensor layout and three experts of ordinal 0, not every byte: two
checkpoints with the same shard sizes, layout and expert tensors have the same identity, and a file built from one
of them is accepted with the other.

## 5. Tool `xf_expfile.exe` (`& .\build.ps1 xf_expfile` writes `build\xf_expfile.exe`; `tools\expfile\build.ps1` writes it with its test into `build\xf\`)

| Command | What it does |
|---|---|
| `build [--out F] [--budget-s S] [--batch B]` | Creates (after checking free space >= file + 60 GB) or resumes `data/experts.ncx` (a file whose size on disk differs from its header is refused, never resumed nor reported complete). Skips records whose entry is DONE; reads the shards unbuffered (B experts in flight), converts with `to_record` (streaming stores, as the engine's miss path), hashes, writes write-through; commits table entries after each write completes; stops cleanly after S seconds (exit 3: run again). Reports scale bytes 255, the read, conversion and write-wait times and the sustained rate. Test-only flags: `--subset lab300` (a fixed set of 300 experts in a PARTIAL file), `--die-after N`, `--throttle-ms T`. |
| `verify --against-shards [--ords a-b] [--ref-every N]` | Re-reads every record of the range from the file AND re-derives it from the shards (unbuffered read + `to_record` with cached stores, the other store mode), compares all bytes, the padding, the record checksum, the entry (g, n255, check), and every Nth record with the scalar `ek::convert_expert`; checks the header against the current checkpoint and converter. Exit 4 on any difference; exit 3 (never "VERIFY OK") when the file is not complete. |
| `verify --checksums` | File only: header hash, table hash, entry checks (in a full file also g == index), XXH64 of every record. Exit 4 on a mismatch, 3 when the file is not complete. Run it after every copy or move of the file: it is the only complete check of the record data that does not need the shards (8 s). |
| `info [--dump-header OUT] [--no-ckpt]` | Header, completeness, identity and probe against the current checkpoint and converter, SHA-256 of the header sector. |
| `bench [--n N]` | Cold unbuffered reads of random, never repeated, records into page-aligned slots through a completion port, alone and in bursts of 2 / 4 / 10: per-record completion and whole-burst times, median and p90. |
| `selftest` | XXH64 reference vectors; `to_record` (both store modes) == `ek::convert_expert` on the probe record; prints the probe hash. |
| `poke --file F --offset O` | Tests only: flips one bit; refuses any file outside `build\xf\`. |

## 6. Reader `src/expfile/expfile.h`

`expfile::File::open(path, Expect, &why)` opens with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` (GENERIC_READ,
FILE_SHARE_READ) and checks, in this order: header readable, magic, endianness, format version, header hash, kind FULL,
record layout version, layout probe, identity, geometry (n_ord >= requested, n_experts, latent, hidden, record bytes,
stride, record count, offsets), state COMPLETE, file size (truncation), table hash, every entry (DONE, `check`,
g == index, n255 == 0), `n_scale255 == 0` in the header. Any failure returns false with the reason, closes the handle, and
the caller reads the shards. **open() does not read the records** (49.6 GB): see `spot_check` below.
Then `handle()` (bind it to the completion port), `offset(ord, e)` / `offset_g(g)`, `read_bytes()` (816 sectors),
`check(g, record)` (optional XXH64 of a record after its read: measured 0.14-0.16 ms on one core, as much as the
conversion the file saves, so not for the critical path), `spot_check(n_random, seed, &why)` (reads the first, the last and
n_random random records and checks them: 8 records in 7.6 ms; catches a file whose head is intact and whose record data
is not, e.g. a copy interrupted after the size was set), `stored_hash(g)`. `offset()` / `offset_g()` do not check their
argument: a read at or past the end returns no data (error 38) and a read that straddles the end is short, so the tier
worker's failure and short-read checks must stay in place for direct reads. `layout_probe(cpu)` and `checkpoint_identity(ck)` are helpers for callers that do not have the values.

## 7. The file as built (20 Dec 2026)

All runs inside the GPU lock (`tools/gpu_lock.ps1`), in sections under 4 minutes.

| Phase | Result |
|---|---|
| `selftest` | XXH64: 4/4 reference vectors; probe record: `to_record` cached == streaming == `ek::convert_expert`; probe hash 67216ff1f8f09071 |
| Identity | full 47FBBE6B05BF0F99 (= the identity in the engine's `build/usage.bin`), layout 94407B9D27590A24 |
| Scratch proof (300 experts, PARTIAL file) | self-terminated build at 96 committed records (write in flight), resumed and killed from outside at 160, resumed to completion; 300/300 byte-identical to shard + `to_record` and 300/300 to `ek::convert_expert`; a one-bit flip in a record and in a table entry made both verifications fail; scratch file deleted |
| Build, section 1 | 8,128 records, 27.17 GB in 199.9 s; shard reads 27.20 GB in 7.3 s busy (~3.7 GB/s), conversion + hash 3.0 s; 189.5 s inside WriteFile (0.14 GB/s) |
| Build, section 2 | 5,536 records, 18.50 GB in 221.7 s; 213.7 s inside WriteFile (0.09 GB/s) |
| Build, section 3 | 1,184 records, 3.96 GB in 85.5 s; 83.6 s inside WriteFile (0.05 GB/s) |
| Sustained write rate | 49.63 GB in 507.8 s = **0.10 GB/s on average**: 1.27 GB/s for the first ordinal (the drive's SLC cache), then 0.05-0.26 GB/s per ordinal. The drive is a Sandisk PC SN5100S 1 TB; an earlier estimate of 3.2-4.9 GB/s was measured on 2 GB only. The pipeline is write-bound (reads and conversion took 20 s of the 508) |
| Scale bytes 255 | 0 in all 14,848 experts |
| `verify --against-shards` (all 29 ordinals, 2 sections) | 14,848 / 14,848 records byte-identical to shard + `to_record`, 14,848 checksums and entries ok, 928 / 928 identical to `ek::convert_expert` (every 16th record); 99.3 GB read in 29.2 s (3.4 GB/s) |
| `verify --checksums` | 14,848 / 14,848 ok, 49.6 GB in 8.0 s (6.2 GB/s) |
| Header sector SHA-256 | 71ab67bb48ce2c8ab13765dbbdd301eba962383845d7c4b4f82d8b5b4ea71f2e (by the tool through BCrypt, at the end of the build and by `info`) |
| `bench --n 60` (cold, random, never repeated, completion port) | 1 record: median 0.86 ms, p90 0.93 ms. Bursts of 2 / 4 / 10: per-record completion median 1.31 / 1.93 / 4.13 ms (p90 1.49 / 2.56 / 5.73); whole burst median 1.43 / 2.54 / 5.82 ms = 0.72 / 0.64 / 0.58 ms per record |
| `t_expfile` (first version; 26 checks today) | 23 / 23 pass: 294 experts over the 29 ordinals bit-identical through the reader's handle on a completion port vs shard + `to_record`; all refusal cases. Mutation 1 (wrong expert on the normal path) fails the identity test 0/294; mutation 2 (mutations not applied) fails 16 refusal tests |
| Left on disk | `data/experts.ncx` (49,628,053,504 bytes) and small logs and executables in `build/xf/`; no other file above 500 MB |

## 8. How the engine uses the file (19 Dec 2026)

Code: `src/tier/tier.cpp` (constructor, "the expert-record file", `alloc_req`, `start_read`, `io_complete`,
`xf_fallback`, `load_initial`), `src/tier/tier.h` "EXPERT FILE", `src/main.cpp` (`--expfile`, `expfile_auto_path`),
`src/tier/tprov.h` (statistics line "SSD reads: ..."). Tests: `tests/t_tier.cpp` namespace `s1` (checks S1-0 .. S1-10, perf
`--xf-perf`). Measurements: docs/DESIGN.md "SSD misses served by the derived expert file (19 Dec)".

**Which file.** `--expfile auto` (default): `%NC_EXPFILE%` if set (a path, or `off`), else the first existing of
`<directory of nc.exe>\..\data\experts.ncx` (the project layout `build\nc.exe`) and `<directory of nc.exe>\data\experts.ncx`.
`--expfile off`: shards only. `--expfile PATH`: that file. Whether a file may be used is decided ONLY by its content
(below), never by its name or place: a file of another checkpoint found by `auto` is refused like any other.

**Opening (once, in the `Tiers` constructor, before the arena is allocated).** (1) The checkpoint identity WITH its
content part is computed by `expfile::checkpoint_identity` (unbuffered reads of three experts of ordinal 0); its layout
part must equal the one the tier manager computed itself, and the full identity then serves the usage file too (proved
equal to the manager's own computation: `t_tier` S1-6). (2) `File::open` with `Expect{ident (full), n_ord = managed
ordinals, n_experts, latent, hidden, record_bytes, RECORD_LAYOUT_VERSION, layout_probe(cpu)}`: every check of section 6.
(3) `spot_check(expfile_spot = 6)`: the first, the last and 6 pseudo-random records (a different choice at every start)
against their XXH64 (8 records in 15-16 ms on the real file). (4) The file's volume sector size must divide 4096, and the
handle is bound to the manager's completion port. Any failure: ONE line (`tiers: expert file X not used: <reason>;
experts are read from the checkpoint shards`) and the engine runs exactly as before. Refusals tested on mutated copies of a
file written for the tiny checkpoint (`t_tier` S1-8, each against an unmodified-copy control): missing file, PARTIAL,
another checkpoint's identity, a file written by `write_full` for ANOTHER checkpoint (e2_tk8), another record layout
version, another converter (probe), incomplete build, header checksum, truncation by one sector, damaged table, damaged
first record (spot check).

**Reads.** With the file in use, the arena stride is the record rounded up to a sector (Nano: 3,342,336, unchanged).
Every request that is not for the checkpoint identity or `read_bench` reads the file: misses (816 sectors straight into
the arena slot, no staging, no `to_record`), speculative prefetch reads (same), refill reads for free VRAM slots (into the
staging buffer, then `from_record` into the promotion's page-locked buffer on an I/O thread), the start-up fill of the RAM
arena (straight into the slots) and, with `--expfile-vram on` (default), of the VRAM slab (staging, `from_record` into a
per-request conversion buffer on an I/O thread, upload). Promotions and demotions never read the SSD (they convert between
RAM records and the canonical layout, unchanged). `from_record` is the exact inverse of `to_record`: every VRAM slot
filled from the file is byte-identical to the shard bytes, and every arena record read from the file is byte-identical to
`to_record` of the shard bytes (`t_tier` S1-1: all slots / records checked on the tiny model, 64 + 56 per run on the real
one).

**Results.** Bit-identical with and without the file: `t_tier` S1-1..S1-5 (every row of every step of a sequence that
exercises all read paths, compared bit for bit with the shards-only run and, on the tiny model, with
`canon::eval_canonical`), `nc logits` on 90 tokens (one SHA-256 for file on / off / split + verify / previous binary, 6 and
12 GB arenas), `nc check` (identical figures, packing off and on), generated-ids hashes of the four reference
conversations at 17 GB and 6 GB (docs/DESIGN.md "SSD misses served by the derived expert file (19 Dec)").

**A read of the file fails at run time** (an error completion or a ReadFile that fails at once, a short read, or with
`--expfile-verify` a record whose XXH64 differs from the table): the I/O thread re-issues THAT request from the expert's
shard (its bytes were never handed to anyone: a request reaches the engine thread only from the success path), the file
is dropped for every later request (`tiers: warning: expert file X: no longer used after a failed read of expert G
(reason); the checkpoint shards are read instead`), the generation goes on and its results are unchanged (`t_tier` S1-5:
errors and short reads in the start-up fill and mid-run, split reads, corrupt records with verification; injected by
`TierOptions::debug_xf_fail_at / _mode`, which issue a real read past the end of the file, a real read straddling it, or
flip bytes after a read). Why not die: the shards are always there and always right; the file is an accelerator.
**The file cannot disappear or shrink under the engine:** the reader opens it with `FILE_SHARE_READ` only, so while a
`Tiers` object holds it, deleting, renaming, truncating or opening it for writing fails with a sharing violation (`t_tier`
S1-10; it is free again after the destructor). A device error or a removed drive surfaces as a failed read: handled as above.

**What the engine guarantees about record DATA, and what it does not.** Guaranteed: header, table, identity, geometry,
converter (probe), completeness and size are checked at open; the first, the last and 6 random records are read and
checked at every start. NOT guaranteed by default: a record damaged on the disk after the build, in a place the spot check
did not read, is used as it is (`t_tier` S1-9n: such records reach the results). `--expfile-verify` checks EVERY record
read from the file against its XXH64 before it is used (re-read from the shards and the file dropped on a mismatch,
`t_tier` S1-4, S1-5, S1-9); measured cost: 0.14 ms of I/O-thread time per record (`t_tier --xf-perf`: one-miss step 0.857
-> 0.983 ms, as much as the conversion the file saves), so it is a diagnostic, not the default. After any copy or move of
the file run `build\xf_expfile.exe verify --checksums` (8 s; `dist\` instead of `build\` with the release ZIP), which checks every record.

**Statistics** (`nc run|bench`): the start-up line says whether the file is used and why not; the load line counts the
experts read from it; the provider's "SSD reads:" line gives the reads served by the file, the fallbacks, the records
verified, the steps with misses and the misses that were alone in flight (with their read time), and the reads split in
pieces (`--miss-split`). `run.json`: `config.expfile`, `expfile_verify`, `expfile_vram`, `miss_split`,
`effective.expfile_path`, `effective.expfile_in_use`.

**Independent checks of the wiring (19 Dec 2026; docs/DESIGN.md, "Review of the expert-file step").** `tests/t_xfadv.cpp` (built by
`build.ps1 xfadv`; no GPU; the file's geometry hard-coded from section 2, its own handles, `canon::eval_canonical` of
the shard bytes as the reference of every row) re-proved the identity on all 14,848 experts in both directions
(`to_record(shard) == record`, `from_record(record) == shard`), on a starved arena over the 28 ordinals, and the refusals and
fallbacks on damaged sparse COPIES of the real file's head (truncated; one flipped bit in the header, the table, the first, the
last and an unchecked record; record data missing). One defect fixed: `--miss-split` split shard reads too, which made a run
WITHOUT the file 20 % slower than before; only reads of this file are split now. `run.json` reports `degraded` when a file
was given or found and is not in use at the end of the run (refused, or dropped after a failed read).
The record data of a file that opens is NOT verified by default (8 records at open): what was shown is that a damaged record
then reaches the results, and that `--expfile-verify` prevents it. The shards have no checksum either; the drive's own error
correction is what both rely on.

**Writer for tests** (`expfile::write_full`): a FULL file for any checkpoint with the caller's converter (one expert at a
time, unbuffered write-through, head written last); `t_tier` writes one for the tiny checkpoint into a scratch folder under `build\` (64 records,
9 ms) and deletes it at the end.

## 9. The second file `data/experts2.ncx`: compact records

New in 1.1.0. A second derived file next to the first, built FROM the first (which is only read, never rewritten,
renamed or opened for writing): every routed expert once as a COMPACT record, smaller by exactly two
transformations whose exactness is shown in 9.2. The engine reads it for its RAM arena; the VRAM slab and its fills
keep the full records of the first file. Why and how the engine uses it: [HOW-IT-WORKS.md, Compact expert
records](HOW-IT-WORKS.md#compact-expert-records). Files: `src/cpu/compact.{h,cpp}` (record layout, encoder, expander,
validator, scalar canonical evaluator, thread pool), `src/cpu/compact_avx512.{h,cpp}` (the compact-record kernel,
compiled for AVX-512 only: with the AVX2 kernel the engine does not use compact records), `src/expfile/expfile2.{h,cpp}`
(file format and reader), `tools/expfile2/` (the tool `xf_expfile2.exe`), `tests/t_compact.cpp`, `tests/t_cxadv.cpp`,
`tests/t_cxtier.cpp`.

### 9.1 The compact record (layout version 1, `cx::LAYOUT_VERSION`)

Full description in `src/cpu/compact.h`. In short, for a full record of the first file:

| Part | Content | Bytes |
|---|---|---|
| header | magic `CXR1`, layout version, total bytes, live / dead units, section offsets, unit counts | 64 |
| live mask | bit k of word u = hidden unit 64u + k is live; word u = canonical task u | 512 |
| prefix | u16 live units before each task (65 entries) | 192 |
| scale offsets | u32 start of each task's scale units (65 entries) | 320 |
| W1 codes | per task, the live rows only, in groups of 16 packed rows in the full record's tile format (full groups in interleaved pairs, then an unpaired full group, then the short group of n mod 16 rows) | 384 x live |
| W2 codes | per task, the live columns only, full record's column format, ascending | 384 x live |
| scales | per task: one W1 unit per group (16 rows x 24 input blocks), one W2 unit per block with a live column (768 outputs). Unit = width w (0, 1, 2, 3, 4 or raw), a palette of the unit's distinct scale bytes, w-bit indices | full record: 196,608 |
| padding | 16 zero bytes, then to a multiple of 64 | |

A unit is DEAD when every code of its W2 column is +0 or -0 (`code & 7 == 0` on every nibble; both signs occur).
Nothing else is ever dropped.

### 9.2 Exactness (why the compact record gives the same bits as the full one, for EVERY input)

The reference is the canonical arithmetic of `src/cpu/canon.h` (`canon::eval_canonical`), which the CPU kernels and
the GPU kernel reproduce bit for bit. Let x be any fp32 vector (NaN, +-inf, denormals, +-0 included).

1. *Input quantisation* depends only on x: identical.
2. *Live units.* Their W1 codes and scale bytes are stored unchanged, and h_j is an independent chain over the 24
   input blocks in the same order: identical h_j. Which lane or group computes h_j does not matter.
3. *Dead units contribute exact signed zeros.* h_j = act(z_j) is finite and >= +0 for every z_j (NaN and negative z
   give 0, +inf gives a finite clamp), and the dead column's codes are +-0, so every product T(code) h_j is +0 or -0
   exactly.
4. *Removing those products leaves every block sum unchanged.* A block sum starts at +0 and is only updated by
   additions; under round-to-nearest an addition yields -0 only when both operands are -0, so the sum is never -0,
   and sum + (+-0) = sum bit for bit (NaN and infinities included: they come from live units).
5. *A block active only through dead units* (full record: some dead h_j != 0; compact: no live h_j != 0, so the
   block is skipped). The full record computes P' = fma(+0, S2, P) with S2 a finite positive power of two (no scale
   byte 255): P' = P, except P = -0 gives +0. The task partial may therefore differ only by the sign of a zero.
6. *The final sum absorbs it.* y = +0 + P_0 + P_1 + ... in task order: y is never -0 (point 4), so
   y + (-0) = y + (+0) = y.
7. *Scales.* A compact scale unit decodes to the original bytes (checked by expansion for every record), and the
   byte -> fp32 conversion is the same function.
8. *Order of the reductions.* The tasks (units 64u .. 64u+63), the MXFP4 groups of W1 and W2, and the ascending unit
   order inside each W2 block are those of the full record.

Conditions the proof needs, all checked per record by the builder and the verifier: every dropped column has only
zero codes; every live byte is identical; no scale byte 255. Not used anywhere: flush-to-zero, contraction of
separate multiply-adds. Consequence: the original bytes of a dead unit (its W1 row and the signs of its zero codes)
are NOT recoverable; for records with dead units the byte-identity checks are replaced by the output-identity checks
of 9.5. A promotion to the VRAM expands the record (`cx::expand`): the dead units come back as zero W1 rows and +0
W2 codes, which give the same results by the same argument, in the canonical arithmetic and in the batched products
of the ingestion pass.

### 9.3 File layout (format version 2)

Little-endian, every region on a 4,096-byte boundary, opened only unbuffered (as version 1).

| Offset | Size | Content |
|---|---|---|
| 0 | 4,096 | header (`expfile2::Header`) |
| 4,096 | 48 x n_records | record table (`expfile2::Entry`) |
| data_offset = round_up(4,096 + 48 n, 1 MiB) = 1,048,576 | variable | records in global-id order, record g at `entry[g].offset`, each read as round_up(length, 4,096) bytes; offsets contiguous |

Header: magic `NCEXPRC2`, format_version 2, endian mark, header size, kind FULL / PARTIAL, state BUIL / COMP (COMP
written last), layout_version (`cx::LAYOUT_VERSION`), layout_probe (XXH64 of the encoder's output for two fixed
synthetic records), the checkpoint identity of the first file (section 4), n_ord 29 / n_trunk_ord 28, n_experts,
latent, hidden, hash algorithm (XXH64), raw_record_bytes 3,342,336, n_records 14,848, table offset and entry size,
size classes (advisory: up to 8 slot sizes and their counts), data_offset, file_bytes, table_hash, complete_time,
n_scale255 (must be 0), the hashes of the first file's header and table the records were encoded from,
total_record_bytes, tool id, header_hash (XXH64 of bytes 0 .. 4087).
Entry (48 bytes): offset (u64), length (u32, multiple of 64), g (u32, == index in a FULL file), XXH64 of the record
(u64), n_live (u32), size_class (u16), record kind (u16, 1 = compact), state (DONE), reserved, check (XXH64 of the
first 40 bytes).

Reader `expfile2::File::open` checks, in order: header readable, magic, byte order, format version, header size,
header hash, kind FULL, layout version, encoder probe, identity, geometry, state COMPLETE, file size, n_scale255 == 0,
class table, table hash, every entry (DONE, check, g == index, kind, offsets contiguous, length a multiple of 64
within the largest possible record), the totals. It does not read the records; `spot_check(n)` reads the first, the
last and n random records and checks their XXH64 and structure (`cx::validate`); `check(g, record)` does the same for
one record and requires the record's own header to agree with its table entry (length, live units).

### 9.4 Tool `xf_expfile2.exe` (`& .\build.ps1 xf_expfile2`)

The tool reads the model folder from `NC_CKPT` (`build`, `verify`, `open` and `bench` check the first file against
the checkpoint; `selftest` needs neither the model nor the files). Its default paths are `data\experts.ncx` for the
first file (`--src F` for another place) and `data\experts2.ncx` for the second (`--out F` for `build`, `--file F`
for the other commands), under the folder named by `NC_ROOT`, else the current folder. Exit codes: 0 ok, 1 error, 3
not finished (`build` reached its time budget: run it again), 4 a difference was found or the file was refused.

| Command | What it does |
|---|---|
| `build [--out F] [--src F] [--budget-s S] [--classes K]` | Opens the first file with all its reader's checks and a spot check; creates the output (after checking free space >= the reservation + 60 GB; reservation = 1 MiB + 14,848 x the largest possible record, 49.7 GB) or resumes it (same encoder probe, identity, source hashes and reservation required); reads each source record unbuffered, checks its XXH64 against the first file's table, encodes, hashes, writes write-through, marks the entry DONE only after the write completed; stops after S seconds (default 170; exit 3: run again). At the end: K size classes (default 4, at most 8), exact file size, table, flush, header COMPLETE last. Test-only flag: `--subset N` (the first N records, in a PARTIAL file). |
| `verify [--file F] [--src F] [--from G] [--to G] [--inputs K] [--threads T] [--real FILE]` | For EVERY record of the range: the first file's checksum; this file's checksum and structure; the expansion compared with the full record (a record without dead units must expand to all 3,342,336 bytes; otherwise every live byte identical and every dropped column only zero codes); the canonical arithmetic of both forms on six inputs (special values included), bit for bit; the two fast CPU kernels on both forms, on K inputs (default 8), bit for bit. Without AVX-512, or with `NC_CPU_KERNEL=avx2`, only that kernel comparison is skipped: one line says so and every other check runs (the compact-record kernel exists for AVX-512 only). `--real FILE` (optional) adds real expert inputs to the synthetic ones (file format in the header of `tools/expfile2/xf_expfile2.cpp`). `--threads` (default 6) runs the canonical checks in parallel. Ends with `VERIFY OK`, or `VERIFY FAILED` and exit 4. |
| `open [--file F] [--spot N] [--seed S]` | The reader's checks and a spot check of N random records (default 6) besides the first and the last: `OPEN OK`, or `REFUSED: reason` and exit 4. |
| `info [--file F]` | Header, identity, sizes and size classes. |
| `selftest` | Encoder probe stable; size-class computation against brute force. Needs no AVX-512. |
| `bench --real FILE [--src F] ...` | Times the compact-record kernel against the full-record kernel on real inputs (`--real` required). Needs AVX-512; refuses to run without it. |
| `sizes --out F [--file F]` | Writes the length, live-unit count and size class of every record (u32 each), for analysis. |
| `poke --file F --offset O [--xor X]` | Tests only: flips bits of one byte of a file under `build\`, to check that the reader refuses damaged files. |

### 9.5 What is guaranteed, and what is not

- **Identity of the results.** `verify` checks every record against the first file, by bytes where no unit is dead
  and by outputs otherwise. `tests/t_compact` and `tests/t_cxtier` prove the encoder, the kernel and every read path
  of the arena (start-up fill, misses, speculative reads, promotions, fallbacks after injected failures) bit-identical
  to the full-record arena.
- **At open** the engine checks the header, the table, the identity of the checkpoint and of the first file's
  encoding, completeness and size, and spot-checks 8 records (`--expfile2-spot N`, default 6 + the first and the
  last). Any refusal: one line (`compact file X not used: <reason>; the RAM arena holds raw records`) and the arena
  holds full records, exactly as without the file.
- **On every read** the I/O thread checks the record's structure and its header against its table entry (a few
  microseconds): a compact record holds offsets, and a damaged one must never make the kernel read outside its slot.
  `--expfile2-verify` also checks each record's XXH64.
- **NOT guaranteed by default:** a record whose code or scale bytes were changed on the disk after the build in a way
  that keeps its structure valid is used as it is, exactly as a damaged record of the first file or of the
  checkpoint. After any copy or move of the file, run `xf_expfile2.exe verify`.
- **A read that fails at run time** (error, short read, structural check, checksum with verify) is served again from
  the first file (else from the checkpoint) and encoded into its slot; the file is dropped for the rest of the run
  (one warning line) and the run report says `degraded`. The arena stays compact, so every later miss pays an
  encoding on an I/O thread: rebuild or verify the file, or run with `--expfile2 off`.
- The file is valid only together with the first file and the checkpoint it was built from, and it is derived from
  the weights: never share it. The file is Nano-only (the compact layout uses Nano's dimensions).
