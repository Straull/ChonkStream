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
the file run `build\xf_expfile.exe verify --checksums` (8 s), which checks every record.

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
