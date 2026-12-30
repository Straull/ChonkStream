# Layer-major ingestion ("prefill") engine — design

Status: the design as written before the code (19 Dec). The module exists (`src/prefill`, test `tests/t_prefill.cpp`, tools
`tools/pf_*.py`, standalone program `build\pf_prefill.exe`) and is wired into the engine: docs/DESIGN.md, "The layer-major
ingestion pass wired into the engine". Where this document and the code differ, the code is right.

**[review] 19 Dec — adversarial review applied to this document.** The per-token operation sequence was re-derived
independently from `Engine::step`, spec 02 §5.1 / §7, spec 05 §2.2 / §4 and `ref/ncref.py` (`run_block`, `moe_routed`,
`route`) and compared line by line with section 1: the ORDER, the STREAMS, the norms, clamps and coefficients of
sections 1.1 / 1.2 are correct and nothing is missing from the function. The brick layouts were checked against the
headers and the `.cpp` (gemm row views, `gemm_f32`, `pexp_run`, `gdp_prefill`, `attn_prefill`). What was wrong or
missing is corrected in place and marked `[review]`. An implementer
must read the `[review]` paragraphs: several of them are REQUIREMENTS (pacing of the queue, slot tags, the default
stream, routing follow mode, acceptance thresholds), not remarks.

Goal: ingest a prompt block by block (each block's weights read once per segment for all its tokens) at 1,000-2,000
tokens/s for long prompts, and leave EXACTLY the state that `Engine::step` applied to every token would leave (GDP
states + convolution histories, attention K / V / indexer-key caches, position), so that generation continues from it.

Sources read for this document (the definition is the CODE): `src/model/engine.cpp` (`Engine::step`), the headers
`gemm.h`, `pexp.h`, `gdp.h`, `attnb.h`, `attn.h`, `linear.h`, `cuda.h`, `session.h`, `tier.h`, `load/config.h`,
`load/dense.cpp` (`read_embedding`, `expert_locs`), `src/main.cpp` (`nc logits`, `--route-log`, `warm_up`), spec 05 §2,
and the measurements of the kernels' own tests. Two facts were MEASURED for this document (section 4): the needed-set size versus window length
(`tools/pf_needset.py` on real route logs) and the file layout of the expert banks (`tools/pf_banklayout.py`, shard
headers only).

---------------------------------------------------------------------------------------------------------------------
## 1. What one token does (`Engine::step`), and its batched equivalent

Notation. `S[t][3][H]` = the three residual streams of token t (H = 3072). A READ `rd(r, g)` = `RMSNorm(sum_s r[s]
S[s]) * g` (one row, `gpu::Read`). A WRITE `wr(u [+u2], w, rho)` = `S[s] = rho[s] S[s] + w[s] (u [+ u2])`. Constants per
block (`ConnConst`, `load_block`): `c_mix.{r,w,rho}` (mixer read / write), `c_ffn.{r,w,rho}` (FFN read / write),
`r_sc` (shortcut read, MoE only); gains `g_mix`, `g_ffn`, `g_sc`. `eps = norm_eps`; `clamp = act_clamp`.
Segment = T tokens at absolute positions `p0 .. p0+T-1`; micro-batch (mb) = m consecutive rows of the segment.
Batched elementwise calls are `gemm.h`'s `*_batch` (row t BIT-IDENTICAL to the small-batch call on that row) applied
to the rows of one mb: `S_mb = S + row0*3*H` floats.

### 1.1 Engine order for one token (line by line, engine.cpp 552-786)

```
E0  e = read_embedding(ck, token) (host, BF16->fp32) ; upload ; streams_init(S, e) ; residual(S, reads of block 0)
    -> x = rd(c_mix[0].r, g_mix[0]) [, xs = rd(r_sc[0], g_sc[0]) if block 0 is MoE]
for b in 0..39:
 MoE (ffn 'E'):  gd = mv(gate_down, xs)  -> logits[512] | r[768]        (rows: gate 512 | down_proj 768, BF16)
                 download logits+r (sync A) ; route_topk(logits, rbias, 512, 10, routed_scale, score_space) on HOST
                   key = sigmoid(logit) + bias, NaN -> +inf ; 10 passes "largest key, lowest index on ties" ;
                   w_i = sigmoid(logit_id_i) / sum (sum in rank order) * routed_scale
                 provider.begin -> GPU experts (slab) z_g ; [CPU experts later in finish -> z_c ; z = z_g + z_c]
 mixer 'M'  :    qkvg = mv(wqkvg, x) ; db = mv(wdb, x) ; y = gdp_step(qkvg, db) ; u = mv(wo, y)
 mixer '*'  :    qkv = mv(wqkv, x) ; ikw = mv(idx_wkw, x) ;
                 if pos+1 > idx_topk: xn = layernorm(x, qn_w, qn_b, idx_eps) ; iq = mv(idx_wq, xn)
                 o = attn_step(qkv, ikw, iq|0, pos) ; u = mv(wo, o)
 FFN none   :    residual(S, wr(u, c_mix.w, c_mix.rho), reads of block b+1 | final read)
 FFN '-'    :    residual(S, wr(u, c_mix)) + read f = rd(c_ffn.r, g_ffn) ; u2 = ffn(w1, w2, f) = w2 act(w1 f) ;
                 residual(S, wr(u2, c_ffn.w, c_ffn.rho), reads of block b+1 | final read)
 FFN 'E'    :    residual(S, wr(u, c_mix)) + read f = rd(c_ffn.r, g_ffn) ;
                 shared u2 = ffn(sw1, sw2, f)   (input f = AFTER the mixer write, NOT the shortcut) ;
                 zn = rmsnorm(z, lnorm, eps) ; routed = mv(up, zn) ;
                 residual(S, wr(routed + u2, c_ffn.w, c_ffn.rho), reads of block b+1 | final read)
final       :    h = rd(r_out, g_out) (fused into the last write) ; logits = mv(out, h) (want_logits only)
```
`act(v) = relu(clamp * tanh(v / clamp))^2` fused in `ffn`/`gemm` (GEMM_ACT), clamp > 0. The routed branch reads only
the block-INPUT streams (spec 05 §2.3), so a block's routing for all tokens is known before its mixer runs.

[review] Checked against engine.cpp 579-786 and found exact, including: the latent norm uses `eps = norm_eps` (not the
indexer's `idx_eps`, which only `layernorm` uses); the FFN write of an 'E' block is ONE write of `routed + shared` with
`u = routed`, `u2 = shared` (engine.cpp 758: the kernel adds `u + u2` in that order); a block without FFN performs no
second read / write; the experts' clamp is `act_clamp` (engine.cpp 635). Conventions of the token engine that the
ingestion must reproduce (src\main.cpp):
- the engine adds NO token of its own: `generate()` (main.cpp 363-372) feeds exactly the ids it is given (the BOS is
  part of `build_prompt`'s output), and on a later turn the fed list starts with the token that was sampled but not
  yet fed (`unfed` / `SessionMeta::pending`). The ingestion takes the same list, unchanged.
- `warm_up` (main.cpp 343-351) runs ONE token (`ids[0]` for `nc logits`, the BOS for `run` / `bench`) and then
  `reset()`: it leaves no state, but the route hook is installed BEFORE it (open_session, main.cpp 262-270), so a
  reference `--route-log` starts with the 28 records of the warm-up token (verified: `build\bk\prec\T01\ref.route` =
  54,488 records = 28 x (1,945 + 1)).
- only the LAST fed token is stepped with `want_logits` (main.cpp 372); `nc logits --from N` asks them from row N on.
- Blocks (spec 02 §1.2): 20 `ME`, 8 `*E`, 4 `M-` (blocks 0, 1, 38, 39), 8 lone `M` (2, 6, 11, 16, 21, 26, 31, 35). Every
  attention block is an MoE block; block 0 has no shortcut read; the last block is `M-`, so the final read follows a
  dense-FFN write.

### 1.2 Batched equivalent (per block; P1..P4 are passes over the mbs of the segment, all queued on ONE stream)

Block entry (every block, every mb): the engine's fused "write + next reads" is replaced by a write without reads at
the end of the previous block and READ-ONLY passes here (`residual_batch(S_mb, m, H, 0, 0, -, -, reads, n, eps)`).
They read the same fp32 values of S, so x / xs / f are bit-identical (unit test U1, section 7).

[review] Three requirements on the whole of 1.2 that the original text left implicit:
1. **The DEFAULT stream, and a sync at entry.** "One stream" must be the default stream (Stream 0): the bit-identity
   of `gdp_prefill` was verified on the default stream only, the attnb scratch and test seams are process-global and "correct on one stream only", and
   the token engine leaves the tail of its last step QUEUED on the default stream when `want_logits` is false
   (engine.h 10). `Prefill::run` therefore starts with `gpu::sync()` and never calls `set_stream`. The only other
   stream is the pexp bank's copy stream, ordered by pexp's own events.
2. **Pacing (bounded queue).** The loops over the micro-batches must NOT queue the whole pass of a block and return:
   see section 2 "[review] Pacing". Without it the expert reads do not overlap the mixer (section 4.2) and the queue
   holds up to 0.5 s of GPU work on a GPU that drives the screen.
3. **64-bit host arithmetic for every offset into a segment buffer.** `row0 * 3 * H * 4` reaches 2.4e9 at 64K tokens
   (> 2^31), `t0 * 768 * 4`, `row0 * 512 * 4` and the pinned `LGH` offsets likewise approach it: compute them in
   `size_t` / `dptr` from the first factor on (`(dptr)row0 * 3 * H * sizeof(f32)`). gemm's own offsets are 64-bit
   (inspected, an earlier measurement), and no kernel here indexes a segment buffer with a segment-wide row number (every call
   gets a pointer already offset to its micro-batch), so the hazard is only in OUR host code. Test T3 at 64K rows on
   the tiny model does not cover it (tiny H): add an assert that every `*_mb` pointer lies inside its buffer.

[review] On "bit-identical (U1)": the write is `fmaf(d, w, s * h)` and the read `fmaf(a2, s2, fmaf(a1, s1, a0 * s0))`
with explicit intrinsics (gemm.cpp RES_SRC 307-317, a verbatim copy of linear.cpp's kernel), so the STREAMS are
bit-identical whatever the write / read arity. The read's sum of squares, however, is reduced over the thread block,
and the block size is chosen per compiled arity (`norm_geometry`: the largest launchable <= 1024 threads for that
kernel's register count). If two arities ever get different block sizes, x / xs / f differ from the fused read in the
last bit (allowed: summation order) while the invariance of section 2 still holds (the prefill always uses the same
arities). U1 must therefore compare, for EVERY arity pair used (engine: write+1, write+2, write(u+u2)+1, write(u+u2)+2,
0+1, 0+2; prefill: write+0, write+1, write(u+u2)+0, 0+1), S bit for bit and the reads bit for bit, and report a read
difference as "geometry", not as a failure of the design.

**E0 — embedding (per mb).** Host: `read_embedding` of the mb's ids (8 threads over the UNIQUE ids; thread-safe:
thread_local row, positional reads) into a pinned `[m][H]` buffer; `upload` -> `X_mb`; `streams_init_batch(S_mb, X_mb,
m, H)`. No read here (block 0 reads like any block).

**P1 — routing pass ('E' blocks only), every mb in order:**

| # | call | reads | writes |
|---|---|---|---|
| 1 | `residual_batch(S_mb, m, H, 0,0,-,-, {r_sc, g_sc, XS_mb}, 1, eps)` | S_mb | XS_mb [m][H] |
| 2 | `gemm_ex(GATE, XS_mb, H, LG_mb, 512, m)` | XS_mb | LG_mb [m][512] |
| 3 | `gemm_ex(DOWN, XS_mb, H, R + row0*768, 768, m)` | XS_mb | R [T][768] (segment buffer) |
| 4 | `download_async(LGH + row0*512, LG_mb, ...)` + event | LG_mb | pinned host LGH [T][512] |

`GATE` / `DOWN` = the row ranges [0,512) / [512,1280) of `gate_down`: for plain BF16 / FP8 a row-range `Mat` view
(legal for gemm_ex); for a packed-12 matrix (row views die) the views are taken on its decoded `MatF32` (section 5),
`gemm_f32`. Host, as each mb's event completes: `route_topk` per token (the ENGINE'S OWN function, `nc::route_topk`
declared in engine.h; `RoutePool` of `route_threads`, pf_pool.h, thread-safe through its thread_local scratch) -> ids[T][10],
w[T][10], keys. Newly needed experts go to the SSD reader at once (section 4). After the last mb:
`pexp_route(512, 10, T_chunk, n, ids, w)` per pexp chunk (host). Device top-k was rejected: the host function IS the
engine's definition (sigmoid, bias, NaN, ties, sum order); 2 KB per token of download (128 MB per block at 64K, async,
overlapped with P1) is cheap.

[review] P1, three additions.
- **Why all of P1 before P2 is legal and what is actually required.** The streams are per token, so the only hard
  constraint is per micro-batch: P1 of mb k (shortcut read) before P2 of mb k (mixer write) — stream order gives it
  ("wait for the read to have EXECUTED, not only to be submitted": on one stream, queue order is execution
  order). Running P1 of every mb first is a scheduling choice (the needed set is known early), not a correctness
  need. `LG_mb` / `XS_mb` may be reused by the next mb (the async download is ordered on the stream), but a row of
  `LGH` is read by the host only after the event recorded behind that mb's download has completed.
- **Routing follow mode (`Request::follow_ids`, `--route-follow FILE`), validation only.** A comparison against a
  reference needs it for the same reason `nc check` has `follow_near_ties` (check.cpp 53-97, 303-307; DESIGN §3: "unfollowed,
  one near-tie at the rank-10 boundary ... made this check fail in 2 of 4 runs"): one flipped expert moves that token's
  logits by ~1e-2 and, through the GDP states and the attention caches, the rows AFTER it. Host only, the rule of
  check.cpp's `follow_hook` applied to OUR keys (a route log holds ids only, no reference logits): for every (token,
  block) whose id LIST differs from the reference's, gap = max over the ranks j of |key(ref id at rank j) - key(our
  id at rank j)|; if gap <= `follow_tol` (default 2e-5, see 7.3) take the reference's ids in the reference's order
  and recompute `w` from OUR logits for those ids (sum in that order, as `route_topk`); otherwise keep ours and count
  a MISMATCH (the run fails). Counted separately: "set differs" and "order only" (an order difference changes only
  the summation order; the token engine's own A/A shows 1-2 of them per 54,460 records, an earlier measurement). Every followed
  record is logged (token, block, both lists, gap). Off in production.
- **Route log order.** `nc`'s log is token-major (for each token, the 28 MoE blocks in block order); the pass
  produces block-major data: `--route-log` is written after the segment from the kept `ids[T][10]` of the 28 blocks
  (11 int32 per record, 1,232 B per token: 81 MB of host memory at 64K, or append per block and let `pf_cmp.py`
  reorder).

**P2 — mixer pass, every mb in order (causal order is required by the GDP / attention state):**

| # | 'M' (GDP) | '*' (attention) |
|---|---|---|
| 1 | `residual_batch(S_mb, read {c_mix.r, g_mix, X_mb})` | same |
| 2 | `gemm(wqkvg, X_mb, QKVG_mb [m][18432], m)` | `gemm(wqkv, X_mb, QKV_mb [m][4608], m)` |
| 3 | `gemm(wdb, X_mb, DB_mb [m][96], m)` | `gemm(idx_wkw, X_mb, IKW_mb [m][132], m)` |
| 4 | `gdp_prefill(gdp, QKVG_mb, DB_mb, Y_mb [m][1536], m, scr, bytes)` | if `p0+row0+m > idx_topk`: `layernorm(X_mb, attn_qn_w, attn_qn_b, XN_mb, m, H, idx_eps)` ; `gemm(idx_wq, XN_mb, IQ_mb [m][512], m)` else IQ = 0 |
| 5 | `gemm(wo, Y_mb, U_mb, m)` | `attn_prefill(att, QKV_mb, IKW_mb, IQ_mb|0, O_mb [m][4096], m, p0+row0)` ; `gemm(wo, O_mb, U_mb, m)` |

Then the FFN part of P2 by FFN type:

| FFN | calls |
|---|---|
| none | `residual_batch(S_mb, U_mb, 0, c_mix.w, c_mix.rho, -, 0)` |
| '-' | `residual_batch(S_mb, U_mb, 0, c_mix.w, c_mix.rho, {c_ffn.r, g_ffn, F_mb}, 1)` ; `ffn_batch(w1, w2, F_mb, FT_mb [m][12288], U2_mb, m, clamp)` ; `residual_batch(S_mb, U2_mb, 0, c_ffn.w, c_ffn.rho, -, 0)` |
| 'E' | `residual_batch(S_mb, U_mb, 0, c_mix.w, c_mix.rho, -, 0)` (mixer write only; f is read in P4) |

Layouts checked against the bricks: `gdp_prefill` takes exactly `gdp_step`'s `qkvg[M][C + H*dv]` (q | k | v channels,
then the gate logits; C = 16,896, + 1,536 = the 18,432 rows of `wqkvg`) and `db[M][H + H*R]` (decay 24 | beta 72 = the
96 rows of `wdb`), output y[M][1536] = the input of `wo`; bit-identical to M `gdp_step` calls; any M (chunks internal).
`attn_prefill` takes `attn_step`'s `qkv[M][heads*hd + 2*hd]`, `ikw[M][idx_dim + idx_heads]`, `iq[M][512]` (may be 0 when
`pos0+M <= idx_topk`; rows of a straddling mb are dense or sparse per row), appends at `pos0`, output `o[M][4096]`,
bit-identical (outputs, selections, cache bytes) to M `attn_step(.., B=1, ..)` calls. Computing iq for the dense rows
of a straddling mb is harmless (attnb reads iq only in sparse passes). The engine's sparse test is `pos+1 > idx_topk`
per token, i.e. identical. `layernorm` is one thread block per row (attn.cpp 997): row-independent of B.

**P3 — routed experts ('E' only).** Wait until every needed record of the block is staged (section 4), then for each
pexp chunk of C tokens `pexp_run(bank, R + t0*768, Z + t0*768, C, groups, n_groups, clamp, false)` with the chunk's
`pexp_route` groups (`group(e, slot_of[e])` or `rec = device address` for resident experts). `max_pairs = 10*C`: one
wave per call, and chunks PARTITION the TOKENS, so every token's 10 pairs are reduced in one sub-run in rank order:
`z = ((0 + w0 y0) + w1 y1) + ...` = ncref's order (`moe_routed`), independent of C. (The token engine sums its
GPU-slab experts and its CPU experts separately, z_g + z_c: a different fp32 order.)

[review] **Stale-slot hazard (silent wrong experts) — mandatory tag check.** Slot e of the bank holds expert e of the
PREVIOUS MoE block until the current block's record is staged into it, and `pexp_run` only dies on a slot that was
NEVER staged (`b->filled[slot]`, pexp.cpp 615: the flag is never cleared). A group queued before its `pexp_stage`
call — a lost read, a needed expert missing from the request list, an off-by-one in the needed set — would be
computed with the previous block's expert e and nothing would complain: text stays plausible, state is garbage.
The module keeps `slot_block[512]` (the MoE ordinal whose record was last staged into the slot, -1 at creation) and,
just before the first `pexp_run` of a block, dies unless `slot_block[e] == moe_ord` for every e with `count(e) > 0`.
Same rule for records given by address (`ExpertSource::device_record`): the address is looked up at P3 time, never
cached across blocks. Negative control 12 (7.4) proves the check and the comparison both see it.
P3 does not need a HOST wait for the copies: once every needed `pexp_stage` call has been ISSUED (all reads have
completed and been handed over), `pexp_run` orders itself behind them on the device (`stream_wait(cur,
staged_ev[s])`, pexp.cpp 630). Note the cost of that line: one `stream_wait` per used slot and per call, i.e. up to
512 per chunk call.

**P4 — FFN pass ('E' only), every mb:**

| # | call |
|---|---|
| 1 | `residual_batch(S_mb, read {c_ffn.r, g_ffn, F_mb})` (S after the mixer write of P2: the engine's f) |
| 2 | `ffn_batch(sw1, sw2, F_mb, FT_mb [m][4096], U2_mb, m, clamp)` (shared expert, 4096 hidden, FP8) |
| 3 | `rmsnorm_batch(Z + row0*768, lnorm, ZN_mb, m, 768, eps)` |
| 4 | `gemm(up, ZN_mb, RT_mb, m)` (3072 x 768, BF16) |
| 5 | `residual_batch(S_mb, RT_mb, U2_mb, c_ffn.w, c_ffn.rho, -, 0)` (ONE write of routed + shared, as the engine) |

**Final.** For the rows whose hidden is wanted: `residual_batch(S_mb, read {r_out, g_out, Hh_mb})` and copy the wanted
rows to the host (`h_out`). Logits are the caller's (`gemm(out, h)`, section 6): the module holds no head.
[review] For comparisons against the token engine the caller computes the logits with `gpu::mv(out, h, logits, B <= 4)`
— the reference's own product — not with `gemm` (section 5, "Head"): the head is then not a source of difference.

Why the shared expert is recomputed from S in P4 instead of being kept from P2: storing it costs 12 KB per token of
segment (0.8 GB at 64K); recomputing f costs one read pass (~0.1 us per token). Same for x / xs.

### 1.3 Differences from the engine, and the expected error

Allowed and present: fp32 summation ORDER only — (i) every dense product: GEMM = one sequential FMA chain per output
versus `mv` = 4 chains + warp trees (an earlier measurement: |gemm - mv| <= 7.4e-7 * sum|w x|, 1.3e-6 through the 12288-wide
FFN); (ii) z: rank order versus the engine's slab/CPU split. GDP, attention, residual passes, norms, routing function:
bit-identical given identical inputs. Expected end-to-end (fp32 caches, teacher-forced, 2-4K tokens): of the order of
the token engine's own A/A noise (max |delta logit| 1.0e-4, mean KL 6.8e-13 on T01 for a placement-only change,
an earlier measurement), a few times larger at most because (i) touches every product: predicted max |delta| <= 5e-4, mean KL
<= 1e-11. The exception is a routing near-tie: if the 10th and 11th keys of a (token, block) are closer than the key
error (~1e-6), the expert SET can differ; DESIGN §3 saw one such flip move a row's logits by 0.19. Acceptance in 7.3.

[review] This paragraph is right for contexts <= 2,048 (T01) and WRONG beyond, on three points that 7.3 now handles:
1. **The reference's own noise is ten times larger past 2,048 tokens.** The fp32 A/A of the token engine on T01+T02
   (3,917 ids, `--ram-gb` 11 against 14) is max |delta logit| 1e-3, max KL 2.6e-9, mean KL ~1e-12 (an earlier measurement (d),
   line 81) — not 1e-4. A fixed gate of 1e-3 on R2 sits exactly ON the reference's floor.
2. **A second discrete decision exists in the sparse regime: the indexer's top-2,048.** A selection at rank
   2,048 / 2,049 can flip under a score error of ~1e-7..1e-6 (an earlier measurement: 5 non-zero boundary gaps below 1e-6 in
   1,224 sparse rows, the smallest 3.0e-7). The engine's own long-context check allows it explicitly (check.h 98-103:
   a differing selection must be a near-tie, margin <= 1e-3 of max|score|, and the logits gate EXEMPTS the row and the
   256 rows after it, "the recurrent GDP state carries the change into the next rows, where it decays"). `pf_nc
   logits` records no selections, so on R2 such a flip cannot be followed nor attributed: the gate past 2,048 must be
   relative to a measured A/A pair, and the selection itself is checked against ncref (R0b, 7.3).
3. **A routing flip is not confined to its own token.** Its GDP state and cache rows carry it forward. "Every row
   without a routing difference in ITS OWN token" (old 7.3) would fail on the rows after a legitimate near-tie.
   Hence the follow mode of P1.
Order of magnitude of (i) on the keys: |gemm - mv| <= 7.4e-7 * sum|w x| on a logit, times sigmoid' <= 1/4: key
differences of 1e-7..1e-5. The A/A of the token engine (z order only) shows 0 set differences and 1-2 order
differences in 54,460 records on T01; expect a few order differences and 0-3 set differences from (i).

---------------------------------------------------------------------------------------------------------------------
## 2. Segment and micro-batch

- **Segment** (T tokens through all 40 blocks = one read of the dense weights, one pass over the 28 banks): as large
  as VRAM allows, capped at 65,536 (largest size the bricks were tested at: gemm M = 65,536, pexp T = 65,536,
  residual_batch 65,536 rows). Default `segment = 0` = automatic: the largest multiple of m with `plan(T, ctx_end) <=
  mem_free() - vram_reserve - 256 MB margin`, and at least m. A prompt of n > T tokens = ceil(n/T) segments in order;
  the cores carry the state; S, R, Z are per segment (streams are per token). Segment boundaries are the only
  checkpoints (a session is never saved mid-segment: state after the same token count in all 40 blocks).
- **Micro-batch** m (rows per call of the dense / element-wise / mixer kernels; bounds the scratch): default 2048
  (an earlier measurement: prefer >= 2048 rows; whole pass 238-252 us per token at 2048-4096 against 278 at 512). 4096 when VRAM
  is ample (+0.21 GB). The last mb of a segment is shorter.
- **pexp chunk** C (tokens per `pexp_run`): `min(T, 16384)` if it fits else 8192. Output slots 30,720 B per chunk token.
  [review] The tables of 3.2 are computed with C = min(T, 8192) (0.263 GB), which contradicts this default; C = 16,384
  costs 0.527 GB. Decide by measurement: an earlier measurement's block times are for ONE call over T tokens (5.2 us per token and
  block at 16K, 6.1 at 4K); a chunk of 8,192 lies between the two, so P3 at 64K with C = 8,192 is ~10 % slower than
  the 326 ms of the report. Default SET to `min(T, 8192)` until measured (it is what the VRAM tables assume); the
  results do not depend on it.
- [review] **Pacing (REQUIRED): at most 2 micro-batches of work queued ahead of the GPU.** After the kernels of each
  micro-batch (in P1, P2 and P4) the main thread records an event (`gpu::record`) and `gpu::flush()`es; before
  queueing micro-batch k+2 it waits for the event of micro-batch k — by POLLING (`event_done`, then service the I/O
  ring: hand completed reads to `pexp_stage`, recycle buffers whose `pexp_stage_done` holds, feed the reader), never
  by a blocking wait that would stall the staging. Reasons, each sufficient:
  (a) under WDDM work submitted later does not overtake work submitted earlier, on any stream (cuda.h "NO OVERTAKING
  BETWEEN SUBMISSIONS", measured on this machine for kernels; an earlier measurement measured only partial overlap of staging
  copies and products): a `pexp_stage` copy issued after the whole P2 of a block was queued runs AFTER it, the 214 MB
  ring fills in 48 ms, the SSD idles, and the "reads overlap P2" of section 4 does not happen. With 2 mbs in flight
  (~20 ms at m = 2048) a copy waits at most that long.
  (b) the queue would otherwise hold a whole block's P2 + P4 (0.5 s at 64K) on the GPU that drives the display;
  an earlier measurement: "the ingestion engine must place its own syncs (at least every ~0.5 s of queued work)"; pexp throttles
  itself to ~0.1 s for the same reason.
  (c) host memory for metadata and the routing stay bounded.
  Cost: one event query per micro-batch (~30 us). The window is `Options::inflight_mb` (default 2); the pinned ring
  must hold at least 3x the SSD bytes that arrive during the window (m = 4096: use 16 buffers).
- Results do not depend on T, m or C AT ALL (bit for bit) given the bricks' contracts: gemm per output independent
  of M / geometry; `*_batch` per row; gdp_prefill / attn_prefill == steps; pexp one sub-run per token; host routing per
  token; decode-once of packed matrices == plain BF16 bits. This is a TEST (7.2 T3), not an assumption.

Per-launch limits (200 ms rule) are inside the bricks and hold for any T: gemm splits M into launches of <= 2.5e11 flop
(~12 ms); gdp_prefill <= 4096 tokens per scan launch (1.9 ms measured); attn_prefill passes bounded by `score_bytes`
(32 MB = 8M (query, key) pairs); pexp launches <= 2^35 FMA (a few ms), reduction <= 1 GiB of slots (< 15 ms);
`residual_batch` 4.8 ms at 32K rows (we call it on m rows). `pexp_run` also throttles the host (<= ~0.1 s queued).

| brick | limit / scratch that matters here |
|---|---|
| gemm / gemm_ex / gemm_f32 | X 16-B aligned, ldx % 4 == 0; Y must not overlap X or W; packed-12: whole matrices only |
| residual_batch | u, u2 must not overlap S; out buffers distinct |
| gdp_prefill | scratch 88,320 B per token of chunk (own buffer, 1024 tokens = 90 MB; shared by all 32 cores, one stream). [review] 1024-token chunks are ~2 % slower than 4096 and 512 ~6 % slower (gdp.cpp 972): keep 1024. Call `gdp_prefill_variant(core)` for every core at load (the first `gdp_prefill` of a core otherwise blocks in NVRTC, an earlier measurement) |
| attn_prefill | scratch `attnb_scratch_bytes` (32 MB scores + passes + part buffers; ~0.1 GB, printed by `--dry-plan`). [review] measured 73.3 MB at Nano (an earlier measurement); my recomputation from attnb.cpp 429-432 with JMAX 32, NBLKMAX 64: 33.5 + 2.1 + 6.3 + 0.5 + 0.5 + 33.8 = 76.7 MB. The default `score_bytes` (32 MB) suits contexts up to 262,144 only (attnb.h) |
| layernorm (attn.h) | [review] one launch of m blocks, any m (attn.h 119-121); the indexer-query norm of a micro-batch is one call |
| pexp | `pexp_device_bytes_for(768, 4096, slots, 10*C)` = slots*3,342,336 + 134 MB rows + 32,160 B * C |
| route (host) | ~5-8 us per token single-threaded (estimate): 6 threads -> < 0.1 s per block at 64K, overlapped with P2 |

---------------------------------------------------------------------------------------------------------------------
## 3. Memory plan

### 3.1 Terms (decimal GB; per token in bytes)

| term | size | source |
|---|---|---|
| dense block weights, plain BF16 / FP8 | 5.572 GB | shapes: GDP 32 x 123.2 MB, attention 8 x 30.0, dense FFN 4 x 77.9, MoE 28 x 38.5 |
| dense block weights, packed-12 on | 4.572 GB | p12_row_bytes: 0.766 x BF16 for wqkvg, wo(GDP), gate_down, up; wdb, idx_wkw unpacked (< 2^20) |
| decode-once buffer (packed only) | 0.271 GB | largest block: wqkvg 226.5 + wo 18.9 + gate_down 15.7 + up 9.4 MB fp32 |
| output head (BF16 / packed) | 1.611 / 1.234 GB | NOT in the standalone peak: uploaded after the pass (section 5) |
| GDP cores (32) | 0.032 GB | S 24x64x128 + hist 16896x3 floats each |
| attention scratch (attn_create shared + attnb) | ~0.15 GB | attn.cpp 902-905, attnb.cpp 429 (exact value printed by `--dry-plan`) |
| gdp_prefill scratch | 0.090 GB | 1024 tokens x 88,320 B |
| mb arena | 104,832 B x m = 0.215 GB (m = 2048) | max over phases: GDP mixer x 12,288 + qkvg 73,728 + db 384 + y 6,144 + u 12,288 |
| expert bank: 512 slots | 1.711 GB | 512 x 3,342,336 (256-aligned already) |
| pexp rows in flight | 0.134 GB | 8192 x 4096 x 4 |
| pexp output slots + ring | 32,160 B x C | pexp.h (C = pexp chunk) |
| S + R + Z (segment) | 43,008 B x T | 36,864 + 3,072 + 3,072 |
| attention caches (context end) | 20,480 (fp32) / 5,184 (FP8) B x ctx | 8 blocks x 2,560 / 648 (attn.h), + 2 MB growth chunks |

Fixed part, packed: 4.572 + 0.271 + 0.032 + 0.15 + 0.090 + 0.215 + 1.711 + 0.134 = **7.18 GB**; plain: **7.91 GB**.

[review] Recomputed from the headers, independently of the figures above:
- block weights, plain: GDP 113,246,208 + 589,824 + 9,437,184 = 123.27 MB; attention (FP8 wqkv 14.60, wo 12.98, wq_b
  1.62; BF16 idx_wkw 0.81) = 30.01 MB; dense FFN 2 x (37,748,736 + 1,179,648) = 77.86 MB; MoE (BF16 gate_down 7.86, up
  4.72; FP8 sw1, sw2 12.98 each) = 38.54 MB; 32 / 8 / 4 / 28 of them = **5.575 GB** (table: 5.572, agrees).
- packed (row bytes `round16(cols + cols/2 + cols/32)` = 0.7656 of BF16): GDP 94.52 MB, MoE 35.59 MB -> **4.573 GB**.
- decode buffer 226.49 + 18.87 + 15.73 + 9.44 = 270.5 MB; mb arena 104,832 B/token (GDP phase is the maximum: the
  attention phase needs 74,256, the dense-FFN phase 86,016, the 'E' FFN phase 56,320, P1 14,336); bank 512 x
  3,342,336 = 1.711 GB; pexp rows `min(8192, rows_cap 10,922, max_pairs)` x 16,384 B = 134.2 MB; pexp outputs + ring
  30,720 + 1,440 = 32,160 B per chunk token; S + R + Z 43,008 B per token; GDP cores 32 x 0.99 MB. All agree.
Three terms are missing or understated in the table (corrected totals below 3.2):
1. **Progressive caches over-commit.** An array grows by 2 MiB steps until it holds 32 MiB, then by 1/8 of what is
   committed rounded down to 2 MiB (attn.cpp 827-843, `arr_grow`; simulated for the sizes below). At 65,536 rows a
   fp32 core commits 66 + 66 + 32 = 164 MiB for 160 MiB of rows (8 cores: 1.376 GB instead of 1.342, +0.034 GB); an
   FP8 core commits 36 + 10 = 46 MiB for 40.5 MiB (8 cores: 0.386 GB instead of 0.340, +0.046 GB). For FP8 the 2 MiB
   rounding of two small arrays already costs +0.02..0.03 GB at 2K-32K. General bound per array: max(2 MiB, 12.5 %),
   i.e. the term is "rows + up to 12.5 %", not "+ 2 MB chunks"; a context that is not a power of two pays up to one
   step per array (24 arrays fp32, 16 FP8).
2. **Compiled kernels** (gemm kinds x 4 configs, residual arities, pexp, gdp_prefill, attnb, decode) take device
   memory that is never returned (`warm_up` in main.cpp calls `ensure_free` for exactly this). Unknown here:
   `mem_free()` before and after the warm-up token gives it; the plan must be computed after the warm-up (section 5
   says so) and print this term.
3. **`attn_create` shared scratch**: `NC_MAX_B * max_ctx * 4` B of scores + 4 x 64 x 4,128 floats (attn.cpp 902-905)
   = 4.2 + 4.2 MB at `--ctx 262144`; inside the 0.15 GB allowance (attnb 0.077 + this 0.008 = 0.085 GB real).

### 3.2 Peak VRAM of the standalone program (first segment, ctx_end = T, m = 2048, C = min(T, 8192))

| T | S+R+Z | pexp out | caches fp32 / FP8 | **total packed, fp32 / FP8** | total plain, fp32 / FP8 | left of ~14.5 GB, packed fp32 / FP8 |
|---|---|---|---|---|---|---|
| 2,048 | 0.088 | 0.066 | 0.042 / 0.011 | **7.38 / 7.34** | 8.11 / 8.07 | 7.1 / 7.2 |
| 4,096 | 0.176 | 0.132 | 0.084 / 0.021 | **7.57 / 7.51** | 8.30 / 8.24 | 6.9 / 7.0 |
| 16,384 | 0.705 | 0.263 | 0.336 / 0.085 | **8.48 / 8.23** | 9.21 / 8.96 | 6.0 / 6.3 |
| 32,768 | 1.409 | 0.263 | 0.671 / 0.170 | **9.52 / 9.02** | 10.25 / 9.75 | 5.0 / 5.5 |
| 65,536 | 2.819 | 0.263 | 1.342 / 0.340 | **11.60 / 10.60** | 12.33 / 11.33 | 2.9 / 3.9 |

"~14.5 GB" = mem_free at start (15.3-15.7 GB, the screen takes 0.4-1 GB) minus the 1 GB reserve. C = 16,384 adds 0.26
GB at T >= 16K. A later segment at context end ctx > T pays the caches of ctx, not T (256K FP8 = 1.36 GB, 256K fp32 =
5.37 GB: fp32 caches are not viable beyond ~128K with 64K segments). Every term is re-measured at the
first run (`--dry-plan` prints the plan; the run prints `mem_free()` after every allocation and dies with a message if
less than `vram_reserve` would remain — this also covers the risk of a spill into shared GPU memory, since nothing is
allocated without the check).

[review] Peaks with the memory the caches really commit (packed, m = 2048, C = 8192; fp32 / FP8 caches; contexts that
are exact powers of two, so the fp32 arrays below 64K round to nothing), my own sums:

| T | 2,048 | 4,096 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|---|
| table above | 7.38 / 7.34 | 7.57 / 7.51 | 8.48 / 8.23 | 9.52 / 9.02 | 11.60 / 10.60 |
| with the committed cache sizes | 7.38 / 7.36 | 7.57 / 7.54 | 8.48 / 8.26 | 9.52 / 9.05 | 11.63 / 10.65 |
| plus C = 16,384 (+0.264) | — | — | 8.74 / 8.52 | 9.78 / 9.31 | 11.89 / 10.91 |

plus the compiled-kernel term (to be measured). The arithmetic of the original table is otherwise right (I re-added
every row). Two corrections to the text:
- **The caches must be committed BEFORE the pass, not grown inside it.** With `grow = true`, `attn_begin_append`
  (inside `attn_prefill`) commits memory in the middle of a block and dies if it does not fit (no hook in the
  standalone program). `Prefill::run` first calls `attn_reserve(core, pos0 + n)` for the 8 cores (all segments of the
  request), then sizes the segment with what is left. The standalone program also calls
  `attn_set_alloc_headroom(vram_reserve)` (default headroom is 0: a growth step could otherwise eat the 1 GB reserve;
  the engine does it at engine.cpp 294).
- **`mem_free()` does not see a spill into shared GPU memory** ("dedicated 14,094 MB, shared 238 MB" in
  one log). Checking before every allocation bounds what WE ask for; it does not prove the driver did not place it in
  shared memory. Keep the check, and print `mem_total() - mem_free()` against the sum of our allocations at the end
  of the first run: a gap means spill or foreign use. Open (not solved by this design).

### 3.3 What remains for the generation engine's expert slab (integrated product)

In the integrated product the dense weights are the engine's (packed, head resident, `vram_dense` = 6.13 GB measured
incl. head and scratch) and the prefill adds everything else of 3.1: total = table packed + 1.23 (head) + ~0.1.

| T | slab during ingestion, fp32 / FP8 caches | slots (3,342,336 B) |
|---|---|---|
| 2,048 | 5.8 / 5.8 GB | ~1,730 |
| 16,384 | 4.7 / 4.9 GB | ~1,400 / 1,480 |
| 32,768 | 3.6 / 4.1 GB | ~1,090 / 1,240 |
| 65,536 | 1.6 / 2.6 GB | ~470 / 770 |

(generation runs with ~2,249 slots = 7.0 GB.) Experts of the slab can be read by pexp IN PLACE (`PexpGroup::rec =
slab_slot_ptr`, no copy), so the 512-slot bank only needs slots for the needed experts NOT in the slab: with a large
slab, the bank shrinks (section 8, open question 6). Streams in pinned RAM with a sliding VRAM window are NOT
adopted for the standalone engine: 64K segments fit, and P9 costs 2.95 MB of PCIe traffic per token (+15-25 %). It
remains the option if the arbitration must keep the slab above ~1,500 slots during 64K ingestion.

[review] The slot counts above are optimistic by ~60-100 slots: the engine's measured dense VRAM is 6.13 GB for
4.573 + 1.234 = 5.81 GB of packed weights, i.e. 0.32 GB of engine scratch, first cache chunks and kernels that stay
resident during ingestion (the table adds "~0.1"), and the prefill's own compiled kernels come on top. The ORDER of
magnitude stands (about 1,650 / 1,330 / 400-700 slots at 2K / 16K / 64K). What the arbitration really needs from
this section is the function, not the table: `Prefill::plan(n, pos0)` must return the bytes this module will allocate
(segment buffers + bank + pexp + arena + decode buffer + scratch), EXCLUDING the caches (the engine commits them) and
the weights (the engine's), so that the engine can call `ensure_free(plan.vram_total + reserve)`.
The smallest footprint (integrated, T = m = 2,048) is 0.27 (decode buffer) + 0.09 (GDP scratch) + 0.08 (attention
scratch) + 0.215 (arena) + 0.134 (pexp rows) + 0.066 (pexp outputs) + 0.088 (S + R + Z) = ~0.94 GB, plus one 3.34 MB
bank slot per needed expert that is NOT resident in the slab (arena and SSD records must be staged).

### 3.4 Host RAM

Pinned: SSD ring 8 x 26.7 MB = 214 MB; logits LGH 2,048 B x T (134 MB at 64K); pexp metadata ring 1,440 B x C (24 MB);
embedding staging m x 12 KB (25 MB). Pageable: routing [T][10] ids + weights + keys-16 (~1 KB/token kept per block only),
`expert_locs` tables, h_out rows; transient at load: one `BlockHost` at a time (< 0.5 GB) and the head (1.6 GB) at the
end. Peak ~2.5 GB: the program refuses to start unless 2.5 + 3.5 = 6 GB are available (FreePhysicalMemory).
[review] Add: the kept routing for `--route-log` / tier feeding (1,232 B per token: 81 MB at 64K), the reference
route log in follow mode (same size), `PexpRouting` (12 B per pair: 2 MB per 16K-token chunk); with `read_ahead` the
ring grows to one bank (1.71 GB pinned): peak ~4.2 GB, start check 7.7 GB. With `--logits-out` the logits rows go to
the file as they are computed (never more than one batch of rows in memory: 1 MB per row). The reference runs
(`pf_nc`, `--ram-gb 14`) need 17.5 GB available and are never resident at the same time as pf_prefill (one lock
section each).

---------------------------------------------------------------------------------------------------------------------
## 4. Reading the experts

### 4.1 Facts (measured here)

`tools/pf_banklayout.py` (safetensors headers): every trunk MoE layer stores its 512 experts as 512 contiguous records
of 4 tensors (w1, w1 scales, w2, w2 scales: the canonical record), 1.711 GB per layer, **in LEXICOGRAPHIC name order**
(experts 0, 1, 10, 100, 101, ...), and **one bank (`layers.32`) straddles shards 1 and 2** (file order 00001/00002); the
MTP bank straddles shards 3 and 4. So: plan reads by FILE OFFSET (from `expert_locs`), never by expert id, and allow a
bank in two files.

`tools/pf_needset.py` on the teacher-forced route log of T01 (`build\bk\prec\T01\ref.route`, 1,945 tokens) and on a
653-token generation log (`build\cs\cs_code1.rlog`): distinct experts per block within windows of T consecutive tokens.

| T | 16 | 64 | 128 | 256 | 512 | 1,024 | 1,945 |
|---|---|---|---|---|---|---|---|
| T01: mean over blocks (min / max) | 58 (30 / 126) | 126 (55 / 302) | 171 (75 / 395) | 210 (95 / 451) | 246 (122 / 483) | 280 (148 / 496) | 306 (173 / 502) |
| share of the bank | 11 % | 25 % | 33 % | 41 % | 48 % | 55 % | 60 % |
| cs_code1 (653 tokens) | 73 | 156 | 206 | 260 | 315 | — | (653: 338 = 66 %) |

Routing is strongly skewed and some blocks use a third of their bank over 2K tokens while others use almost all of it.
Beyond 1,945 tokens nothing is measured; the plan extrapolates ~65 % at 4K, 75-95 % at 16K, 85-100 % at 64K (a long
prompt mixes topics). pf_prefill logs the needed count per block and segment, which replaces these guesses.

[review] Both facts re-measured (layout: `pf_banklayout.py` on the shard headers — 28 trunk banks + MTP, all in
lexicographic id order, `layers.32` in shards 00001 + 00002, MTP in 00003 + 00004; needed set: `pf_needset.py` on
`ref.route` reproduces the T01 row to the digit). "Beyond 1,945 tokens nothing is measured" is not true: a 3,069-token
route log exists, `build\cs\cs_long1.rlog` (a conversation: prompt + generated text), and it needs MORE than T01:

| T | 16 | 64 | 128 | 256 | 512 | 1,024 | 1,536 | 3,069 |
|---|---|---|---|---|---|---|---|---|
| cs_long1: mean over blocks (min / max) | 71 (46 / 122) | 145 (70 / 269) | 190 (91 / 354) | 241 (122 / 431) | 287 (155 / 473) | 336 (204 / 498) | 365 (238 / 509) | 396 (284 / 510) |
| share of the bank | 14 % | 28 % | 37 % | 47 % | 56 % | 66 % | 71 % | 77 % |

So plan with 55-66 % at 1K, 60-77 % at 2-3K, ~80 % at 4K and 90-100 % from 16K on (the assignment's "at 16K nearly
all 512"), not 65 % at 4K. Consequence for section 4.4: from ~8K tokens the next block's needed set is "almost the
whole bank" and needs no prediction.

### 4.2 Scheme (version 1)

- **What is read**: exactly the needed set N_b of the segment (all 512 when they are all needed). No separate
  "whole bank" mode: needed records are sorted by (shard, offset) and ADJACENT records are coalesced into one read of
  at most 8 records (26.7 MB), so a fully needed bank is read as 64 sequential 26.7 MB requests, a sparse set as
  record-sized requests. The crossover question disappears: every request is >= 3.34 MB, which the SSD serves at its
  sequential rate with 2-4 requests in flight (tier.h: "the SSD saturates at 2 in flight"; load_initial 4.1-4.7 GB/s).
  Gap filling (reading an unneeded neighbour to merge two runs) never pays at 0.74 ms per record.
- **When**: progressively during P1. As each mb's routing completes on the host, its newly needed experts are queued
  (sorted within the batch). Reads therefore start ~1 mb after the block starts and overlap the whole of P2.
- **How**: one I/O thread (pf_io.cpp, the tier.cpp pattern: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, one handle
  per shard, sector-aligned superset reads of 4096 B, offsets of the record inside the aligned buffer), 2 requests in
  flight (tunable 1-4), into a ring of 8 pinned buffers of 26.7 MB + 8 KB.
- **Staging**: the MAIN thread (a PexpBank is single-threaded) polls completed buffers between the kernels it queues
  (after every mb of P2, between pexp chunks) and calls `pexp_stage(bank, slot, ptr)` per record (bank copy stream,
  39-45 GB/s); a buffer returns to the ring when `pexp_stage_done` holds for its slots. Slot = expert id within the
  current block (512 slots); a staging into a slot waits on the device for the previous block's run that read it
  (pexp dependency tracking), so no explicit fence is needed.
- **Integrated sources** (ExpertSource, section 6): an expert resident in the slab is not read (group `rec` =
  `slab_slot_ptr`); one in the RAM arena is converted to canonical into a ring buffer by the tier manager; only the
  rest goes to the SSD. Standalone: SSD only.
- `gpu::flush()` after queueing each mb (WDDM batches launches, engine.cpp gpu_flush) so the GPU runs while the host
  waits for reads.

[review] Corrections to the scheme:
- **"Reads overlap the whole of P2" holds only with the pacing of section 2.** As written ("polls completed buffers
  between the kernels it queues"), the main thread queues the P2 of every micro-batch within a few milliseconds —
  before the first read has completed — and then has nothing left to poll between; the copies it issues later run
  behind everything already submitted. The poll must live inside the pacing wait.
- **Staging is not free.** 512 records from pinned memory take 37-42 ms (39-45 GB/s, an earlier measurement), and staging +
  products overlapped only partially there (46-51 ms for 26 + 40). Budget up to 40 ms per fully needed bank,
  i.e. up to 1.1 s per pass, on top of section 4.3.
- **Short read at the end of a shard.** The sector-aligned superset of the LAST record of a file reaches past EOF and
  the file system cuts the read short (tier.h 107). Whether a trunk record is the last data of its shard was not
  checked here (the part of `layers.32` stored in shard 00001 is the candidate); the reader must not depend on it:
  accept `bytes_read >= record_end - aligned_start`, never require the full aligned length. U4 gets this case.
  Coalescing never crosses a file boundary.
- **Record size and alignment.** 3,342,336 = 816 x 4,096, but record offsets are not sector-aligned (the header
  length is arbitrary): a run of k records is read as `[floor(off, 4096), ceil(off + k * rec, 4096))`, at most
  8 KB more than its records, and the record pointers handed to `pexp_stage` are unaligned offsets inside the
  pinned buffer (fine for `upload_async`).
- **Ring bookkeeping.** A buffer holds up to 8 records staged into 8 different slots; it returns to the ring when
  ALL of them report `pexp_stage_done`. With `slot_block[]` (P3) updated at `pexp_stage` time.
- **SSD rate.** tier.h's sustained figure for 3.34 MB reads is 4.2-4.4 GB/s over 46 GB (16 in flight), 4.4-4.5 GB/s
  with 2 in flight on short runs: use 0.74-0.80 ms per record, not 0.742.
- **Two handles per shard.** The embedding rows are read through `Checkpoint::read_bytes` (buffered) while pf_io
  holds unbuffered overlapped handles on the same files (as the tier manager does): allowed, no sharing violation.

### 4.3 Time budget per MoE block (GDP mixer; derived, NOT measured end to end)

Compute per token per 'ME' block: dense mixer 4.6 us (123 MFLOP at 27 TFLOP/s) + GDP 0.75 + MoE dense 2.3 (63 MFLOP) +
element-wise ~0.6; experts from an earlier measurement (wall per block: 10 / 25 / 85 / 326 ms at 1K / 4K / 16K / 64K). SSD 4.5 GB/s =
0.742 ms per record. v1 timeline per block: P1 (+ routing) -> [P2 mixer || reads] -> P3 pexp -> P4.

| T | P1+route | P2 (mixer) | needed (est.) | reads | P3 pexp | P4 | block | exposed reads |
|---|---|---|---|---|---|---|---|---|
| 1,024 | ~1 ms | 5.4 ms | 280 (55 %, measured) | 208 ms | 10 ms | 3 ms | ~222 ms | 203 ms |
| 4,096 | ~3 ms | 22 ms | ~333 (65 %) | 247 ms | 25 ms | 11 ms | ~286 ms | 225 ms |
| 16,384 | ~8 ms | 87 ms | 384-512 | 285-380 ms | 85 ms | 45 ms | 420-520 ms | 200-290 ms |
| 65,536 | ~25 ms | 340 ms | 435-512 | 323-380 ms | 326 ms | 180 ms | ~870 ms | 0-40 ms |

Whole prompt = T x ~450 us of computation (6.77 GFLOP dense at ~27 TFLOP/s + experts + GDP + attention + element-wise)
+ 28 x exposed reads: **1K: ~6.2 s (~165 tokens/s); 4K: ~8.1 s (~500); 16K: 13-15 s (1,100-1,270); 64K: ~30 s
(~2,150)**. Prompts below ~8K tokens are READ-BOUND in the standalone program whatever the GPU does: the 1,000 tokens/s
target is reached there only with the slab / RAM arena as expert sources (integration) — a short prompt's needed
experts are mostly the hot ones that the tier manager keeps resident. Beyond 64K, segments repeat the bank reads
(~10 s per pass, hidden under ~30 s of compute) and attention grows (35 us per layer-token at 262K: ~+280 us per token).

[review] **Budget recomputed from the kernels' measured times — the totals above are 15-25 % optimistic.** "T x ~450 us" leaves
out the attention cores (the assignment's figure is "~450 us + attention") and the staging copies, and the 4K / 16K
rows assume fewer needed experts than the logs show. Per token, m = 2048, fp32 caches, prompt from position 0:

| term | 1K | 4K | 16K | 64K | source |
|---|---|---|---|---|---|
| dense GEMM (6.77 GFLOP: 32 x 123.3 + 8 x 57.4 + 4 x 151.0 + 28 x 62.9 MFLOP) | ~265 us | 250 | 250 | 250 | an earlier measurement, host clock: 252 us at M = 2048, 288 at 512 |
| routed experts, 28 blocks | 282 | 172 | 145 | 139-157 | an earlier measurement: 10.3 / 25.2 / 85 / 326 ms per block (64K: + ~10 % with C = 8192) |
| GDP cores, 32 layers | 24 | 24 | 24 | 24 | 0.75 us per layer-token |
| attention cores, 8 layers, mean over the prompt | ~50 | ~45 | ~65 | ~90 | an earlier measurement, fp32: 5.1 us per layer-token up to 2K, 11.2 at 16K, 17.3 at 64K (marginal, at the END of the context); FP8 ~15 % less |
| element-wise passes (5 per 'E' block, 3 per 'M-', 2 per 'M') | ~22 | ~22 | ~22 | ~22 | an earlier measurement: 4.8 ms per 32,768 rows for write + 2 reads |
| **computation** | **~640 us = 0.66 s** | **~515 us = 2.1 s** | **~505 us = 8.3 s** | **525-545 us = 34.4-35.7 s** | |

Reads, v1 (only the P2 of the same block hides them; P2 = 5.6 us per token for 'ME', 8-14 us for '*E'; record = 0.74-
0.80 ms):

| T | needed per block | read time per block | exposed, 28 blocks | staging not hidden | **total** | **tokens/s** |
|---|---|---|---|---|---|---|
| 1,024 | 280-336 (measured) | 207-269 ms | 5.6-7.3 s | ~0 (GPU idle while reading) | **6.3-8.0 s** | **130-165** |
| 4,096 | 333-435 (65-85 %) | 246-348 ms | 6.2-9.0 s | ~0 | **8.3-11.1 s** | **370-495** |
| 16,384 | 460-512 | 340-410 ms | 6.3-8.3 s (ME 250-318 ms x 20, *E 166-236 ms x 8) | ~0.3 s | **14.9-16.9 s** | **970-1,100** |
| 65,536 | ~512 | 380-410 ms | 0.3-0.9 s | ~1.0 s (GPU never idle) | **35.7-37.6 s** | **1,740-1,835** |

So: v1 does NOT clearly reach 1,000 tokens/s at 16K (the SSD is busy 340-410 ms of every ~570 ms block and idle the
rest), and 64K is ~1,800 tokens/s, not 2,150. The lower bound for 16K with a never-idle SSD is max(8.3 s of
computation, 9.6-11.4 s of reads) = ~11-12 s (1,370-1,490 tokens/s): that is what section 4.4 buys, and it is
required for the 16K target. The read-bound verdict for prompts under ~8K stands.
All of this is DERIVED; the first runs must print, per block: needed count, read time, P1 / P2 / P3 / P4 time, time
the main thread waited for reads, SSD idle time.

### 4.4 Version 2 (only if v1 measurements show the gap): cross-block read-ahead

After P1 of block b, predict block b+1's needed set exactly as the engine's lookahead does (one extra read pass with
b+1's shortcut constants on the streams entering b, then b+1's gate rows; union over the segment of the top-16 per
token: per-token top-16 recall was 81-88 % in generation, the union over thousands of tokens is near-complete) and read
it into SPARE slots (P = 512 + X slots; X from section 3.2's "left" column) while P3/P4 of b run. Expected at 16K:
exposed reads 200-290 -> 70-150 ms per block (1,420-1,740 tokens/s). Needs: staging between pexp chunks (pexp_run
blocks the host up to the chunk's duration; the 214 MB ring covers ~48 ms of SSD), a slot map per block.

[review] **Simpler read-ahead, recommended as the FIRST extension (and needed for the 16K target, see the budget of
4.3): no prediction, a host-side bank.** From ~8K tokens a block needs 85-100 % of its bank (4.1), so the next MoE
block's bank can be read WHOLE, in file order, while the current block computes — exactly what the assignment's
constraint 4 suggests ("the next block's bank can be read ahead when the segment is large"). Where it goes: not
spare VRAM slots but the pinned ring itself, enlarged to one bank (64 buffers of 26.7 MB = 1.71 GB of pinned RAM;
the standalone program has the RAM: 2.5 -> 4.2 GB, start check 7.7 GB). The reader runs ahead into block b+1's
records as soon as block b's requests are done; the records wait in pinned RAM. When P1 of b+1 has routed, the
main thread stages the NEEDED ones into the slots (never earlier than the queueing of block b's last `pexp_run`:
pexp orders each copy behind the run that last read the slot through `stream_wait(copy, used_ev[slot])`, which
refers to the `record()` made by that run, so the staging call must come AFTER the run was queued — cuda.h "ORDER
OF THE CALLS"; P1 of b+1 is queued after P4 of b, so the order holds by construction), appends the few needed
experts not yet requested, and drops unneeded records unstaged (<= 15 % of the bytes at 16K). Rule: read ahead only when the previous
MoE block needed >= 80 % of its bank (a 1K-4K prompt keeps exact needed-set reads). Expected: the SSD never idles,
16K = max(8.3 s, 10.6-11.4 s) + ~0.5 s = ~11-12 s (1,370-1,490 tokens/s); 64K unchanged. The top-16 prediction
above then only matters between ~2K and ~8K, where the standalone program is read-bound anyway and the integrated
product has the slab and the arena: build it last, if at all.
Open question 9 (pexp_run blocks the host while it throttles: 51-53 ms at T = 16K, 293 ms at 64K) applies here: with
C = 8,192 a call blocks ~25 ms at a time, during which nothing is staged; the enlarged ring absorbs it.

---------------------------------------------------------------------------------------------------------------------
## 5. Weights (standalone program)

- Loading mirrors `Engine::Engine` (engine.cpp 307-392): `load_block(ck, b)` one block at a time, `gpu::mat_upload` of
  every `HostMat`, `upload_f32` of the gains, `gdp_create(cfg, conv, negA, dt_bias, onorm)`, `attn_create(cfg, qn_w,
  qn_b, kn_w, kn_b, max_ctx, AttOpts{fp8, fp8_query, grow = true})`, the same shape checks (copied, they are the
  contract), `rbias` kept on the host. Code in `src/prefill/pf_load.cpp`, compiled against the snapshot (`load/*`,
  `gpu/linear`, `gdp`, `attn`).
- **Packed-12: ON by default** (`--pack12 on|off`, `linear_set_pack12`), with **decode-once**: at the start of each
  block in each segment, `mat_decode_f32` of the block's packed matrices into one 271 MB buffer (wqkvg | wo | gate_down
  | up), then `gemm_f32` on the decoded views. Reasons: saves 1.0 GB of block weights (+0.27 GB buffer: net 0.73 GB);
  decode costs 0.45 ms for the largest matrix (~16 ms per segment for all), against 15-20 % slower GEMMs on the fly
  (an earlier measurement); results are BIT-IDENTICAL to plain BF16 (gemm.h), so `--pack12 off` must give the same bits (test T4);
  and the integrated engine runs packed, so the module must accept packed Mats anyway. Row-range views (GATE / DOWN)
  are taken on the decoded matrix. FP8 matrices and small BF16 ones are used as uploaded (decode-once does not pay).
- **Head**: not uploaded during the pass. Wanted hidden rows are kept on the host (12 KB each). After the last segment
  the bank, arena and pexp scratch are freed, `load_head` + `mat_upload(out)` (packed or not by `--pack12-head`,
  default OFF for validation runs so that the head sums like the reference's plain `mv`), then `gemm(out, H_rows, L,
  256 rows at a time)` -> 256 MB device, download, write. The final logits of an ingestion = the last row.
- **Embeddings** stay on the host: `read_embedding` per unique id (8 threads). Not the whole table (1.6 GB).
- Warm-up: one token through all blocks, then `gdp_reset` / `attn_reset` (as `nc`'s warm_up), so NVRTC compilation
  is not timed; the plan is computed after it.

[review] Additions to this section:
- **Head for validation runs: `--head mv` (default when `--logits-out` is given), `--head gemm` otherwise.** The
  reference computes `logits = mv(out, h)` (4 FMA chains + warp trees); `gemm(out, h)` is one sequential chain and
  differs by up to 7.4e-7 x sum|w h| per logit (an earlier measurement) — the same size as the reference's whole A/A floor on
  T01 (1e-4). With `gpu::mv(out, h_row, logits, B = 1)` — the engine's exact call (engine.cpp 765; the mv kernels are
  compiled per B, so B = 1 it is) — on the uploaded plain-BF16 head (linear.h, snapshot; 1.95 ms per row: 3.8 s for
  1,945 rows, synchronise every ~50 rows) the head contributes NOTHING to the difference, and what is compared is
  the hidden state, which is what the state depends on. `--head gemm` stays for speed tests and gets its own check
  (T7: gemm head against mv head on the same h, <= 1e-4 absolute).
- **The per-matrix test for decode-once is `mat_is_p12(W)`**, not the `--pack12` switch: with packing on,
  `mat_upload` falls back to plain BF16 for a matrix with more than 1/64 exceptions (linear.h), and the engine's
  own Mats (integration) are packed or not matrix by matrix. A plain matrix takes row-range `Mat` views; a packed
  one is decoded and takes `MatF32` views. `gemm` on a packed matrix would be CORRECT but not bit-identical to the
  plain product (exceptions added last, gemm.h): never mix the two paths for one matrix inside a run (T4).
- **Cores:** `gdp_create` default geometry, exactly as the engine (the bits of `gdp_step` / `gdp_prefill` depend on
  the core's row geometry, an earlier measurement); `gdp_prefill_variant(core)` for every core at load (pre-compiles).
  `attn_create(..., max_ctx = --ctx, AttOpts{fp8, fp8_query, grow = true, chunk_bytes = 0})`,
  `attn_set_alloc_headroom(vram_reserve)`, and `attn_reserve` for the whole request before the pass (3.2).
- **Warm-up covers every kernel?** gemm compiles the 4 tile configurations of a kind at its first plan (gemm.cpp
  `plan_impl`), the residual arities are those of a normal pass, pexp / attnb / gdp_prefill are one module each
  (the sparse-regime kernels of attnb are in the same module as the dense ones), so one token through the 40 blocks
  compiles everything EXCEPT what only a multi-row or packed run uses: check with a second, timed 2-token run that
  no `compile` happens (print a line whenever `gpu::compile` is entered after the warm-up).
- **Embedding rows:** BF16 -> fp32, no scaling (dense.cpp 580-590), bit-identical to the engine's by construction
  (same function). The shards are read unbuffered: `EmbeddingRows` (dense.h) keeps the rows read so far in the pass
  and reads the new ones of a segment together, about 5,000 for 65,536 tokens of text.

---------------------------------------------------------------------------------------------------------------------
## 6. Interfaces

### 6.1 `src/prefill/prefill.h` (sketch)

```cpp
#pragma once
#include <functional>
#include "../gpu/gemm.h"
#include "../gpu/gdp.h"
#include "../gpu/attnb.h"
#include "../gpu/pexp.h"
#include "../load/ckpt.h"
#include "../load/dense.h"

namespace nc::prefill {

// Device handles of one block, NOT owned (pf_prefill's loader or, later, the Engine's own Blk).
struct BlockRef {
    BlockSpec spec;
    ConnConst c_mix{}, c_ffn{};
    f32 r_sc[3] = {0, 0, 0};
    gpu::dptr g_mix = 0, g_ffn = 0, g_sc = 0;                // RMSNorm gains [dim]
    gpu::Mat wqkvg{}, wdb{}, wo{};                           // 'M' (wo also for '*')
    gpu::GdpCore* gdp = nullptr;
    gpu::Mat wqkv{}, idx_wq{}, idx_wkw{};                    // '*'
    gpu::AttCore* att = nullptr;
    gpu::Mat w1{}, w2{};                                     // '-'
    gpu::Mat gate_down{}, up{}, sw1{}, sw2{};                // 'E'
    gpu::dptr lnorm = 0;                                     // routed_expert_norm [latent]
    const std::vector<f32>* rbias = nullptr;                 // host router biases (empty = none)
};
struct ModelRef { const ModelConfig* cfg = nullptr; std::vector<BlockRef> blk; f32 r_out[3]; gpu::dptr g_out = 0; };

// Where canonical expert records (expert_bytes(cfg) bytes) come from besides the SSD.
struct ExpertSource {
    virtual ~ExpertSource() = default;
    virtual gpu::dptr device_record(int moe_ord, int e) { return 0; }          // resident in VRAM, read in place
    virtual bool host_record(int moe_ord, int e, u8* pinned_dst) { return false; }   // copied from RAM
};

struct Options {
    int segment = 0;               // tokens per segment, 0 = largest that fits (<= 65536)
    int micro = 2048;              // rows per micro-batch
    int pexp_chunk = 0;            // tokens per pexp_run, 0 = automatic (section 2)
    bool decode_packed = true;     // decode-once of packed-12 matrices per block and segment
    size_t vram_reserve = (size_t)1 << 30;
    int io_inflight = 2, io_run_records = 8, io_buffers = 8;
    int route_threads = 6;
    int fault = 0, fault_block = -1;   // negative controls (7.4); 0 in production
    bool verbose = true, profile = false;
    // [review]
    int inflight_mb = 2;           // pacing: micro-batches queued ahead of the GPU (section 2); >= 1
    bool read_ahead = false;       // 4.4: whole next bank into the (enlarged) pinned ring when the previous MoE block
                                   // needed >= read_ahead_min of its bank
    double read_ahead_min = 0.8;
    float follow_tol = 2e-5f;      // routing follow mode (Request::follow_ids): largest key gap that is followed
};

struct Request {
    const i32* ids = nullptr; int n = 0;      // the tokens at positions pos0 .. pos0+n-1
    int pos0 = 0;                             // must equal attn_len of every attention core (checked)
    const int* h_rows = nullptr; int n_h = 0; // ascending positions relative to pos0 whose final hidden h is wanted
    f32* h_out = nullptr;                     // [n_h][dim] host
    // optional, called per MoE block and segment, rows t0..t0+nt-1: ids[nt][top_k] (rank order),
    // keys16[nt][16] / ids16[nt][16] (largest 16 routing keys, for near-tie analysis)
    std::function<void(int block, int t0, int nt, const i32* ids, const i32* ids16, const f32* keys16)> on_route;
    u32* expert_counts = nullptr;             // [n_moe][n_experts], += routed pairs of the request (tier feeding)
    // [review] validation only: reference routing to follow through near-ties (section 1.2 P1), [n][n_moe][top_k]
    // token-major (a reference --route-log without its warm-up records and block fields); null in production
    const i32* follow_ids = nullptr;
    // [review] validation only: called per attention block and micro-batch with the index lists of the sparse rows
    // (attnb_dbg_capture_sel; positions relative to 0, idx_topk per row) -> T1 "sel", R0b
    std::function<void(int block, int t0, int nt, const i32* sel)> on_select;
};

struct Plan {                                 // sizes for one segment; terms as in section 3.1
    int segment = 0, micro = 0, pexp_chunk = 0, n_segments = 0;
    size_t vram_total = 0, pinned = 0;
    std::vector<std::pair<std::string, size_t>> terms;
};

struct Stats {
    double sec_total = 0, sec_p[5] = {};      // embedding, P1+route, P2, P3 (incl. wait for reads), P4
    double sec_wait_reads = 0, sec_route_host = 0, sec_decode = 0;
    u64 bytes_read = 0, records_read = 0, records_resident = 0;
    std::vector<int> needed;                  // [segments * n_moe] needed experts per block and segment
    size_t vram_peak = 0;
    // [review]
    double sec_ssd_idle = 0, sec_staging = 0; // reader with nothing to read while the pass was running; copy time
    u64 followed_set = 0, followed_order = 0, route_mismatch = 0;   // follow mode (0 in production)
    size_t vram_min_free = 0;                 // smallest gpu::mem_free() seen (must stay >= vram_reserve)
};

class Prefill {
  public:
    Prefill(const Checkpoint&, const ModelRef&, ExpertSource* src /* may be null */, const Options&);
    ~Prefill();                                 // frees every buffer it allocated (never the model's)
    Plan plan(int n, int pos0) const;           // no allocation; also used by the engine's arbitration
    void run(const Request&, Stats* = nullptr); // dies with a message on any violated assumption
};

} // namespace nc::prefill
```
Files: `prefill.h/.cpp` (passes P1-P4, plan, segments), `pf_io.h/.cpp` (SSD reader, ring, coalescing),
`pf_route.h/.cpp` (thread pool around `nc::route_topk`, keys-16, counts), `pf_load.h/.cpp` (standalone weights ->
ModelRef; head loading), `pf_main.cpp` (the program). The module allocates its buffers in `run` (sized by `plan`) and
frees them at the end of `run` (the integrated engine gets its VRAM back).

### 6.2 `build\pf\pf_prefill.exe`

```
pf_prefill --ids-file F [--ckpt DIR] [--kv fp32|fp8] [--iq fp32|fp8] [--ctx N] [--segment N] [--micro M]
           [--pexp-chunk C] [--pack12 on|off] [--pack12-head on|off] [--vram-reserve-mb 1024] [--max-blocks N]
           [--logits-out F --logits-from N | --logits-rows list] [--route-log F] [--route-keys F]
           [--session-out F] [--continue K] [--fault K --fault-block B] [--dry-plan] [--profile] [--quiet]
```
- `--logits-out/--logits-from`: raw little-endian f32 [rows][vocab], exactly `nc logits`' format (rows >= N).
- `--route-log`: `nc`'s format (per token, per MoE block: int32 block, 10 int32 ids, token-major) WITHOUT a warm-up
  token (the comparer skips the reference's first 28 records). `--route-keys`: per (token, MoE block) 16 x (int32 id,
  f32 key).
- `--continue K`: the last K ids are fed as K segments of ONE token each (state-continuation test).
- `--session-out`: `session_save(path, session_identity(ck), meta{pos = n, tokens = ids}, gdp cores in block order,
  attention cores in block order)` after the last segment.
- `--dry-plan`: prints the plan (every term) and exits before loading weights.
- `--fault`: negative controls (7.4). Exit code 0 on success; every die() has a message.
- [review] added: `--route-follow F [--follow-tol 2e-5]` (F = a reference `--route-log`; its first 28 records, the
  warm-up token, are skipped and the block fields checked), `--head mv|gemm` (section 5), `--check-npz F [--tol 1e-3]`
  (compare every intermediate present in an ncref dump: R0a / T2), `--check-long F` (a `tools/kv_lref.py` dump: R0b),
  `--inflight-mb N`, `--read-ahead on|off`, `--ids-from-npz F` (take the ids from a dump's "ids" array).
- [review] `--ids-file` has `nc logits`' format: ONE line of comma-separated decimal ids (main.cpp `read_ids_file` /
  `parse_ids`), not binary.
- [review] `--continue K` on a prompt of n ids: ids[0, n-K) as normal segments, then K one-token segments. It must
  also be usable WITH `--segment` so that R4 covers "segment boundary, then single tokens".
Build: `& .\build.ps1 pf_prefill` (writes `build\pf_prefill.exe`; its sources follow from its `#include` lines).

---------------------------------------------------------------------------------------------------------------------
## 7. Test plan

All GPU runs inside `Invoke-WithGpuLock`, one run or one short series per locked section (< 4 min), RAM checked first.
References: (a) the token-by-token Engine from the snapshot (tiny model, linked into t_prefill with DirectProvider and
`trace`), (b) `ref/ncref.py`, (c) `build\pf\pf_nc.exe` (copy of `build\ref\ref_nc.exe`) on the real weights.

### 7.1 Unit tests (t_prefill, random data, tiny sizes, no lock needed)
- U1 fused read == separate read: `residual_batch` write + 2 reads vs write, then a read-only pass: bit-identical out.
- U2 row-range Mat views of BF16 / FP8 and MatF32 views of a decoded packed matrix: gemm results bit-identical to the
  rows of the whole product.
- U3 routing pool: `route_topk` from 6 threads on 10^5 random rows (with exact ties, NaN) == single-thread.
- U4 SSD reader on a synthetic file: random needed sets (0, 1, 2 adjacent, all) on records spanning two files, sector
  misalignment, every byte compared with a buffered read; coalescing never merges non-adjacent records.
- [review] U1 as specified in 1.2 (every arity pair; S compared bit for bit as well as the reads). U4 also: the last
  record of a file (short read at EOF), records in non-numeric file order (lexicographic ids), a set that needs
  more records than the ring holds (back-pressure), and a reader destroyed with reads in flight.
- [review] U5 follow mode on synthetic logits: a forced near-tie (gap 1e-6) is followed and counted, a gap of 1e-3
  is reported as a mismatch and NOT followed; weights recomputed for followed ids equal `route_topk`'s formula.
- [review] U6 slot tags: staging expert e of block A, then running block B's groups without restaging must die
  (child process), with the message naming the slot.

### 7.2 Tiny synthetic checkpoints (`ref/make_tiny.py`, as tests/t_engine.cpp: te_a dense; te_k `--topk 8` sparse)
- T1 per-block intermediates against the Engine's trace on the same ids (40 and 330 tokens): x, xs, logits, ids, w, r,
  z, routed, shared, u, f, u2, S, y / o, sel, final logits; tolerance 2e-4 (t_engine's `nc check` default); routed ids
  EXACT (tiny keys are far apart; any mismatch is printed with its key gap).
- T2 against `ncref.py` dumps (`--ids ... --out`, fp32 and `--kv fp8 --iq fp8`), same keys; and STATES: a new
  `tools/pf_refstate.py` writes every GDP state + history and every attention cache row (ncref `Model.state[b]`) after
  n tokens; t_prefill downloads `gdp_S / gdp_hist / attn_K / V / IK` (fp32) and compares (2e-5 relative).
- T3 invariance, BIT-EXACT (memcmp of the final logits rows, of every core's state and caches): segment in {1, 2, 3,
  7, 64, n}, micro in {1, 2, 5, 64}, pexp chunk in {1, 3, n}, and mixes (e.g. segments 5 + 1 + 1 + rest). Segments of
  1-2 tokens exercise the GDP history with M < 3.
- T4 `--pack12 on` (decode-once) == `off`, bit-exact (tiny matrices are below the packing threshold: lower
  `linear_tune.p12_min_weights` to 0 for this test).
- T5 sessions: save after n, `session_load` into fresh cores, continue k tokens (segments of 1): bit-identical to the
  uninterrupted run; the Engine continuing from a session needs the core chain's accessors (section 9) — until then,
  continuation is checked through the module itself and against the Engine's logits at positions n..n+k-1 (T1 rows).
- T6 FP8 caches (te_k, `--kv fp8 --iq fp8`): against ncref fp8 dumps with `nc check`'s two-step FP8 rule (DESIGN §3).
- [review] T1 details. The Engine exposes neither its cores nor its streams, so T1 compares TRACE keys only; states
  are compared against ncref (T2) and through continuation (T5). The Engine's trace is per token (`Trace` of the
  last step): t_prefill steps the Engine token by token and stacks the rows. "sel" needs the sparse regime (te_k)
  and `Request::on_select`; a selection difference must be an exact or near tie of the Engine's traced scores
  (check.h rule: margin <= 1e-3 of max|score|), anything else fails.
- [review] T1b the first tokens: prompts of 1, 2, 3 and 4 tokens from a reset state (GDP conv history shorter than
  the kernel, attention context of 1), and the same prompts appended at pos0 = 5 after five `Engine`-equivalent
  one-token segments.
- [review] T8 straddle: on te_k (idx_topk 8) and on a tiny model with idx_topk = 2,048, segments and micro-batches
  placed so that one micro-batch holds rows on both sides of the threshold, the threshold row is first / last of a
  micro-batch, and a segment starts exactly at pos0 = idx_topk (first row sparse) and at idx_topk - 1.
- [review] T9 long tiny: the existing tiny long references (`kv_tk8_40k_32`, 40,000 tokens fp32; `kv_tk8_64k_8`, an earlier measurement)
  through `--check-long`: selections, logits rows, with 64K-row segments (the only test that runs a full-size
  SEGMENT; tiny widths, so seconds).

### 7.3 Real weights (fp32 caches; pf_nc with `--kv fp32 --iq fp32`, `NC_PACK12` unset, fixed `--ram-gb 14`,
`--usage` own copy of usage.bin)
- R1 T01 (1,945 ids, dense regime): `pf_nc logits --ids-file T01.ids --out A --route-log RA` and `pf_prefill --ids-file
  T01.ids --logits-out B --logits-from 0 --route-log RB --route-keys KB` (two locked sections). `tools/pf_cmp.py`
  streams A and B row by row (one row in memory) and deletes nothing itself; raw files (2 x 1.95 GB) deleted after.
- R2 T01T02 (3,917 ids, crosses 2,048): the same with `--from 1800` / `--logits-from 1800` (2 x 2.1 GB).
- R3 invariance on real weights: T01T02 as one segment vs `--segment 1000` vs `--micro 512`: final logits row and the
  session files' payload bit-identical (pf_cmp compares session payloads after the header).
- R4 continuation: `--continue 17` on T01T02 (rows 3,900-3,916 fed one by one) compared to pf_nc rows: proves the state
  after 3,900 tokens (GDP + sparse-regime caches) against the independent token engine.
- R5 FP8 (loose): T01 with `--kv fp8 --iq fp8` on both sides: mean KL <= 1e-4, top-1 agreement >= 99 %, routed sets
  equal on >= 99 % of records. Byte-level FP8 correctness rests on t_attnb (cache bytes identical to attn_step).
- R6 long16k (16,384): speed and memory only (one locked section: load ~30 s + ~15 s): no comparison against pf_nc,
  whose token-by-token pass takes 7-8 min (> the 4-minute lock rule); invariance 1 x 16K vs 4 x 4K bit-exact instead.

[review] **Tests added — the independent reference on the REAL weights is ncref, and its dumps already exist.** The
plan above compares real-weight results only with the token engine and only through logits; ncref dumps of the real
model with every intermediate are on disk and were not used:
- **R0a** `build\e2_real.npz` (ncref, fp32, real weights, 53 tokens, all 40 blocks: `emb`, `b{b}.x / xs / logits / ids /
  w / r / z / routed / shared / u / f / u2 / S / o|y / sel`, `h`, `logits` — the dump `nc check --ref` validates the
  engine against, ALL: PASS at `--tol 1e-3`). `pf_prefill --ids-from-npz build\e2_real.npz --check-npz
  build\e2_real.npz --tol 1e-3`: the pass downloads each named buffer per micro-batch and compares it with
  `nc check`'s array-relative gate; expert ids exact or followed near-ties. This is the FIRST real-weight run: it
  localises an error to a block and a key (a wrong stream, a missing norm or a stale expert shows at its block, not
  as "logits differ"), costs a few seconds, and is independent of the token engine. Run it with one segment, with
  `--segment 7 --micro 3`, and with every fault of 7.4.
- **R0b** `build\kv_long32.npz` (ncref through `tools/kv_lref.py`, fp32 caches, real weights, 2,169 ids, 40 blocks:
  `logits` / `h` of rows 2,153-2,168, and for the 121 sparse rows 2,048-2,168 of each of the 8 attention blocks the
  attended positions `b{b}.lsel` and the indexer scores `b{b}.lscore`). `pf_prefill --check-long build\kv_long32.npz`
  with the gate of `check_long` (check.h 92-103): every differing selection is a near-tie of the REFERENCE scores
  (gap <= 1e-3 of max|score|); logits rows within tol except a row with a differing selection and the 256 rows after
  it. This is the only independent check of the sparse regime on real weights. With m = 2048 the threshold falls
  exactly on a micro-batch boundary (row 2,048, the first sparse row, opens the second micro-batch); run it also
  with `--micro 500` and `--micro 1500`, where one micro-batch holds dense and sparse rows, and with `--segment
  2100` (a 69-row segment starting in the sparse regime). `kv_long8.npz` is the FP8 counterpart (loose, like R5).
- **R-AA** the reference's own noise, measured in the same campaign: a SECOND `pf_nc logits` run of T01 and of T01T02
  with `--ram-gb 11` (first: 14), as an earlier measurement did. Two more locked sections (~80 s and ~120 s). Gives, per regime
  (ctx <= 2,048 / > 2,048): AA_max = max |delta logit|, AA_klmean, AA_klmax, and the count of routing order / set
  differences between two runs of the token engine. Known values: T01 1.0e-4 / 6.8e-13 / 7.4e-12 and 0 set
  differences (an earlier measurement); T01+T02 1e-3 / ~1e-12 / 2.6e-9 (an earlier measurement).
R1, R2 and R4 run with `--route-follow <reference route log>` and `--head mv`.

**Acceptance (R1, R2, R4)** — [review] rewritten; the struck rule is kept below for the record.
1. Routing (follow mode on): 0 mismatches (a list difference with a key gap > `follow_tol` = 2e-5 fails the run).
   Followed "set" near-ties: reported one by one with their gap; more than 10 on T01 (54,460 records) or a gap
   distribution that is not concentrated below ~1e-5 is a FAIL to investigate, not noise (the token engine's A/A
   has 0). Followed "order only" differences: reported, not limited.
2. Logits, rows at context <= 2,048 (all of R1, the first rows of R2): max |delta logit| <= max(5e-4, 3 x AA_max);
   mean exact KL <= max(1e-11, 10 x AA_klmean); max KL <= max(1e-9, 10 x AA_klmax); no top-1 change unless the
   reference's top-2 gap is below the row's |delta logit|.
3. Logits, rows at context > 2,048 (R2, R4): the same formulas with the AA values of that regime (expected gates
   ~3e-3 / 1e-11 / 3e-8). A row beyond them is not automatically a failure IF R0b passed and the excess is
   isolated (a selection near-tie cannot be followed here: no reference selections in `pf_nc logits`): report the
   rows, their KL and the distance to the previous outlier; more than 1 outlier burst per 1,000 sparse rows, or a
   drift that grows with the row index, is a FAIL (a state error accumulates; a near-tie decays within ~256 rows).
4. R0a and R0b pass. They carry the "same function" claim; R1-R4 carry "same state after thousands of tokens".
5. R3 (bit-exact invariance to segment / micro / chunk) passes with follow mode OFF.

~~Acceptance (R1, R2, R4), from 1.3: every row without a routing difference in ITS OWN token: max |delta logit| <=
1e-3 (reference noise floor 1e-4, gemm-vs-mv order a few times that); mean exact KL <= 1e-10, max <= 1e-8; no top-1
change unless the reference's top-2 gap < 1e-3. Routing: expert SETS equal for every (token, block), except
explained near-ties: our gap between the two exchanged experts' keys (from `--route-keys`) <= 1e-4 (the measured key
error of fp32 modes is 1e-6..1e-5; DESIGN §3 counts a near-tie at twice the key error); at most 0.1 % of the records;
the rows of a token with a near-tie are reported separately (|delta| up to ~0.2 expected, DESIGN §3).
Order differences among the ten ids are reported, not failed (they change the summation order only).~~
[review] Why it was replaced: (a) 1e-3 is the reference's own A/A at context > 2,048, so R2 would fail on noise;
(b) rows AFTER a near-tie token inherit its state and exceed the gate too; (c) "0.1 % of the records" = 54 flipped
expert sets on T01 where the reference's A/A has none, with a gap allowance (1e-4) ten times the largest key error
ever measured in fp32: wide enough to hide a real routing defect; (d) sparse selections were not considered at all.

### 7.4 Negative controls (each must FAIL the comparison it targets, by orders of magnitude)
`--fault` K applied to one block `--fault-block B` (B = a MoE block, e.g. 12), on T01 (R1) and on the tiny tests:
1 swap `c_mix.r[0]` / `[2]`; 2 drop the router biases; 3 router reads the mixer input (`r_sc := c_mix.r`);
4 FFN write with the mixer's constants; 5 FFN read with the mixer's read (as EngineOptions::fault 1-5);
6 **routing from the streams AFTER the mixer write** (P1 moved after P2: the layer-major ordering bug);
7 **GDP state and conv history reset at a segment boundary** (run with `--segment 1000`: must fail from row 1000 on,
while rows < 1000 pass); 8 attention `pos0` of a segment off by one is a die() (checked), so instead: the sparse
iq zeroed for one mb (selections change); 9 logits compared one row shifted (comparer self-test);
10 `--kv fp8` against an fp32 reference (the gates must separate cache modes).
Positive control: `PexpTune::bug = 4` (reduction order reversed) changes bits but must PASS the tolerances.

[review] Controls added (the mirror images of the faults above, and the review's own findings):
11 **shared expert fed from the block-INPUT streams** (f read before the mixer write, i.e. P4's read hoisted into
P1: never compute the shared expert from the input streams) -> R0a must name `b{B}.f`;
12 **stale slot**: one needed expert of block B not staged (its request dropped): with the tag check ON the run must
die naming the slot; with the check disabled (`--fault 12` disables it) R0a must name `b{B}.z` — proves both the
guard and that the comparison would see the previous block's expert;
13 **micro-batches of the mixer in the wrong order** (P2 of mb 1 before mb 0 for block B, `--micro` < T): GDP /
attention state order -> `b{B}.y` / `b{B}.o` of the first micro-batch;
14 **follow mode cannot hide a defect**: fault 2 (router bias dropped) run WITH `--route-follow`: the gaps are far
above `follow_tol`, so the run must report mismatches and fail, not follow;
15 **w without `routed_scale`**: spec 05 §4.3 notes that a common factor on the ten weights is nearly invisible
after the latent RMS norm, so a logits gate does NOT see it; it must be caught by the intermediates `b{B}.w` and
`b{B}.z` of R0a / T1 (if it passes there, the intermediate gate is not being applied). The sibling error, the latent
norm taken with `idx_eps` (1e-6) instead of `norm_eps` (1e-5), is expected to be invisible to every output test at
Nano magnitudes (relative effect ~eps / mean(z^2)): it is guarded by construction only — one `eps = cfg.norm_eps`
for every `residual_batch` / `rmsnorm_batch` call, `idx_eps` passed to `layernorm` alone — and by a tiny-model case
with a deliberately small latent (z ~ 1e-3), where T1 does see it;
16 **pacing off** (`--inflight-mb 1000`) is not a correctness fault: results must stay bit-identical (it is the
control that pacing changes timing only), while `sec_ssd_idle` rises.
Controls 1-9 and 11-15 are run on R0a (seconds each, block and key named) rather than on R1 (2 GB of logits each).

---------------------------------------------------------------------------------------------------------------------
## 8. Open questions (not settled by reading)

1. Needed-set fraction beyond 1,945 tokens (only measured up to there): decides whether 16K is read-bound (v1: ~1,100
   tokens/s) and whether v2 read-ahead is worth building. First pf runs log it.
2. SSD rate for the coalesced needed-set reads with 2 in flight while the GPU computes and pexp_stage copies run:
   assumed 4.5 GB/s; an earlier measurement saw incomplete overlap of staging and products (46-51 ms vs 26 + 40). Measure.
3. Exact attnb / attn scratch and the gdp_prefill speed with a 1024-token scratch chunk (measured figures were for
   M = 2048-8192 chunks): printed by the first run; may move 0.1-0.2 GB.
4. Host routing time per token at 64K x 28 blocks with 6 threads (estimated < 0.1 s per block, overlapped).
5. Whether gemm-vs-mv order produces routing near-ties on T01T02 (expected 0-few; acceptance handles them).
6. Integration arbitration: shrink the slab before ingestion versus using slab memory as the pexp bank (an expert
   resident in the slab needs no bank slot: the bank could hold only the non-resident needed experts).
7. MTP: if generation uses the MTP head, its cache needs the prompt's pairs (t_{p+1}, h_p): the prefill can provide
   every h_p (one read pass) and the head is one '*E' block that the same bricks could ingest. Not designed here.
8. A 16K comparison against the token engine needs either a locked section of ~8 min or a token engine that can
   resume from a session (wiring): needs a decision of the user / core chain.
9. pexp_run blocks the host while it throttles: harmless in v1 (no staging pending during P3); v2 must stage between
   chunk calls.

[review] Status of these questions after the review, and new ones:
- Q1: partly answered — `cs_long1.rlog` (3,069 tokens) needs 77 % of the bank; 16K is read-bound in v1 (4.3).
- Q3: answered from the sources — attnb scratch 73.3 MiB (measured, an earlier measurement) and gdp_prefill with 1024-token
  chunks ~2 % slower than 4096 (gdp.cpp 972).
- Q5: replaced by the follow mode + R-AA (7.3); what remains open is HOW MANY near-ties the gemm order produces.
- Q8: unchanged, but less pressing: R0b (ncref, 2,169 tokens), T9 (tiny, 40,000 tokens) and R3 / R6 (bit-exact
  invariance 1 x 16K against 4 x 4K) cover long contexts without the token engine. A 16K token-engine comparison
  stays desirable once (`pf_nc logits --from 16000` needs ~8 minutes of lock: ask the user).
- Q10 (new): do host->device staging copies really wait behind kernels submitted earlier (WDDM, measured for
  kernels only)? Decides the pacing window and the ring size. Measure `sec_ssd_idle` with `--inflight-mb` 1, 2, 8.
- Q11 (new): VRAM taken by the compiled kernels of the four bricks (plan term 2 of 3.1).
- Q12 (new): does `mem_free()` reflect a spill into shared GPU memory? Not answered by this design.
- Q13 (new): the crossover prompt length below which token-by-token ingestion beats the prefill in the integrated
  product (section 9). Standalone estimate from the table of 4.1: 100 tokens need ~155-170 experts per block =
  4,300-4,800 records = 3.4-3.7 s of reads against 2.5 s token by token (40 tokens/s); 300 tokens: ~215-250 per
  block = 4.7-5.5 s against 7.5 s. So ~150-250 tokens standalone; lower once the slab and the arena serve the hot
  experts.
- Q14 (new): P3 with C = 8,192 against one call at 64K (speed), and the cost of 512 `stream_wait` calls per chunk.

---------------------------------------------------------------------------------------------------------------------
## 9. Status

The module was implemented in two steps (the bit-exact pass, then speed and scale: cross-block read-ahead, overlapped
reads, segment planning at the end of a long prompt), each checked by an independent review against the token engine,
and is wired into the engine as `Engine::ingest` (`nc --ingest auto|layer|steps`). How the engine uses it, the
measured speed and the differences from the token path are in docs/DESIGN.md, "The layer-major ingestion pass wired
into the engine". Sections 1 to 8 above are the design as it was written before the code; the code decides.

Changed since, where sections 1 to 3 say otherwise:

- **Streams.** `pexp_run` gives every other chunk of 8,192 rows to a second stream of the bank (`PexpTune::streams`, from
  `Options::two_streams_min` tokens per segment on), each stream with its own half of H (128 MB more). The bank's stream waits
  for the default one at the start of a run, and the default one for the bank's before the reduction, so a caller still sees one
  stream, and `pexp_run` still refuses to run a bank from two. WDDM runs two streams side by side only within one submission:
  eight chunks go into each, and nothing between them may submit (no wait, query or event that yields the processor).
- **Pacing.** The unit is a submission of `Options::submit_mb` micro-batches (2), at most `inflight_mb` (2) of them ahead.
  P1 queues the first submission of a GDP mixer before the host routes the last micro-batch, once nothing in P1 reads the
  streams any more.
- **Last block.** A micro-batch computes nothing past the mixer's state when neither it nor one before it holds a wanted row.
  When the same goes for the next one, which must fill the whole convolution history (`conv` rows or more), the queries and the
  output gate are left out too: the state depends on neither, and the history they enter is written anew.
- **Second FFN matrices** take `GEMM_TINY` (gemm.h): block scales apart from the decoded weights, right for every input. A
  column-stored one above `col_cap` is decoded as a whole through copies of a few rows (`gemm_mv_parts`), in the memory
  lent for the decoded weights of the mixers, when that is large enough (it is on the Nano model); else by row ranges as before.
