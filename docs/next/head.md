# Draft head (`--draft-head on`)

Status: complete, **off by default**. The generated tokens are the same with it on or off.

## For users

`nc run`, `nc serve` and `nc abbench` accept `--draft-head on|off` (default off). With it on:

- a small 1-bit copy of the output matrix proposes each token and the engine goes on at once;
- the exact, certified head then checks four tokens at a time, mostly while the engine waits for the SSD anyway;
- a token is shown, or used to stop, only after that check. A wrong proposal is replaced and the engine goes back to the
  last checkpoint, so the text is exactly the one of `--draft-head off`.

What changes: about 0.87 ms less per generated token on the same engine (68.3 to 73.0 tokens/s, medians of four texts, 17 GiB
of RAM); about 0.65 ms less once the VRAM it takes is counted.
It takes about 165 MB of VRAM (32 experts fewer stay there in the measured set-up), and the text arrives in groups of up to four tokens; the
second token of an answer appears about eight steps after the first.

It is used whenever the sampler can work from the best candidates (temperature 0, or min_p above 0, with any top_k / top_p).
With `min_p 0` and a temperature, `--logits`, `--force-ids` or `--head2-verify` the present head runs as before. Text whose
next word is very open (many likely words) uses the present head for those tokens. After two wrong proposals within 64
tokens the next 128 tokens are generated without the draft.

The model must have 3,072 columns and the two-pass head must be on (`--head2 on --pack12 on`, the defaults); otherwise the load
log says why the draft head is not available and nothing else changes.

## How it works (developers)

| Part | Where |
|---|---|
| kernels: preparation, 1-bit ranking, certified pass for four states, checkpoint copy | `src/gpu/headdraft.*` |
| typical size of the hidden state (steers the ranking and the bound, never a result) | `src/gpu/headcalib.h` |
| engine parts: `step_draft`, `cert_*`, `ckpt_*` | `src/model/engine.*` |
| windows, repeated draws, going back | `src/model/draftgen.*` (`DraftGen`) |

- **Window:** four steps. A checkpoint of the mixer states (30 MB, one launch) is taken at its start; attention caches only need
  their length. The final hidden state of each step is kept.
- **Draft:** the rows within `6.7 + |delta|` logits of the best estimate are scored exactly (`delta` = temperature x ln min_p).
  If that is more than 16,384 rows, the selection is repeated with 1 and 2 logits less, then the present head decides, and
  the next 1, 2, 4 .. 32 steps skip the draft.
- **Certification:** the pass over a window is cut into 9 pieces of rows and 2 pieces of selections, at most 3 in front of
  each doorbell gate that waits for an SSD read; what is left runs before the last draft of the next window. Every draw is
  repeated on the certified candidates from the same random state. A state whose candidates do not decide gets the full pass.
- **Going back:** the newest checkpoint before the wrong token is loaded and at most seven tokens are fed again.
- **Two checkpoints are enough** because the engine only steps when every certified token has been handed out.

Rules for code that uses `DraftGen` (the header has the full contract):

- `next(tok, budget)` replaces "step, then sample"; `pos()` replaces `Engine::pos()`.
- Call `settle()` before anything else reads or changes the engine's state: session save, snapshot, prompt cache, another request.
  In `generate()`, an `after_token` callback calls `GenCtl::settle`. The destructor settles as well.
- Feeding another token than the one handed out is allowed (for example a forced end of thinking): the drafts behind it are
  dropped. It costs up to seven repeated steps.
- **Penalties, logit bias or logprobs** must keep the present path, or be given to both draws with the token history of each
  position; `DraftGen` knows only the sampler and its random state.

## Tests

- `t_head2`, part S5: the four-state bound on every row (random, worst-case, denormal and huge states), candidates equal to
  `head2_select`, NaN, checkpoint copy.
- `--draft-fault MODE[:N]` disturbs every N-th proposal on the real model: 1 another token, 2 a false end of text, 3 a missed
  end of text, 4 `settle()` after every N tokens, 5 whole row instead of candidates, 6 = 1 + 4 + 5, 7 = 1 with
  the pause of 128 tokens after two wrong drafts (the other modes never pause). The ids must not change.
- `nc abbench --draft-head on --configs "A: --draft-head off; B: --draft-head on; C: --draft-fault 1:11"` compares them on one
  engine, which must be started with `--draft-head on`. The run lines count the wrong drafts by place in the window: a period
  of 11, 13 or 9 reaches all four places, 5 only two of them.

## Results (RTX 5070 Ti, official checkpoint, one run each)

Speed, 17 GiB of RAM, four reference texts of 400 tokens, order ABBA, runs disturbed by other programs left out:

| Comparison | ms per generated token |
|---|---|
| on - off, same engine (5 undisturbed pairs of 8) | median -0.87, mean -0.89, all between -0.80 and -1.03 |
| on - an engine started without it (32 more experts in VRAM), two texts with undisturbed runs | -0.65 and -0.68 |

- Not measured with 21 GiB of RAM, where fewer blocks wait for the SSD and more of the certified pass is paid in full.
- No wrong draft came up by itself in these runs (seven texts, about 2,900 tokens). A forced one costs about 90 ms.
- Same ids with the option off, on, and with every kind of disturbance, on code, mathematics, JSON, French and chat texts,
  two of which end by themselves; also with a context that fills up.
- A session saved in the middle of an answer, after nine wrong drafts, holds the same state bit for bit as without the
  draft head (only the creation time and the checksums that depend on it differ).
- `nc serve`: same answers for a full answer, a second turn on the kept context, a request after a cancelled one, budgets of 7
  and 2 tokens, min_p 0, temperature 0, and temperature 1.5 with top_p 0.9 and top_k 40.
## Measurements before it was built (RTX 5070 Ti, official checkpoint)

States: 4,678 final hidden states of 10 sampled conversations (temperature 1, min_p 0.005; code, French, a story, a poem,
mathematics, JSON, a science text and an everyday chat; 297 to 500 generated tokens each).

| Draft window (logits below the best estimate) | Wrong token | States with more than 16,384 rows | Mean rows scored |
|---|---|---|---|
| 10 | 0.0292 % | 0.34 % | 386 |
| 11 | 0.0123 % | 1.13 % | 681 |
| 12 | 0.0016 % | 2.99 % | 1,085 |
| 13 | 0.0013 % | 7.05 % | 1,429 |

"Wrong token" is the probability, over the random number, that the draft's draw differs from the certified one; states over
the row limit are left out of it (they take the present path).

| GPU time, back-to-back calls | us |
|---|---|
| Present head (coarse pass + selection + exact scoring) | 996 |
| Draft: 1-bit ranking / with selection and exact scoring | 142 / 159-162 (one flat state: 199) |
| Certified pass for four states, 64 rows per block / with the four selections | 1,062 / 1,162 |
| 5-bit fixed-point certified pass / with selection and exact scoring | 627 / 646 |

- The four-state pass and the 5-bit pass use a bound made of one stored number per row times a norm of the hidden state.
  On all 4,678 states both gave the same candidates, bit for bit, as the present head; no bound was violated on the 49
  states where every row was compared (smallest margin 0.86 and 1.66 logits). Rows scored exactly, mean / largest: present
  head 23 / 898, four-state pass 21 / 810, 5-bit pass 59 / 3,754.
- Hiding the certified pass: a dummy second pass of 1.35 ms every four tokens, cut into pieces of 0.12 ms, at most three in
  front of each block that waits for the SSD, changed the token time by -0.02 ms (median) / +0.006 ms (mean) over 8
  undisturbed pairs, 17 GiB of RAM. At most five pieces per block: +0.07 ms.

## Tools

- `t_headbench <ckpt dir> <states.bin> <calib.bin>` (tests/t_headbench.cpp): the three kernels and the tables above.
- `NC_HDUMP=<file>`: appends {i32 position, i32 token fed, f32 hidden[3072]} for every step that took the two-pass head.

## Bound of the four-state and 5-bit passes

Let w be a row, w^ its coarse copy, x the hidden state, D any positive diagonal matrix, u = 2^-24. By Cauchy-Schwarz

    |sum (w - w^) x| <= ||D (w - w^)|| ||x / D||

so the row needs one stored number e_r and the state one number h = ||x / D||, both rounded up. Rounding: a sum in which
each term passes through at most n roundings differs from the exact one by at most g(n) sum |w x|, g(n) = n u / (1 - n u),
which is again at most g(n) ||D w|| ||x / D||. With k exceptions in the row, n = 32 + 5 + 2 + k for the coarse sum (one
chain of 32, the warp tree, the three warps, the exceptions) and at most 8 + 2 + 5 + 3 + k for the exact logit, so

    e_r = up( ||D (w - w^)|| + g(39 + k) ||D w^|| + g(18 + k) ||D w|| ),   U_r = fma_up(e_r, h, a_r) + kabs

is an upper bound of the computed exact logit (kabs covers underflow, as today). The 5-bit pass computes
s (sum f x - 1.484375 sum x) with f in [1, 2) and s = 32 steps: its terms are at most 2 s |x| and 1.484375 s |x|, not
|w^ x|, so its rounding term is g(n) || D S || with S the vector of 3.5 s per column instead of g(n) ||D w^||.
The engine (`draft_upload`) uses these constants with k = the largest number of exceptions of any row, and ||D w^|| <= ||D w|| +
||D (w - w^)||; h is computed on the GPU with every operation rounded up. The 5-bit pass exists only in the measurement program
(tests/t_headbench.cpp), with simpler constants. D comes from older texts; a bad D only makes the bound looser.
