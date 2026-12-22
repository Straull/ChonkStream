# Draft head (`--draft-head`)

Status: complete, **on by default** in `nc run`, `nc bench`, `nc serve` and `nc abbench`. The generated tokens are the same
with it on or off.

## For users

`--draft-head off` goes back to the head of 1.1.0. With the draft head (the default):

- a small 1-bit copy of the output matrix proposes each token and the engine goes on at once;
- the exact, certified head then checks four tokens at a time, mostly while the engine waits for the SSD anyway;
- a token is shown, or used to stop, only after that check. A wrong proposal is replaced and the engine goes back to the
  last checkpoint, so the text is exactly the one of `--draft-head off`.

What changes: about 0.7 ms less per generated token, 5 % more tokens per second (72.6 to 76.5 over four texts, 17 GiB of RAM),
with the VRAM it takes counted.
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
- **Penalties, logit bias, a banned token or logprobs** need the whole row, so the server creates no `DraftGen` for them (`gs` is
  false in `chat()`): they run at the speed of 1.1.0. `DraftGen` knows only the sampler and its random state.
- **A forced token** (the end of thinking when `max_reasoning_tokens` is spent) draws nothing: put back the random state saved
  before the last `next()`, call `settle()`, then feed the forced token, as `chat()` does. The budget given to `next()` stops
  at that point too, so nothing is drafted past it.

## Tests

- `t_head2`, part S5: the four-state bound on every row (random, worst-case, denormal and huge states), candidates equal to
  `head2_select`, NaN, checkpoint copy.
- `--draft-fault MODE[:N]` disturbs every N-th proposal on the real model: 1 another token, 2 a false end of text, 3 a missed
  end of text, 4 `settle()` after every N tokens, 5 whole row instead of candidates, 6 = 1 + 4 + 5, 7 = 1 with
  the pause of 128 tokens after two wrong drafts (the other modes never pause). The ids must not change.
- `nc abbench --draft-head on --configs "A: --draft-head off; B: --draft-head on; C: --draft-fault 1:11"` compares them on one
  engine, which must not be started with `--draft-head off`. The run lines count the wrong drafts by place in the window: a period
  of 11, 13 or 9 reaches all four places, 5 only two of them.

## Results (RTX 5070 Ti, official checkpoint)

Speed of the build that has it on by default, 17 GiB of RAM, the four reference texts, 500 tokens each, runs disturbed by
other programs left out. "Without" is an engine started with `--draft-head off`: it keeps 32 more experts in VRAM.

| Text | without, ms per token (1 run) | with, ms per token (runs) | difference | tokens/s |
|---|---|---|---|---|
| code1 | 14.60 | 13.86 (1) | -0.75 | 68.5 to 72.2 |
| fr1 | 14.26 | 13.61 (2) | -0.65 | 70.1 to 73.5 |
| story1 | 12.33 | 11.59 (2) | -0.74 | 81.1 to 86.2 |
| math1 | 13.93 | 13.22 (2) | -0.71 | 71.8 to 75.6 |
| mean | 13.78 | 13.07 | **-0.71** | 72.6 to 76.5 |

- Switched on and off inside one engine (both sides pay for the VRAM): median -0.80, mean -0.78, all between -0.70 and -0.81
  (6 undisturbed pairs of 8, order AB then BA). Repeats of the same text differ by up to 0.10 ms.
- An earlier build, 400 tokens per text: -0.87 (median of 5 undisturbed pairs of 8) inside one engine, -0.65 and -0.68 against an
  engine without it (two texts).
- One travel chat of 2,000 sampled tokens: same ids; 13.09 to 12.17 ms per token inside one engine, but other programs were
  busy during both runs.
- Not measured with 21 GiB of RAM, where fewer blocks wait for the SSD and more of the certified pass is paid in full.
- No wrong draft came up by itself in any of these runs (eight texts, about 11,000 drafted tokens, repeats included). A forced
  one costs about 90 ms.
- The four references of 500 tokens give the ids hashes of 1.1.0 with it on and off: 127858a998403ae7, 18987368ad747b4e,
  807ddd7f8bb1604a, 0039b0ee6327c38d.
- `nc serve`, on against off, same ids and same texts: two parallel tool calls and the answer to their results, a stop string and the
  same request after it, a thinking budget of 40 and of 41 tokens, an answer cut at 61 tokens and its `continue` on the kept state,
  penalties, logprobs.
- Same ids with the option off, on, and with every kind of disturbance, on code, mathematics, JSON, French and chat texts,
  two of which end by themselves; also with a context that fills up.
- A session saved in the middle of an answer, after nine wrong drafts, holds the same state bit for bit as without the
  draft head (only the creation time and the checksums that depend on it differ).
- `nc serve`: same answers for a full answer, a second turn on the kept context, a request after a cancelled one, budgets of 7
  and 2 tokens, min_p 0, temperature 0, and temperature 1.5 with top_p 0.9 and top_k 40.

## Measurements still missing

21 GiB of RAM; long contexts (tens of thousands of tokens); speed on very open text (high temperature with a small min_p), where the
present head serves more of the tokens.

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
