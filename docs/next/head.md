# Output head: measurements for a cheaper head

Status: measurements and tools only. Nothing changes for users; with default options the generated tokens are the same
as in 1.1.0. This page records what was measured before the draft head is built.

## The idea

Today every generated token waits for one certified pass over 830 MB of the output matrix (about 1.0 ms). The draft head

1. ranks all 262,144 rows with a 1-bit copy of the matrix (about 104 MB), scores the best rows exactly and draws the token;
2. starts the next token at once;
3. every four tokens, runs the certified pass once for the four saved hidden states, mostly in front of blocks that wait
   for an SSD read anyway, and repeats each draw with the same random number;
4. on a difference, goes back to the last certified state. Only certified tokens leave the engine.

## Measurements (RTX 5070 Ti, official checkpoint)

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
- `nc abbench --configs "A:; B: --head-dummy P:Q[:N]"`: the dummy pass (P pieces of 1/8 pass every N tokens, at most Q per
  waiting block). Measurement only.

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
The measurement program uses simpler constants (tests/t_headbench.cpp); the engine must use the ones above. D comes from
older texts; a bad D only makes the bound looser.
