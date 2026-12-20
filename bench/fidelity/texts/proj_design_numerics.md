The engine computes in **fp32 with exactly decoded weights**: raw BF16 values; `W_eff = s * RNE_E4M3(clamp(W/s, +-448))`
for tensors with a `qscale_weight`; MXFP4 codes x E8M0 scales for experts. It does **not** reproduce the reference's
BF16 rounding of intermediates nor its dynamic FP8 activation quantisation (same choice as the llama.cpp port; the fork's
own Hopper path also runs unquantised activations — spec 05 §5.1). Attention caches: `nc run|bench` default to FP8 K / V /
indexer-key caches + FP8 indexer query with progressive reservation (Mistral's serving mode, spec 04 FP8 section; 648
instead of 2560 bytes per token and attention block; `--kv fp32|fp8 --iq fp32|fp8 --ctx N`, default window 262,144);
`nc check` defaults to fp32 like `ref/ncref.py` (`--kv fp8` dumps exist). VRAM for growing caches is taken from the expert
slab (Engine::handover -> Tiers::shrink_vram -> gpu::slab_shrink); 1 GB of VRAM is always left to the desktop
(`--vram-reserve-mb`, also the growth headroom). Correctness is judged against `ref/ncref.py`, which makes the same choices.
FP8 caches make the model chaotic at the 1e-6 level (an element within the fp32 error of an E4M3 rounding boundary
flips by one FP8 step): ncref itself, perturbed by 1e-6, moves attention outputs by up to 4e-2 and logits by up to 1e-2
on the real model. An FP8 check is therefore done in two steps (review of 18 Dec; figures for `build\kv_real8.npz`, 53 rows):
1. `nc check --ref <fp8 dump> --kv fp8 --iq fp8` at the DEFAULT tolerance (2e-4): everything must match up to a FIRST
   DIVERGENCE at an attention output "b{b}.o" (real model: tokens 0-13 of all 40 blocks match), and
   `tools/fp8_flip.py <ckpt> <dump> b T i <engine value>` must show that this divergence is ONE cache element that sits
   on a rounding boundary (real model: V row 14 index 41 of block 32, value/scale 3.87500023 against the boundary 3.875;
   the flipped reference reproduces the engine's value to 1e-8). Anything else is a real difference.
2. `nc check ... --tol 5e-2 --tol-logits 2e-3 --explained-ties` over the whole dump: the flips move single intermediates
   by up to a few 1e-2 (hence 5e-2: this gate alone does NOT tell FP8 caches from fp32 caches, whose difference is of the
   same size), so the verdict rests on the final logits (2e-3 array / l2; measured 5e-5 .. 7.4e-4 in the runs of 18 Dec; the
   engine in the wrong cache mode fails at token 0) and on the routing: a difference of expert ids counts as a near-tie
   when the reference-key gap is at most twice the engine's key error on those experts and that error is at most 1e-3
   (measured 1e-5 .. 2.5e-4; wrong cache mode: 2e-3). Near-ties are followed in the traced pass AND in the two untraced
   passes (the route hook is host code, the schedule stays the normal one): unfollowed, one near-tie at the rank-10
   boundary puts another expert into the set and moves the logits of that token by ~1e-2 (0.19 logit units seen), which
   made this check fail in 2 of 4 runs before the untraced passes followed them.
Beyond a few hundred tokens the flips accumulate (full depth, 2,169 tokens: logits differ by 0.4 between ncref and
ncref perturbed by 1e-6), so long FP8 sequences can only be compared over the first attention blocks (`--max-blocks 8`).
