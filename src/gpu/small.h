// small.h — fused versions of the tiny kernel sequences the engine issues back to back (one launch instead of
// several), plus the zero-copy readback kernel. Same numerics as the unfused kernels of src/gpu/linear.cpp: each
// kernel reproduces the operation order, the NOMINAL thread geometry (T = min(1024 or linear_tune.resid_threads,
// round32(width)); thread t owns channels t, t+T, ...) and the reduction tree of the kernel it replaces.
// Numerics, precisely (tests/t_stream):
//   * every fused kernel is bit-identical to a host reference written from the formulas (fp32, fma, the reduction
//     tree for T threads), for widths 1..16384, B = 1..4, resid_threads 0 / 32 / 96 / 512;
//   * it is BIT-IDENTICAL to the unfused linear.cpp sequence whenever linear.cpp launches its kernel with the nominal
//     T: every tiny and Nano size (96, 768, 3072, ... up to 8192 checked). For very wide rows linear.cpp halves T
//     because its kernel uses too many registers (measured: residual with 2 reads at width 16384 and 32768, rmsnorm at
//     32768); the fused kernels are compiled with __launch_bounds__(1024) and keep the nominal T, so there the two
//     differ by fp32 summation order only (worst relative difference 3.3e-7, checked < 4e-6). The stream writes
//     (no reduction) are bit-identical at every width.
//
// Like linear.*, everything only QUEUES kernels on the calling thread's current stream (cuda.h), nothing waits.
// Kernels are compiled by NVRTC on first use and cached. Not thread-safe (call from the thread that owns the context).
#pragma once
#include "cuda.h"
#include "linear.h"     // gpu::Read, linear_tune

namespace nc::gpu {

// (i) MoE tail prologue. Replaces   axpy2(a, b, z, n*B) ; rmsnorm(z, gain, y, B, n, eps)   by one launch:
//     z[b][c] = a[b][c] + b[b][c]          (a or b may be 0: then z = the other one, no addition)
//     y[b][c] = z[b][c] / sqrt(mean_c(z[b]^2) + eps) * gain[c]          (gain 0: no gain)
// z_out (optional, may be 0): receives z (for tracing). a / b may be device pointers of host-mapped memory
// (alloc_mapped): the kernel then reads z_cpu straight from host memory (no upload command; see cuda.h for the
// visibility rule). Aliasing: y and z_out must not overlap a, b, gain or each other (checked).
// 1 <= B <= 4, 1 <= n <= 65536.
void add_rmsnorm(dptr a, dptr b, dptr gain, dptr z_out, dptr y, int B, int n, f32 eps);

// The routed sum in RANK order + the latent norm, one launch, B = 1:
//     z[c] = +0 + w[0] * Y_0[c] + w[1] * Y_1[c] + ... + w[k-1] * Y_{k-1}[c]     (fp32, each product rounded, added in
//            that order: ref/ncref.py's moe_routed and src/cpu/canon.h step 5; no contraction into fma)
//     Y_i  = row i (n floats) of yg if bit i of gpu_mask is set, else row i of yc
//     y[c] = z[c] / sqrt(mean(z^2) + eps) * gain[c]   — the reduction and expressions of add_rmsnorm, bit for bit
// yc may be the device address of host-mapped memory (the CPU experts' rows, written by ExpertProvider::finish_y).
// z_out optional (tracing). 0 <= k <= 32 (k = 0: z = 0), 1 <= n <= 65536.
void moe_sum_rmsnorm(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps);

// DOORBELL. moe_sum_rmsnorm behind a gate, so that the kernels which consume a MoE block's CPU rows can be queued (and
// submitted) BEFORE the host has computed those rows. One thread polls the host-mapped doorbell word (bell_d) until it
// holds `want` (the host writes it with a release store after the last CPU row), at most limit_us of GPU time, with a
// sleep of sleep_ns between polls. Then, in order:
//   *run_d = 1 if the doorbell was seen, 0 if the time limit was reached ("given up");
//   *spin  = the time it waited, microseconds (spin: device address of a host-mapped u32, may be 0);
//   *res_d = 2 * want + (given up ? 1 : 0) (device address of a host-mapped u32: how the host learns the outcome).
// Released: exactly moe_sum_rmsnorm (same expressions, same order; the yc rows are read with system-scope loads after
// the acquire). Given up: nothing else is written, and every kernel queued behind it under set_run_if(run_d) (cuda.h)
// that changes engine state does nothing; the host then queues the same kernels again without the gate.
// The polling thread block holds one SM for at most limit_us; the limit must be 1 .. 100,000 us (the engine uses a few
// milliseconds: docs/DESIGN.md "Doorbell").
// With ranges pending in the run-ahead list (cuda.h) other thread blocks read them into the L2 while the gate waits; they
// stop when the doorbell rings.
struct Bell {
    dptr bell_d = 0;          // host-mapped u32 the host writes (device address)
    dptr run_d = 0;           // device u32[3]: the run-if word of the kernels behind the gate, the number of the last gate that opened, scratch
    dptr res_d = 0;           // host-mapped u32 the gate writes (device address)
    u32 limit_us = 4000;
    int sleep_ns = 0;
};
void moe_sum_rmsnorm_gated(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps, const Bell& bell,
                           u32 want, dptr spin);

// moe_sum_rmsnorm_gated whose mask and weights are not known at the launch: args_d (device address of host-mapped memory) holds
// {u32 mask; f32 w[k]}, which the host writes before it rings. It stands behind another gate with the same run_d (its number is higher)
// and what that one let pass; when that gate gave up, this one gives up at once, without a word in res_d. It also gives up when the
// bell holds a higher number than its own: the host goes on without it. 1 <= k <= 16.
void moe_sum_rmsnorm_chained(dptr yg, dptr yc, dptr args_d, int k, dptr gain, dptr y, int n, f32 eps, const Bell& bell, u32 want, dptr spin);
void moe_sum_rmsnorm_chained_prepare(int k, int n);        // compiles it now: not while a gate waits

// Two rows (two consecutive tokens) in one launch: row b is moe_sum_rmsnorm of yg / yc rows [b * k, b * k + k), gpu_mask[b] and
// w[b * k ..], written to y + b * n, bit for bit. bell != nullptr: behind ONE gate for both rows, as
// moe_sum_rmsnorm_gated (which describes want, spin and the outcome words); nullptr: no gate. 1 <= k <= 32.
void moe_sum_rmsnorm_pair(dptr yg, dptr yc, const u32* gpu_mask, const f32* w, int k, dptr gain, dptr y, int n, f32 eps, const Bell* bell = nullptr,
                          u32 want = 0, dptr spin = 0);

// Start of a token. Replaces   streams_init(S, e, B, H) ; residual(S, B, H, 0, 0, 0, 0, reads, n_reads, eps)
// by one launch: S[b][s][c] = e[b][c] for s = 0..2, then the n_reads (0..4) reads of linear.h's residual() taken from
// those streams. e must not overlap S; outputs must not overlap S, e, gains or each other.
void streams_init_read(dptr S, dptr e, int B, int H, const Read* reads, int n_reads, f32 eps);

// residual() of linear.h with up to FOUR reads in the same pass (linear.h: 0..2). Same write formula, same read
// formula and reduction order for every read: read i of this call is bit-identical to the same read done by
// linear.h's residual(). Use: the lookahead read xs' of the next MoE block(s) computed in the pass that already
// produces x and xs (saves the separate read-only pass + its launch per MoE block). Same aliasing rules as residual().
void residual_n(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps);

// Zero-copy readback: ONE kernel (one thread block) copies n floats from device memory src into host-mapped memory
// (dst_dev = the device address of an alloc_mapped buffer), executes __threadfence_system() and then writes `seq`
// to the host-mapped u32 at flag_dev. The host waits with spin_u32(flag_host, seq) and may then read the n floats.
// Replaces cuMemcpyDtoH (+ the event / synchronisation) at sync point A. Use a new seq every call (e.g. a counter)
// and set the host flag word to a value different from the first seq before the first call (alloc_mapped memory is
// not zeroed: a stale word equal to seq would end the wait before the data is there). The queue must be flushed
// (gpu::flush) before spinning: nothing is submitted otherwise (cuda.h).
// 1 <= n <= 2^20 floats (one block of 1024 threads loops over them: meant for a few thousand floats; the bound keeps
// the single launch in the millisecond range, far below the display watchdog).
void to_host(dptr src, dptr dst_dev, int n, dptr flag_dev, u32 seq);

// Writes seq to the host-mapped flag after everything queued before it on the stream (a 1-thread kernel with
// __threadfence_system()): a host-pollable completion marker that needs no driver call to observe.
void signal_host(dptr flag_dev, u32 seq);

// Reads memory into the L2 beside the kernels of the open graph (graph.h GraphAside): nothing waits for it and nothing is written.
// n bytes of each range, in pieces of `piece` bytes that begin `step` bytes apart; all four in multiples of 32. At most four
// ranges, read in their order by `blocks` thread blocks with `loads` loads in flight per thread. behind: begins when the last launch of
// the main sequence is done, else with the graph. Outside a GraphScope, or when the batch does not go out as a graph: nothing.
struct L2Range { dptr p; size_t n; u32 piece, step; };
void read_aside(const L2Range* r, int n, bool behind = false, int blocks = 12, int loads = 4);

// A copy of the first rows of a matrix in 4 bits per weight, for products that only serve as hints (the routing of a block that has
// not come yet). hint_pack: the host bytes of the copy, hint_bytes(rows, cols) of them, appended to `out`; false = not a shape of the
// kernel (cols a multiple of 1024 and at most 32768, rows a multiple of 8). hint_mv: y[b][r] ~ sum_c W[r][c] x[b][c], from the bytes
// at h (16-byte aligned) in device memory.
size_t hint_bytes(int rows, int cols);
bool   hint_pack(const HostMat& W, int rows, std::vector<u8>& out);
void   hint_mv(dptr h, int rows, int cols, dptr x, dptr y, int B);
void   hint_prepare(int cols);                             // compiles it now

// dst[0, n) = src[0, n) (floats), by a kernel: also from or to host-mapped memory (cuda.h alloc_mapped), in stream order and
// without the hand-over to the copy engine of an upload_async.
void copy_floats(dptr src, dptr dst, int n);

// n empty kernels (measurement only: what one more launch costs at a given place of the stream)
void nop_kernels(int n);

// Candidate selection for sampling on the GPU : the sampler only needs the logits close to the maximum.
// Queues 3 launches over x[0..n) (1 <= n <= 2^24, one thread block per 2048 values, every launch a few microseconds):
//   M = the maximum of the non-NaN x (fmaxf; -inf when there is none; exact, order-independent);
//   R = M + delta - 1e-4 * (1 + |M| + |delta|)          (fp32; delta <= 0 is given by the caller; the relative slack
//        makes the set a SUPERSET of what a host test with the same delta keeps, whatever the rounding of either side)
//   out (device, cand_out_bytes(cap) bytes): u32 header[4] = {count, bits of M, 0, 0}, then the first min(count, cap)
//        pairs {u32 i, f32 x[i]} of every i with x[i] >= R (false for NaN), in ASCENDING i.
// scratch: cand_scratch_bytes(n) bytes of device memory (any content). The host reads `out` after a synchronisation.
// Exactness is the host's job (model/sampler.h Sampler::sample_cands re-applies the exact filter to the candidates).
size_t cand_scratch_bytes(int n);
size_t cand_out_bytes(int cap);
void logits_cand(dptr x, int n, f32 delta, dptr scratch, dptr out, int cap);

} // namespace nc::gpu
