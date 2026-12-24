// cpuexp.h — routed MXFP4 experts evaluated on the CPU (DESIGN.md §5.5, spec 05 §3.2 and §4.5).
//
//   z = sum_k weights[k] * W2_k act(W1_k r)        act(a) = relu(clamp * tanh(a / clamp))^2
//
// Two implementations behind one interface, chosen once by the constructor:
//
//   FAST    (ModelConfig with latent 768, exp_hidden 4096, act_clamp 16 = Mistral 5 Nano; AVX-512 or AVX2 fallback):
//           the expert kernel of expert_kernel.h (namespace ek) on its pinned, spinning thread pool, selecting
//           AVX-512 (F/BW/VL/VBMI/VNNI) or AVX2 (x86-64-v3) at run time via CPUID + XCR0. A "record" is
//           ek's in-RAM layout: a lossless byte permutation of the canonical record, same size (3,342,336 bytes).
//           to_record()/from_record() are vectorised re-implementations of ek::convert_expert / ek::unconvert_expert
//           (bit-identical output, tested in t_cpuexp). Measured on real expert bytes, one thread, DRAM-cold source
//           and destination, medians of 48 experts per run on a shared machine (eight runs): 3.0-3.4 ms (ek::convert_expert) -> 0.28-0.43 ms with cached stores / 0.20-0.33 ms with
//           streaming stores (best single conversions 0.19-0.26 ms); from_record 0.28-0.48 ms. The same conversion on
//           the tier manager's I/O threads: 0.17-0.19 ms streaming, 0.25-0.33 ms cached (t_tier).
//           Conversion is on the critical path of every SSD miss (the tier manager uses the streaming variant).
//   GENERIC (any other dimensions, e.g. the tiny test model with latent 32 / hidden 64): a plain scalar loop that
//           evaluates directly on CANONICAL records; to_record()/from_record() are plain copies.
//
// Canonical record = the checkpoint bytes of one expert, unchanged (expert_bytes(cfg)):
//   w1 codes [hidden][latent/2] | w1 scales [hidden][latent/32] | w2 codes [latent][hidden/2] | w2 scales [latent][hidden/32]
//
// Scale byte 255 (2^128): the generic path decodes every scale as the exact power of two 2^(byte-127) applied in two
// factors (like src/gpu/expert), so a zero block with scale 255 contributes 0. The fast kernel cannot represent 2^128
// (it would produce Inf/NaN for the block); to_record() returns the number of such scale bytes so that the caller can
// refuse the expert. The released Nano checkpoint has none: `t_tier.exe --scan-all` read all 14,848 routed experts
// (29 MoE ordinals); their scale bytes lie in 61..126.
//
// Threading: evaluate() is not re-entrant (one call at a time per object, from any thread). to_record(),
// from_record() and evaluate_canonical() are const, use no shared state and may run on any number of threads at once.
#pragma once
#include <vector>

#include "../load/config.h"
#include "warmlist.h"

namespace ek { struct AltKernel; }

namespace nc {

struct CpuExperts {
    // threads: total threads of the fast kernel including the caller (0 = the pool's default). The constructing thread
    // is pinned by the pool (ek::Pool::Options::pin_caller). leave_first_core: the pool's placement from the process
    // affinity mask (ek::Pool::Options::leave_first_core, "Thread placement" in expert_kernel.h); false = fixed logical
    // CPUs, the constructing thread on core 0. Both are ignored by the generic path.
    explicit CpuExperts(const ModelConfig& cfg, int threads = 0, bool leave_first_core = false);
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    bool   fast() const { return fast_; }                 // true: ek kernel (AVX-512 or AVX2), records in ek layout
    const char* kernel_name() const;                      // "AVX-512", "AVX2", or "generic"
    bool   avx512() const;                                // true: the fast kernel runs its AVX-512 form (compact records need it)
    int    latent() const { return latent_; }
    int    hidden() const { return hidden_; }
    int    threads() const;                                // 1 on the generic path
    std::string placement() const;                         // the pool's ek::Pool::placement(); "" on the generic path
    bool   leave_first_core() const { return leave_first_core_; }
    // Replaces the fast kernel's thread pool by one built with these arguments (as the constructor's), on the calling
    // thread, which becomes the pool's caller (pinned) as with the constructor. Between calls only (no evaluate running);
    // a no-op on the generic path. Measurement (`nc abbench`: thread placement on / off on a loaded engine).
    void   reset_pool(int threads, bool leave_first_core);
    // ek::Tuning::vec_quant / tail of the pool, between calls; kept by reset_pool. Same rows, bit for bit; time only.
    void   set_pool_tuning(bool vec_quant, bool tail);
    size_t record_bytes() const { return rec_bytes_; }    // == expert_bytes(cfg) on both paths

    // canonical -> record. Returns the number of scale bytes equal to 255 (see above; always counted).
    // `record` should be 64-byte aligned on the fast path (any alignment works). canonical and record must not overlap.
    // streaming = true writes the record with non-temporal stores (bulk loading: no read-for-ownership, the record does
    // not displace the caches); false leaves the record in the cache of the calling core (right before evaluating it).
    // Non-temporal stores are only used when `record` is 64-byte aligned.
    size_t to_record(const u8* canonical, u8* record, bool streaming = false) const;
    // record -> canonical (exact inverse; identity copy on the generic path)
    void from_record(const u8* record, u8* canonical) const;

    // z[latent] = sum_{k<n} weights[k] * W2_k act(W1_k r). records[k] points to a record produced by to_record().
    // n >= 0 (n == 0 writes zeros); the same record may appear more than once. z must not alias r.
    void evaluate(const f32* r, const u8* const* records, const f32* weights, int n, f32* z);

    // The same sum evaluated directly on CANONICAL records with the scalar loop (row-major, no zero skipping).
    // Works for every dimension; on Nano it costs ~1.25 ms per expert on one thread (reference / fallback use only).
    void evaluate_canonical(const f32* r, const u8* const* canonical, const f32* weights, int n, f32* z) const;

    // y[k] (latent floats each) = W2_k act(W1_k r), UNWEIGHTED, one row per record, in the canonical
    // arithmetic of src/cpu/canon.h: bit-identical on both paths (fast: ek::Pool::evaluate_each; generic:
    // canon::eval_canonical on the record, which is canonical there) and to the GPU's gpu::experts_run_y. Deterministic:
    // the result of an expert does not depend on the other experts of the call, on the thread count or on scheduling.
    // n >= 0; the rows y[k] must not alias r or each other.
    void evaluate_each(const f32* r, const u8* const* records, int n, f32* const* y);
    // The same where records of a second layout are evaluated by `ak` on the same pool (ek::Pool::evaluate_each with
    // an AltKernel; the compact records of src/cpu/compact.h: cx::alt_kernel()). alt[k] != 0 marks records[k] as such a
    // record; alt == nullptr: every record is. Bit-identical rows (expert_kernel.h, AltKernel). Fast path with AVX-512 only
    // (dies otherwise: the second layout exists for the Nano dimensions and has no AVX2 kernel).
    void evaluate_each_alt(const f32* r, const u8* const* records, const u8* alt, const ek::AltKernel* ak, int n, f32* const* y);
    // evaluate_each (ak == nullptr) or evaluate_each_alt (ak != nullptr) in two halves (n >= 1): start returns at once
    // with the pool's helpers already evaluating (ek::Pool::evaluate_each_start), join completes the call; the rows are
    // those of the one-call form, bit for bit. r, records, alt and the rows must stay valid until join returns. The
    // generic path (no fast kernel) evaluates everything in join.
    void evaluate_each_start(const f32* r, const u8* const* records, const u8* alt, const ek::AltKernel* ak, int n, f32* const* y);
    void evaluate_each_join();
    // evaluate_each_start for two inputs r0, r1 (ek::Pool::evaluate_pair_start): y[2 k + i] = the row of record k for input i,
    // null = not wanted. ak != nullptr: every record is of the second layout. Joined by evaluate_each_join.
    void evaluate_pair_start(const f32* r0, const f32* r1, const u8* const* records, const ek::AltKernel* ak, int n, f32* const* y);
    // ek::Pool::warm / warm_resume: memory the idle helpers prefetch (time only; nothing on the generic path)
    void warm(const ek::WarmRange* r, int n);
    void warm_stop();
    void warm_resume();
    void warm_quiesce();                                   // before the memory of the list is freed
    // The same on CANONICAL records (any path; scalar canon::eval_canonical, ~1.3 ms per expert on one thread for Nano).
    void evaluate_each_canonical(const f32* r, const u8* const* canonical, int n, f32* const* y) const;

    // hidden activations that were not exactly zero in the last evaluate(), summed over its experts
    u64 last_active() const { return last_active_; }

  private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool fast_ = false;
    bool started_ = false;                                  // evaluate_each_start without its join yet
    const f32* st_r1_ = nullptr;                            // ... its second input (evaluate_pair_start)
    const f32* st_r_ = nullptr;                             // generic path: the started call, evaluated in the join
    const u8* const* st_rec_ = nullptr;
    int st_n_ = 0;
    f32* const* st_y_ = nullptr;
    bool leave_first_core_ = false;
    int latent_ = 0, hidden_ = 0;
    f32 clamp_ = 16.0f;
    size_t rec_bytes_ = 0;
    u64 last_active_ = 0;
};

} // namespace nc
