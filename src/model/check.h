// check.h — validation of the engine against a dump of ref/ncref.py (the golden model): feeds the dump's "ids" one
// token at a time with trace on and compares every traced array of every block and token with the reference.
//
// Error measures of one array a (engine) against b (reference), m = max|b| over the array:
//   elem  : max_i |a_i - b_i| / (|b_i| + floor * m)      element-wise relative error (floor = 1e-6 by default)
//   array : max_i |a_i - b_i| / m                         error relative to the largest element of the array
//   l2    : sqrt(sum_i (a_i - b_i)^2 / sum_i b_i^2)       relative error of the array as a vector
// `elem` with floor 1e-6 is the measure of the assignment; it is dominated by elements that are ~0 by cancellation
// (an fp32 rounding difference of 1e-7 * m on an element of size 1e-5 * m already gives 1e-2), so the gate is
// selectable (CheckOptions::gate_elem) and all three are always reported. The default gate requires BOTH
// array <= tol and l2 <= tol. A non-finite value on either side always fails.
//
// Expert ids must match exactly. When they differ, the selection is called a NEAR-TIE if at every rank the reference
// keys of the two choices differ by less than 1e-6; a near-tie is reported separately and (by default) the engine
// continues with the reference's selection so that the following arrays stay comparable.
#pragma once
#include <map>
#include <string>

#include "engine.h"
#include "npz.h"

namespace nc {

struct CheckOptions {
    double tol = 2e-4;
    double floor = 1e-6;
    bool gate_elem = false;        // gate on `elem` instead of `array` + `l2`
    int max_tokens = -1;           // check only the first N tokens of the dump
    bool per_block = true;         // print the per-block error of the streams
    bool follow_near_ties = true;  // adopt the reference's selection at a near-tie
    bool quiet = false;            // only the verdict line
    // FP8 caches on the real model: an FP8 cache element whose fp32 value lies within the engine's ~1e-6 error of a
    // rounding boundary rounds to the neighbouring E4M3 value (1/8 or 1/16 of the element away), so single
    // intermediates (attention outputs above all) differ by far more than the fp32 error — ref/ncref.py does the same
    // to itself under a 1e-6 input perturbation. For such runs the final logits get their own
    // tolerance and the routing differences explained by the engine's own key error count as near-ties.
    double tol_logits = -1;        // gate of the final logits (traced and untraced checks); < 0 = tol
    bool explained_ties = false;   // a routing difference is a near-tie also when the reference-key gap <= 2x the
                                   // engine's key error on the experts involved AND that key error is <= tie_key_cap
    double tie_key_cap = 1e-3;     // (keys are scores in (0, 1) + bias; the FP8 runs of the real model show key errors
                                   // of 1e-5 .. 2.5e-4; the engine in the WRONG cache mode shows 2e-3)
    double logits_tol() const { return tol_logits < 0 ? tol : tol_logits; }
};

struct FamilyStat {
    long arrays = 0;
    double elem = 0, array = 0, l2 = 0;         // maxima over all arrays of the family
    int elem_block = -1, elem_token = -1, array_block = -1, array_token = -1;
};

struct CheckResult {
    bool pass = false;
    int tokens = 0, blocks = 0;
    std::map<std::string, FamilyStat> fam;      // "x", "u", "S", ..., "h", "final_logits"
    int near_ties = 0;                          // routing decisions that differed only by a near-tie
    int route_mismatch = 0;                     // routing decisions that differed otherwise
    int sel_mismatch = 0;                       // sparse-attention selections that differed
    std::string first_fail;                     // description of the first array beyond tolerance ("" if none)
    int argmax_agree = 0;                       // rows whose argmax equals the reference's
    bool last_top5_same = false;                // same 5 ids in the same order for the last row
    double last_logits_elem = 0, last_logits_array = 0, last_logits_l2 = 0;
    double last_logits_abs = 0, logits_abs = 0; // max |a - b| of the final logits: last row, all rows
    std::vector<f32> last_row;                  // check_logits_untraced: the engine's logits of the last token
    // check_long only (sparse-attention selections, see there)
    int sel_rows = 0, sel_identical = 0;        // (row, attention block) pairs compared / with identical selections
    long sel_swapped = 0;                       // positions selected by the engine and not by the reference (summed)
    double score_err = 0;                       // max over the compared rows of max|engine - reference score| / max|reference score|
    double score_abs = 0;                       // max |engine - reference score|
    double swap_gap = 0;                        // max over differing rows of (largest reference score left out by the
                                                // engine - smallest reference score it took instead) / max|reference score|
    int exact_tie_rows = 0;                     // differing rows where every such gap is exactly 0 (exact reference ties)
};

// Number of blocks the dump covers (ncref --max-blocks): the count of consecutive "b{b}.S" keys.
int dump_blocks(const Npz& ref);

// The engine must have been created with EngineOptions::trace and max_blocks = dump_blocks(ref) (or all blocks), and
// have a provider. Resets the engine first. Prints the report to `out`.
CheckResult check_against(Engine& eng, const Npz& ref, const CheckOptions& opt, FILE* out);

// The same token sequence through the engine in its NORMAL mode (trace off: nothing but the schedule's own
// synchronisation points, which is what generation runs), comparing only the final logits with the reference:
// every row when last_only is false, else only the last row (all earlier steps run with want_logits = false, the
// prefill path). Routing near-ties are followed as in check_against when the dump has the per-block arrays (the route
// hook is host code only, the schedule stays the normal one); a routing difference that is not a near-tie fails.
// Gate: array and l2 error of each compared row <= logits_tol() (and finite values).
// Fills pass, tokens, argmax_agree (rows compared = tokens or 1), last_top5_same, last_logits_*, logits_abs.
// Resets the engine; restores the trace setting afterwards.
CheckResult check_logits_untraced(Engine& eng, const Npz& ref, const CheckOptions& opt, bool last_only, FILE* out);

// Long sequences (sparse attention regime): against a dump of tools/kv_lref.py, which holds no per-block arrays but
// "ids", "logits" [R][vocab] of the rows "logit_rows", "nblocks", and for the rows "sparse_rows" of every attention
// block b: "b{b}.lsel" (attended positions) and "b{b}.lscore" (indexer score of every position, NaN beyond the context).
// Optionally "all_sparse_rows" with "b{b}.asel" / "b{b}.amargin": the selection of EVERY sparse row and its boundary
// margin ((k-th - (k+1)-th largest reference score) / max|score|). The sequence runs in the engine's normal mode; the
// sparse rows run traced (Trace "b{b}.sel", and "b{b}.score" for the rows of sparse_rows).
// Gate: (1) every differing selection is a near-tie: the reference-score gap of the positions ranked differently (rows
// with scores) or the reference boundary margin (other rows) is <= 1e-3 of max|score| — a flip needs an engine score
// error at least as large as that gap; (2) every compared logits row is within tol (array and l2 error) with the same
// argmax, EXCEPT rows in which a selection differed or that follow such a row by at most 256 rows (a near-tie flip
// changes that row's attention output, and the recurrent GDP state carries the change into the next rows, where it
// decays; counted and reported). The indexer scores' error is reported, not gated (it follows the hidden-state error, which the logits gate).
bool is_long_dump(const Npz& ref);
CheckResult check_long(Engine& eng, const Npz& ref, const CheckOptions& opt, FILE* out);

} // namespace nc
