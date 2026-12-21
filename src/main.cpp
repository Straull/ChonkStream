// main.cpp — the `nc` command line of ChonkStream: run (chat / one prompt), serve (local server), score, bench, check
// (validation against ref/ncref.py), usage, tokens, logits, help.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <shellapi.h>

#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "gpu/linear.h"
#include "load/json.h"
#include "model/check.h"
#include "model/direct.h"
#include "model/engine.h"
#include "model/mtp.h"
#include "model/npzw.h"
#include "model/replay.h"
#include "model/sampler.h"
#include "model/session.h"
#include "server/api.h"
#include "tok/chat.h"
#include "cpu/cpuexp.h"
#include "tier/tier.h"
#include "tier/tprov.h"

using namespace nc;

static const char* const USAGE =
    "ChonkStream: a local inference engine for Mistral 5 Nano (independent of Mistral AI). The command is nc.\n"
    "usage: nc <command> [options]\n"
    "  nc run    [--prompt TEXT] [--system TEXT] [--effort low|high|max] [--max-tokens N] [--temp T] [--min-p P]\n"
    "            [--top-p P] [--top-k K] [--seed S] [--ctx N] [--show-thinking] [--prompt-file FILE]\n"
    "            one answer for --prompt, an interactive chat without it (/reset, /save [FILE], /load FILE, /exit)\n"
    "            [--ids-file FILE]   the prompt as token ids (already formatted; sampler, seed and EOS as usual)\n"
    "            [--max-tokens 0]    prefill only: stops after the logits of the last prompt position\n"
    "            [--force-ids FILE]  replay (measurement=replay): the sampler runs as usual but the engine is fed these ids\n"
    "                                instead (generation stops after them; the matches with the sampler's choice are counted)\n"
    "            [--json FILE]       one run report as JSON (schema nc-run/1: the options in effect, timings, memory, SSD\n"
    "                                and expert statistics of the run)\n"
    "            sessions: --save-session FILE (written at the end: one-shot run, /exit or end of input; --save-at N: when\n"
    "                      the N-th token has been sampled, the run continues)  --load-session FILE (restores the state, the\n"
    "                      fed ids, the pending token, the sampler's random state and settings; then --prompt / --ids-file\n"
    "                      add a turn / raw ids, --continue generates on from the pending token, nothing = interactive chat)\n"
    "                      --session-verify on|off (load: check every CRC before touching the engine, default on: a file that\n"
    "                      is refused then leaves a running conversation, chat /load, as it was)\n"
    "  nc serve  [--port N (8080)] [--host 127.0.0.1] [--allow-remote] [--api-key K | env NC_API_KEY] [--queue N (4)]\n"
    "            [--model-name ID (mistral-5-nano)] [--max-tokens N (2048: a request without max_tokens)] [--page FILE]\n"
    "            [--quit-on-stdin]\n"
    "            local server: GET / serves a chat page; http://HOST:PORT/v1 is the OpenAI-compatible base URL\n"
    "            (POST /v1/chat/completions, GET /v1/models); GET /health: state and engine statistics. Tier options as for\n"
    "            run. --queue: requests that may wait behind the running one. A non-loopback --host needs --allow-remote.\n"
    "            --page FILE: serve FILE at GET / instead of the built-in chat page (for example web\\chat.html; read once\n"
    "            at start, at most 4 MB, UTF-8; same headers and content security policy as the built-in page)\n"
    "            --quit-on-stdin: a line \"quit\" or the end of stdin stops the server cleanly (the usage file is saved): the\n"
    "            way scripts stop it\n"
    "  nc score  --ids-file FILE --out S.npz --kv fp32|fp8 --iq fp32|fp8 [--full-pos FILE] [--topk K (64)]\n"
    "            teacher-forced scoring written as an NPZ archive: row i = after ids[i], target ids[i+1]; float64 summaries\n"
    "            (logprob_target, entropy, logsumexp, min_logprob), top-K ids and logits, fp32 full rows (full_logits) at\n"
    "            the --full-pos positions (text file)\n"
    "  nc bench  [--tokens N] [--prompt TEXT | --prompt-file FILE | --ids a,b,c | --ids-file FILE] [--system TEXT] [--effort E] [--repeat R]\n"
    "            [--logits] [--replay] [--time-attn]\n"
    "            fixed prompt, greedy, statistics only (R passes over the same sequence: later passes find a warm cache)\n"
    "            --logits: download the logits at every prompt token too (every step costs what a generation step costs)\n"
    "            --replay: pass 1 records the expert results, the later passes replay them with a CPU expert time of ~0:\n"
    "                      the time per token of those passes is the engine's own floor (implies --repeat >= 2)\n"
    "            --time-attn: synchronise around every attention mixer and report its GPU time per token (measurement only)\n"
    "  nc check  --ref dump.npz [--rules cpu,even,all] [--tol X] [--tol-logits X] [--explained-ties] [--gate array|elem] [--floor X] [--tokens N]\n"
    "            [--no-follow] [--scalar]      compares every intermediate with a dump of ref/ncref.py\n"
    "            [--fault 1..5 --fault-block B]  self-test of the checker: one wrong constant in block B, must FAIL there\n"
    "            a dump of tools/kv_lref.py (long prompt, sparse attention) is recognised and checked row by row (check_long)\n"
    "            check uses --kv fp32 --iq fp32 unless given (the default of ref/ncref.py): pass the mode the dump was made with\n"
    "            FP8 dumps: two steps (docs/DESIGN.md section 3): the default tolerance up to the first divergence, which\n"
    "            tools/fp8_flip.py must explain as one rounding flip; then --tol 5e-2 --tol-logits 2e-3 --explained-ties\n"
    "            routing near-ties are followed in the traced and in the untraced passes (--no-follow: nowhere)\n"
    "  nc usage --rlogs FILE[,FILE...] --usage OUT     adds recorded routing (--route-log files, one conversation each) to\n"
    "            a usage file (version 2: uses and conversation counts; read first if it exists)\n"
    "  nc tokens --prompt TEXT [--system TEXT] [--effort E] [--out ids.txt]     prints the prompt's token ids\n"
    "  nc logits --ids-file FILE --out FILE [--from N]   teacher-forced logits of rows >= N as raw f32 [rows][vocab]\n"
    "  nc help   this text\n"
    "common:     --ckpt DIR (default %NC_CKPT%)  --params FILE (when DIR has no params.json)\n"
    "            --provider tier|direct   tier (default for run / bench / serve / logits / score): experts tiered over VRAM /\n"
    "                                     RAM / SSD, AVX-512 CPU kernel; direct (default for check): simple validation provider\n"
    "            tier options: --vram-gb X (VRAM for experts; default: what the dense model leaves free)  --ram-gb X (RAM arena;\n"
    "                          default: available RAM minus --reserve-gb, 3)  --usage FILE (usage statistics, default usage.bin next to nc.exe)\n"
    "                          --rebalance N (VRAM promotions per token, fixed; 0 = off; default: adaptive, 2 per token and 4 while more\n"
    "                          than 20 experts per token are loaded from the SSD)  --rebalance-starved N --starved-loads X (the adaptive\n"
    "                          rate and its threshold; --rebalance-starved 0 = fixed rate)  --no-lock (do not pin the arena)\n"
    "                          --rebalance-every N (promotions every N tokens, default 1)  --rebalance-sync (synchronous promotions on the\n"
    "                          engine thread, the earlier behaviour; default: prepared on an I/O thread, copied asynchronously)\n"
    "                          --promote-ratio X --promote-margin X (hysteresis: heat(RAM) > X * heat(VRAM) + margin; default 1.5, 3)\n"
    "                          --demote ram|ssd|smart (the displaced VRAM expert: downloaded back into RAM, dropped, or kept if warmer\n"
    "                          than the coldest RAM resident; default smart; always kept while VRAM + RAM hold every expert)\n"
    "                          --first-placement id|interleave (without usage history: blocks in ascending order, default, or an even share\n"
    "                          of VRAM / RAM per MoE block; measured slower on this model, src/tier/tier.h)\n"
    "                          --half-life N (tokens; how fast the expert placement follows the conversation, default 50)\n"
    "                          --place-by conv|uses (initial placement: experts used by the most CONVERSATIONS first, from a usage file\n"
    "                          of version 2 holding at least 8 conversations, else by raw uses; default conv)  --save-every N (the\n"
    "                          usage file is also written every N tokens, atomically; default 512, 0 = only at exit; a periodic save\n"
    "                          that fails is reported once and does not stop the generation)\n"
    "                          --refill N (after the slab grew back: free VRAM slots refilled with the hottest experts, at most N\n"
    "                          started per token, default 12; 0 = off; no effect with --rebalance-sync, whose moves fill free slots)\n"
    "                          --expfile auto|off|PATH (SSD reads come from the derived expert-record file, records already in\n"
    "                          the CPU kernel's layout, read straight into the arena: docs/EXPFILE.md; auto = %NC_EXPFILE% if set, else\n"
    "                          data\\experts.ncx beside the directory of nc.exe; a missing, partial, foreign or damaged file is reported\n"
    "                          in one line and the shards are read; default auto)  --expfile-verify (checksum of every record read from the\n"
    "                          file; a mismatch: re-read from the shards, file dropped)  --expfile-vram on|off (the start-up fill of the\n"
    "                          VRAM slab reads the file too; default on)  --expfile-spot N (records checked at open, default 6 + 2)\n"
    "                          --miss-split N (a miss alone on the SSD is read from the expert file as N concurrent pieces, 1..16;\n"
    "                          default 12; reads from the shards are never split)  --miss-offload on|off  --pf-split on|off\n"
    "                          --io-placement on|off (pin I/O threads to the core left free by --thread-placement)\n"
    "            --lookahead P (routing lookahead: predict the next MoE block's routing at every MoE block and prefetch its top-P\n"
    "                          experts from the SSD; 0 = off; default 6)  --lookahead-depth 1|2 (2: also predict the block after the next;\n"
    "                          default 1)  --lookahead-p2 P (P of the second block ahead, default = P)  --la-stats on|off (recall counters)\n"
    "                          --lookahead-min X (the lookahead pauses while fewer than X experts per token are loaded from the SSD,\n"
    "                          moving average, and resumes above X + 2; default 5; 0 = never pause)\n"
    "                          measurement knobs: --pf-inflight N (speculative reads in flight, default 1)  --pf-queue N (predictions\n"
    "                          queued, default 8)  --pf-yield (speculative reads only while no real miss is being read)\n"
    "                          --pf-no-offload (issue speculative reads on the engine thread)  --pf-no-arm (with --pf-yield)\n"
    "            CPU threads: --threads N (CPU expert threads, the engine thread included; tier provider: default one per\n"
    "                          usable physical core minus one, see --thread-placement; direct provider: default 4)\n"
    "                          --thread-placement on|off (tier provider; on: the usable cores are taken from the process affinity\n"
    "                          mask, the first one is left to the system and the GPU driver, the engine thread runs on the last one\n"
    "                          and the other expert threads on the cores between; off: fixed logical CPUs, the engine thread on\n"
    "                          logical CPU 0, one thread per physical core by default; default on)\n"
    "            --gpu-experts N (VRAM expert slots, default 0)  --gpu-rule none|even|all (default even when N > 0)\n"
    "            --cache N (direct provider: host LRU, expert records, default 320)\n"
    "            attention caches: --kv fp32|fp8 (K / V / indexer-key caches; default fp8, fp32 for check)\n"
    "                          --iq fp32|fp8 (indexer query; default as --kv)  --ctx N (context window, default 262144)\n"
    "                          --no-grow (allocate the caches of --ctx tokens up front instead of growing them 2 MB at a time)\n"
    "                          --kv-chunk-mb X (growth step, rounded up to 2 MB)  --kv-reserve N (commit the caches of N tokens at every\n"
    "                          reset: emulates the VRAM of a long context; bench --kv-reserve-pattern 10 applies it to every other pass)\n"
    "                          --regrow on|off (a reset gives the VRAM the caches released back to the expert slab, default on)  --headroom-mb X (VRAM kept free by a growth step, default = --vram-reserve-mb)\n"
    "                          --handover-mb X (VRAM a hand-over takes from the expert slab at least, default 256)\n"
    "                          --slab-chunk N (expert slab allocation unit in slots, default 32)  --vram-reserve-mb X (VRAM left free when\n"
    "                          the slab is sized automatically, and restored after setup; default 1024)\n"
    "            --pack12 on|off (12-bit lossless packing of the large BF16 matrices in VRAM, src/gpu/linear.h; default on for\n"
    "                          run / bench / serve, off for check / logits; the environment variable NC_PACK12=0|1 overrides the default)\n"
    "            --sched old|d (MoE block schedule, default d: the mixer and the shared expert are queued before the router\n"
    "                          readback, z_cpu and the embedding are read from host-mapped memory; old = the earlier order)\n"
    "            --fuse on|off (fused small kernels, default on)  --fuse-db on|off (one mat-vec for wqkvg|wdb, default on; with\n"
    "                          --pack12 on it moves the logits in their last bits and can change the generated ids)\n"
    "            --gpu-sample on|off (run / bench: the sampler's candidates are selected on the GPU, default on; the whole\n"
    "                          logits row is downloaded only when they do not fit, with min_p = 0 or with bench --logits)\n"
    "            --rank-sum on|off (default on: every routed expert is evaluated UNWEIGHTED in the canonical arithmetic of\n"
    "                          src/cpu/canon.h on whichever tier holds it, and z = sum w_k y_k is formed once in the router's order:\n"
    "                          results independent of placement / SSD completion order; off = the earlier z_gpu + z_cpu)\n"
    "            --cpu-early on|off (default on: start CPU helpers on RAM hits before queueing GPU experts / lookahead)\n"
    "            --cuda-graph on|off (default on: segmented CUDA Graphs for B=1 decode)\n"
    "            --head-split on|off (default on: 2-pass exact Split-p12 output head)\n"
    "            --l3-warm on|off (default off: opt-in pre-warm of predicted RAM experts into L3 during wait_flag)\n"
    "            --mtp on|off (default off: speculative decoding with the MTP draft head, lossless)\n"
    "            --draft-k 1..3 (draft tokens per MTP round, default 1)\n"
    "            --mtp-head full|split|int4|short64k (draft unembedding mode, default short64k)\n"
    "            --mtp-conf-thr X (confidence gate p(d_j) >= X to continue drafting, default 0.65)\n"
    "            --no-flush (do not flush the driver queue before CPU work: measurement only)  --quiet (no load log)\n"
    "            prompt ingestion: --ingest auto|pass|steps (run / chat turns / bench / serve: auto = a prompt whose part\n"
    "                          before its last token has at least --ingest-min tokens (default 150) goes through the layer-major\n"
    "                          pass of src/prefill, shorter ones through token steps; pass = always; steps = never; logits: steps\n"
    "                          unless given, then the rows before --from go through the pass)  --ingest-segment N (tokens per\n"
    "                          segment, 0 = one segment up to --ingest-seg-max, default 65536, else equal segments)\n"
    "                          --gemm-order seq|mv (accumulation order of the pass's dense products; mv = the token engine's\n"
    "                          mat-vec order: far closer to token steps, +6 % at 4K, +30 % at 16K; default mv)  --ingest-sets 1|2 (expert bank slot sets, default 1)\n"
    "                          --ingest-source tiers|vram|ssd (where the pass takes the experts: slab in place + RAM arena converted\n"
    "                          + SSD, default tiers; vram: slab + SSD; ssd: every expert from the SSD)  --ingest-threads N (RAM\n"
    "                          records converted in parallel, default 7)  --ingest-verbose (one line per segment and block)\n"
    "                          --ingest-keep-gb X (GB of RAM that must stay available while the pass runs, at least 0.5,\n"
    "                          default 1.5; with less, the prompt is fed by token steps, much slower, and a warning names the remedy)\n"
    "defaults:   --effort high, --max-tokens 512, --temp 1.0, --top-p 1.0, --min-p 0.005, --top-k 0 (off), --tokens 128\n";

// ------------------------------------------------------------------------------------------------ arguments
struct Args {
    std::string cmd;
    std::map<std::string, std::string> kv;
    bool has(const char* k) const { return kv.count(k) != 0; }
    std::string str(const char* k, const std::string& def = "") const { auto it = kv.find(k); return it == kv.end() ? def : it->second; }
    double num(const char* k, double def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        char* end = nullptr;
        double v = strtod(it->second.c_str(), &end);
        if (end == it->second.c_str() || *end) die("option --%s: \"%s\" is not a number", k, it->second.c_str());
        return v;
    }
    int integer(const char* k, int def) const {
        double v = num(k, (double)def);
        if (v != std::floor(v) || std::fabs(v) > 2e9) die("option --%s: \"%s\" is not an integer", k, str(k).c_str());
        return (int)v;
    }
};

static std::string narrow(const wchar_t* w, int n = -1) {
    int len = WideCharToMultiByte(CP_UTF8, 0, w, n, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)(len > 0 ? len : 0), '\0');
    if (len > 0) WideCharToMultiByte(CP_UTF8, 0, w, n, s.data(), len, nullptr, nullptr);
    if (n < 0 && !s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

static Args parse_args() {
    static const std::set<std::string> valued = {"prompt", "system", "effort", "max-tokens", "temp", "min-p", "top-p", "top-k", "seed", "ctx",
                                                 "tokens", "ids", "repeat", "ref", "rules", "tol", "gate", "floor", "out", "ckpt", "params",
                                                 "provider", "gpu-experts", "gpu-rule", "cache", "threads", "fault", "fault-block",
                                                 "vram-gb", "ram-gb", "usage", "rebalance", "reserve-gb", "route-log", "half-life",
                                                 "kv", "iq", "kv-chunk-mb", "kv-reserve", "headroom-mb", "handover-mb", "slab-chunk",
                                                 "vram-reserve-mb", "tol-logits", "prompt-file", "ids-file", "from",
                                                 "lookahead", "lookahead-depth", "lookahead-p2", "lookahead-min", "la-stats", "pf-inflight", "pf-queue",
                                                 "pack12", "rebalance-every", "promote-ratio", "promote-margin", "demote", "first-placement",
                                                 "rebalance-starved", "starved-loads", "sched", "fuse", "fuse-db", "gpu-sample",
                                                 "rank-sum", "cpu-early", "cuda-graph", "head-split", "l3-warm", "mtp", "draft-k", "mtp-head", "mtp-conf-thr",
                                                 "regrow", "place-by", "refill", "save-every", "kv-reserve-pattern", "rlogs",
                                                 "json", "force-ids", "save-session", "load-session", "save-at", "session-verify",
                                                 "port", "host", "api-key", "queue", "model-name", "full-pos", "topk",
                                                 "expfile", "expfile-vram", "expfile-spot", "miss-split", "miss-offload", "pf-split", "io-placement",
                                                 "ingest", "ingest-min", "ingest-segment", "ingest-seg-max", "gemm-order", "ingest-sets",
                                                 "ingest-source", "ingest-threads", "ingest-io", "ingest-keep-gb",
                                                 "thread-placement", "page"};
    static const std::set<std::string> flags = {"show-thinking", "no-follow", "scalar", "quiet", "help", "no-flush", "logits", "replay", "no-lock",
                                                "pf-yield", "pf-no-offload", "pf-no-arm", "no-grow", "time-attn", "explained-ties", "rebalance-sync",
                                                "continue", "allow-remote", "quit-on-stdin", "expfile-verify", "ingest-verbose"};
    int argc = 0;
    wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &argc);       // wide argv -> UTF-8
    if (!wargv) die("CommandLineToArgvW failed");
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = narrow(wargv[i]);
        if (i == 1 && s.rfind("--", 0) != 0) { a.cmd = s; continue; }
        if (s.rfind("--", 0) != 0) die("unexpected argument \"%s\"\n%s", s.c_str(), USAGE);
        std::string k = s.substr(2);
        if (flags.count(k)) { a.kv[k] = "1"; continue; }
        if (!valued.count(k)) die("unknown option --%s\n%s", k.c_str(), USAGE);
        if (i + 1 >= argc) die("option --%s needs a value", k.c_str());
        a.kv[k] = narrow(wargv[++i]);
    }
    LocalFree(wargv);
    return a;
}

static std::string ckpt_dir(const Args& a) {
    std::string d = a.str("ckpt");
    if (d.empty()) { const char* e = getenv("NC_CKPT"); if (e) d = e; }
    if (d.empty()) die("no checkpoint directory: pass --ckpt DIR or set NC_CKPT");
    return d;
}

static bool stdout_is_console() { DWORD m; return GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &m) != 0; }

static std::vector<int> parse_ids(const std::string& s, int vocab) {
    std::vector<int> ids;
    const char* p = s.c_str();
    while (*p) {
        char* end = nullptr;
        long v = strtol(p, &end, 10);
        if (end == p) die("--ids: \"%s\" is not a comma-separated list of integers", s.c_str());
        if (v < 0 || v >= vocab) die("--ids: token id %ld out of range (vocabulary %d)", v, vocab);
        ids.push_back((int)v);
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    if (ids.empty()) die("--ids is empty");
    return ids;
}

// Default of --lookahead (the P of the routing lookahead, 0 = off) for run / bench with the tier provider. Measured
// (docs/DESIGN.md §2 "Routing lookahead"): P = 4..10 gives +3 % generated tokens/s, P >= 16 gives nothing (the
// low-ranked predictions are mostly wrong and their reads get in the way of the real misses). Second series: +4.3 % at 2249 +
// 3624 experts in VRAM + RAM, +2.9 % at 2249 + 4145, +1.4 % at 2249 + 5461, with the gate below.
static const int kDefaultLookahead = 6;
// Default of --lookahead-min: the lookahead only pays while experts are being loaded (src/tier/tprov.h, "lookahead gate").
// Measured (`nc bench --repeat`, P = 6 against off): 0 loads per token -3.6..-4.4 %, 4.2 loads -1.2 %, 12 loads +1.8 %,
// 15 loads +2.2 %; fresh conversations: 6.7 loads +1.6 %, 17-27 loads +3.6..+4.5 %.
static const double kDefaultLookaheadMin = 5.0;
// Context window. With progressive reservation (the default) the caches take VRAM only as the context grows, so the
// window can be the model's own (262,144) at no cost; the VRAM a long context needs is taken from the expert slab
// (Engine::handover).
static const int kDefaultCtx = 262144;
// Cache mode of run / bench: FP8 K / V / indexer-key caches + FP8 indexer query, a close variant of how Mistral's own
// implementation serves the model (docs/spec/04, FP8 section), not the identical format: the reference rounds to BF16
// before the FP8 conversion, so about one code in 30 differs by one step. 648 instead of 2560 bytes per token and
// attention block.
static const char* const kDefaultKv = "fp8";
// VRAM left free for the rest of the machine (automatic slab size, cache growth, after setup). 512 MB left the desktop
// compositor, which shares this GPU, without room (a display driver timeout, LiveKernelEvent 141, was seen): 1024 since.
static const double kDefaultVramReserveMb = 1024.0;
// 12-bit lossless packing of the BF16 matrices for run / bench (every weight verified bit-identical at load, -1.3..-1.4
// ms per token of floor, 1.43 GB of dense VRAM freed = +427 expert slots, +0.7 s start-up: docs/DESIGN.md §3 "12-bit
// packing"). check / logits keep plain BF16 unless asked (exception rows sum in another
// fp32 order: see DESIGN.md).
static const bool kDefaultPack12 = true;
// RAM -> VRAM promotions prepared per token (asynchronous, src/tier/tier.h "promote_async") and what happens to the
// displaced VRAM expert (dropped to the SSD). Chosen by paired series of `nc run` on four conversations (tier.h
// "promote_async", measured tables). No single rate is the best
// everywhere: at the quiet-machine capacity (17 GB arena, 4-7 misses per token) 4 per token are 2 % SLOWER than no
// promotion at all and 1-2 per token 2 % faster; at a starved 6 GB arena (16-33 misses per token) 4 are 7 % faster
// than 2 and 22 % faster than none. Hence the adaptive default: 2 per token, 4 while the provider's load average
// exceeds 20 SSD loads per token (tprov.h). `--rebalance N` fixes the rate.
static const int kDefaultRebalance = 2;
static const int kDefaultRebalanceStarved = 4;
static const double kDefaultStarvedLoads = 20.0;
static const char* const kDefaultDemote = "smart";
// initial VRAM / RAM placement by the number of conversations that used an expert (usage file v2) or by raw uses
// (the earlier rule). See docs/DESIGN.md section 2 (placement by conversations) for the paired measurement that chose it.
static const char* const kDefaultPlaceBy = "conv";
// the derived expert-record file data\experts.ncx (docs/EXPFILE.md): "auto" = the project's file found by
// expfile_auto_path() below; "off" = the shards only. See docs/DESIGN.md section 2 (the derived expert file) for the measurements
// that chose these.
static const char* const kDefaultExpfile = "auto";
// The start-up fill of the VRAM slab reads the file too: 17 GB arena, 8029 experts, 4.30-4.39 s against 4.31-4.33 s with
// the slab from the shards (equal), 5.43-5.47 s from the shards only.
static const bool kDefaultExpfileVram = true;
// A miss alone on the SSD is read as 12 concurrent pieces: paired series, 1 piece / 4 / 12: 61.22 / 61.79 / 62.14 tokens/s at 17 GB (12 faster than 1 in 8 of 8 pairs, 17.06 -> 16.81 ms per token;
// read of a lone miss 0.83 -> 0.76 ms), 35.18 -> 35.62 tokens/s at 6 GB (6 of 6 pairs). Same tokens (it changes no byte).
// Only reads of the expert FILE are split. Splitting shard reads too was measured slower: a run without the file
// (--expfile off, no file, a refused or dropped file) fell to 44.8 tokens/s against 55.8 without splitting (a lone miss
// in 12 pieces from a shard: 2.2 ms instead of 0.84 ms). docs/DESIGN.md section 2 (the derived expert file).
static const int kDefaultMissSplit = 12;
// Placement of the CPU expert threads (ek::Pool, "Thread placement" in src/cpu/expert_kernel.h): the engine thread off
// the first physical core (where it measured slower; the likely reason, the GPU driver's interrupt work on logical CPU
// 0, was not measured) onto the last one, the helpers on the
// cores between, one thread per usable physical core minus one. Paired runs on the development machine (8-core Zen 5,
// 17 GiB arena, four reference conversations): about -0.6 ms per generated token (two paired series: -0.62 and -0.59),
// identical generated ids; a probe build before the change gave -0.7 to -1.1 on single conversations with a
// background load, a 6 GiB arena, the default arena and a process restricted to 6 cores (docs/DESIGN.md, "Thread
// placement"). off = fixed logical CPUs: the engine thread on logical CPU 0, one thread per physical core.
static const bool kDefaultThreadPlacement = true;

// --expfile auto: the environment variable NC_EXPFILE if it is set (a path, or "off"), else the first file that exists
// of <directory of nc.exe>\..\data\experts.ncx (the project layout: build\nc.exe, data\experts.ncx) and
// <directory of nc.exe>\data\experts.ncx. "" = none found (*looked lists the candidates). Whether the file belongs to the
// checkpoint in use is decided by the tier manager (identity, layout probe, spot check), never by its name or place.
static std::string exe_dir();
static std::string expfile_auto_path(std::string* looked) {
    const char* env = getenv("NC_EXPFILE");
    if (env && *env) { *looked = "NC_EXPFILE"; return strcmp(env, "off") == 0 ? std::string() : std::string(env); }
    const std::string d = exe_dir();
    const size_t cut = d.find_last_of("\\/");
    const std::string parent = cut == std::string::npos ? std::string(".") : d.substr(0, cut);     // no "..": a \\?\ path keeps it literally
    const std::string c1 = parent + "\\data\\experts.ncx", c2 = d + "\\data\\experts.ncx";
    *looked = c1 + ", " + c2;
    if (file_exists(c1)) return c1;
    if (file_exists(c2)) return c2;
    return std::string();
}

// run / bench sample from candidates selected on the GPU (Engine::step_cands, Sampler::sample_cands):
// the same token and the same random draw as the host path on the whole row (tests/t_gsamp.cpp), a few KB downloaded
// instead of the vocabulary. --gpu-sample off restores the full download.
static bool g_gpu_sample = true;

// layer-major ingestion of prompts (Engine::ingest, src/prefill; docs/DESIGN.md section 2, the layer-major ingestion pass). auto: a
// prompt whose part fed
// before the last token has at least kDefaultIngestMin tokens goes through the pass, shorter ones through token steps
// (the last prompt token is always a token step: its logits are the token path's own). See the same section for the
// measured crossover that chose the threshold and for the default accumulation order.
// Crossover (17 GB arena, first prompt of the process, single runs): token steps 2.47 s for 128 tokens and
// 2.61 s for 150; the pass 2.44 s (seq) at 128, 2.53 s (seq) / 2.30 s (mv) at 150, 2.80 / 2.63 s at 256 against 4.01 s by
// steps. Equal at ~128; from 150 the pass is faster in both orders, and below it the exact token path is kept.
static const int kDefaultIngestMin = 150;
// Accumulation order of the pass's dense products: mv = the token engine's mat-vec order. Measured against token steps
// (fp32 caches): 2K / 4K prompts: seq 7 / 12 routing set differences from token 1226 and last-rows logits
// within 1.0e-2 (KL 6e-8), mv 0 set differences and 2.7e-5 / 1.1e-4 (KL 1e-11); 16K: seq 20,092 set differences from
// token 1408 (a different trajectory), mv 432 scattered ones from token 3687. Cost: +6 % at 4K, +30 % at 16K (13.2
// against 10.2 s), faster below ~1K (no decode-once of the packed matrices).
static const char* const kDefaultGemmOrder = "mv";
struct IngestPolicy {
    int mode = 2;                // 0 = auto, 1 = pass (every prompt of >= 2 tokens), 2 = steps (set by open_session)
    int min_tokens = kDefaultIngestMin;
    IngestOptions io;
    bool pass_for(int n) const { return n >= 1 && (mode == 1 || (mode == 0 && n >= min_tokens)); }
};
static IngestPolicy g_ing;
// a pass refused for host memory: one warning line, also with --quiet (the prompt then goes through token steps, about
// ten times slower on long prompts)
static void warn_ingest_refused(const IngestStats& i) {
    if (i.status != 0 || i.note.rfind("host memory", 0) != 0) return;
    fprintf(stderr, "warning: %d prompt tokens fed token by token (much slower): too little RAM for the ingestion pass (%s). "
                    "Remedy: a smaller --ram-gb, close other programs, or a lower --ingest-keep-gb (now %.1f, at least 0.5)\n",
            i.tokens, i.note.c_str(), g_ing.io.host_keep_ram_gb);
}

// ------------------------------------------------------------------------------------------------ model set-up
struct Session {
    Checkpoint ck;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<DirectProvider> prov;        // --provider direct
    std::unique_ptr<CpuExperts> cpu;             // --provider tier
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tprov;
    ExpertProvider* base = nullptr;              // the provider in use (prov or tprov); null when the model has no MoE block
    std::unique_ptr<ReplayProvider> replay;      // bench --replay only: wraps base
    std::unique_ptr<MtpHead> mtp;                // --mtp on (destroyed before tprov/eng)
    gpu::dptr mtp_h_cur = 0;                     // device buffer holding h_P [dim] across MTP calls
    bool mtp_on = false;
    int draft_k = 1;
    f32 mtp_conf_thr = 0.65f;
    std::string mtp_head_name = "short64k";
    DirectOptions dopt;
    // what open_session decided, for the run.json echo of the effective options
    EngineOptions eo;
    TierOptions to;
    TierProviderOptions tpo;
    double la_min = 0;
    bool usage_present = false;          // the usage file existed before the run (whether or not it matched)
    int slab_start = 0;                  // expert slab slots once the session is open (after ensure_free)
    bool thread_placement = false;       // --thread-placement (tier provider)
    size_t n_experts = 0;                // routed experts of the trunk (n_moe x n_experts), tier provider
    ~Session() { if (mtp_h_cur) { gpu::release(mtp_h_cur); mtp_h_cur = 0; } }
    void reset_provider_stats() { if (prov) prov->reset_stats(); if (tiers) tiers->reset_stats(); if (mtp) mtp->reset_stats(); }
    std::string provider_stats() const { return replay ? replay->stats_line() : base ? base->stats_line() : std::string(); }
    void finish() { if (tiers) tiers->save_usage(); }
};

static std::string exe_dir() {
    wchar_t buf[1024];
    DWORD n = GetModuleFileNameW(nullptr, buf, 1024);
    std::wstring w(buf, n);
    size_t cut = w.find_last_of(L"\\/");
    if (cut != std::wstring::npos) w.resize(cut);
    int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), len, nullptr, nullptr);
    return s;
}

static GpuRule parse_rule(const std::string& s) {
    if (s == "none" || s == "cpu") return GpuRule::NONE;
    if (s == "even" || s == "mixed") return GpuRule::EVEN;
    if (s == "all" || s == "gpu") return GpuRule::ALL;
    die("unknown GPU rule \"%s\" (none|even|all)", s.c_str());
}

static void open_session(const Args& a, Session& s, bool trace, int max_blocks, const char* default_provider = "direct") {
    const std::string pv = a.str("provider", default_provider);
    if (pv != "direct" && pv != "tier") die("unknown provider \"%s\" (tier|direct)", pv.c_str());
    const ModelConfig& c = s.ck.cfg;
    const bool tier = pv == "tier" && c.n_moe > 0;
    const size_t rec = c.n_moe > 0 ? expert_bytes(c) : 1;
    const size_t n_exp = (size_t)c.n_moe * (size_t)c.n_experts;
    EngineOptions eo;
    eo.max_ctx = a.integer("ctx", kDefaultCtx);
    // attention caches: FP8 + FP8 indexer query + progressive reservation for run / bench (Mistral's serving default,
    // see kDefaultKv); check follows ref/ncref.py's default (fp32) unless told otherwise, since it must match the dump
    const std::string kv = a.str("kv", a.cmd == "check" ? "fp32" : kDefaultKv);
    if (kv != "fp32" && kv != "fp8") die("--kv must be fp32 or fp8");
    const std::string iq = a.str("iq", kv);
    if (iq != "fp32" && iq != "fp8") die("--iq must be fp32 or fp8");
    eo.kv_fp8 = kv == "fp8";
    eo.iq_fp8 = iq == "fp8";
    eo.kv_grow = !a.has("no-grow");
    eo.kv_chunk = (size_t)(a.num("kv-chunk-mb", 0) * 1048576.0);
    eo.kv_reserve = a.integer("kv-reserve", 0);
    // VRAM the engine leaves to the rest of the machine (the desktop compositor shares this GPU): the automatic slab size
    // leaves --vram-reserve-mb free, and a cache growth step keeps as much free (--headroom-mb, default = the reserve)
    const double reserve_mb = a.num("vram-reserve-mb", kDefaultVramReserveMb);
    if (reserve_mb < 0) die("--vram-reserve-mb must be >= 0");
    eo.vram_headroom = (size_t)(a.num("headroom-mb", reserve_mb) * 1048576.0);
    eo.handover_bytes = (size_t)(a.num("handover-mb", 256) * 1048576.0);
    eo.slab_chunk_slots = a.integer("slab-chunk", 32);
    eo.vram_reserve = (size_t)(reserve_mb * 1048576.0);
    eo.time_attn = false;       // bench --time-attn: switched on for a measured tail only (cmd_bench)
    if (eo.max_ctx < 1) die("--ctx must be >= 1");
    eo.vram_slots = a.integer("gpu-experts", 0);
    eo.trace = trace;
    eo.max_blocks = max_blocks;
    eo.verbose = !a.has("quiet");
    eo.flush = !a.has("no-flush");
    // block schedule and fusions (EngineOptions::sched / fuse / fuse_db): sched and fuse leave the results bit-identical;
    // fuse_db with 12-bit packing changes the last bits of the logits and can change generated ids (engine.h)
    {
        auto onoff = [&](const char* k, bool def) {
            if (!a.has(k)) return def;
            const std::string v = a.str(k);
            if (v != "on" && v != "off") die("--%s must be on or off", k);
            return v == "on";
        };
        const std::string sc = a.str("sched", "d");
        if (sc != "old" && sc != "d") die("--sched must be old or d");
        eo.sched = sc == "d" ? 1 : 0;
        eo.fuse = onoff("fuse", true);
        eo.fuse_db = onoff("fuse-db", true);
        g_gpu_sample = onoff("gpu-sample", true);
        eo.rank_sum = onoff("rank-sum", true);
        eo.cpu_early = onoff("cpu-early", true);
        eo.cuda_graph = onoff("cuda-graph", true);
        eo.head_split = onoff("head-split", true);
        eo.l3_warm = onoff("l3-warm", false);
        eo.regrow = onoff("regrow", true);
        eo.la_stats = onoff("la-stats", a.cmd == "bench");
        s.mtp_on = onoff("mtp", false);
        s.draft_k = a.integer("draft-k", 1);
        if (s.draft_k < 1 || s.draft_k > 3) die("--draft-k must be in 1..3");
        const double ct = a.num("mtp-conf-thr", 0.65);
        if (ct < 0.0 || ct >= 1.0) die("--mtp-conf-thr must be in [0.0, 1.0)");
        s.mtp_conf_thr = (f32)ct;
        s.mtp_head_name = a.str("mtp-head", "short64k");
        if (s.mtp_head_name != "full" && s.mtp_head_name != "split" && s.mtp_head_name != "int4" && s.mtp_head_name != "short64k")
            die("--mtp-head must be full, split, int4 or short64k");
        if (s.mtp_on && (!c.has_mtp || c.n_moe == 0))
            die("--mtp on requested, but checkpoint has no MTP head");
        if (s.mtp_on && (a.cmd == "run" || a.cmd == "bench")) {
            eo.enable_rollback = true;
            eo.keep_hidden = true;
            const size_t dh_est = (s.mtp_head_name == "int4") ? ((size_t)440 << 20) :
                                  (s.mtp_head_name == "short64k") ? ((size_t)112 << 20) : 0;
            eo.vram_extra_reserve = ((size_t)112 << 20) + dh_est;
        } else {
            s.mtp_on = false;
        }
    }
    {
        // layer-major ingestion: auto for run / chat / bench / serve, token steps elsewhere unless --ingest is given
        const std::string im = a.str("ingest", a.cmd == "run" || a.cmd == "bench" ? "auto" : "steps");
        if (im != "auto" && im != "pass" && im != "steps") die("--ingest must be auto, pass or steps");
        g_ing.mode = im == "auto" ? 0 : im == "pass" ? 1 : 2;
        g_ing.min_tokens = a.integer("ingest-min", kDefaultIngestMin);
        if (g_ing.min_tokens < 1) die("--ingest-min must be >= 1");
        g_ing.io.segment = a.integer("ingest-segment", 0);
        g_ing.io.seg_max = a.integer("ingest-seg-max", 65536);
        if (g_ing.io.segment < 0 || g_ing.io.seg_max < 2048) die("--ingest-segment must be >= 0 (0 = automatic) and --ingest-seg-max >= 2048");
        const std::string go = a.str("gemm-order", kDefaultGemmOrder);
        if (go != "seq" && go != "mv") die("--gemm-order must be seq or mv");
        g_ing.io.gemm_order = go == "mv" ? 1 : 0;
        g_ing.io.bank_sets = a.integer("ingest-sets", 1);
        if (g_ing.io.bank_sets != 1 && g_ing.io.bank_sets != 2) die("--ingest-sets must be 1 or 2");
        const std::string isrc = a.str("ingest-source", "tiers");
        if (isrc != "tiers" && isrc != "vram" && isrc != "ssd") die("--ingest-source must be tiers, vram or ssd");
        g_ing.io.src_vram = isrc != "ssd";
        g_ing.io.src_ram = isrc == "tiers";
        g_ing.io.host_threads = a.integer("ingest-threads", 7);
        if (g_ing.io.host_threads < 1 || g_ing.io.host_threads > 16) die("--ingest-threads must be in [1, 16]");
        g_ing.io.verbose = a.has("ingest-verbose");
        // RAM that must stay available while the pass runs (IngestOptions::host_keep_ram_gb, default 1.5)
        g_ing.io.host_keep_ram_gb = a.num("ingest-keep-gb", g_ing.io.host_keep_ram_gb);
        if (!(g_ing.io.host_keep_ram_gb >= 0.5) || !std::isfinite(g_ing.io.host_keep_ram_gb))
            die("--ingest-keep-gb must be a number of GB >= 0.5 (RAM that must stay available while the ingestion pass runs)");
        if (a.has("ingest-io")) {       // measurement: "inflight,buffers,run_records" of the pass's SSD reader
            if (sscanf(a.str("ingest-io").c_str(), "%d,%d,%d", &g_ing.io.io_inflight, &g_ing.io.io_buffers, &g_ing.io.io_run_records) != 3 ||
                g_ing.io.io_inflight < 1 || g_ing.io.io_buffers < 1 || g_ing.io.io_run_records < 1)
                die("--ingest-io must be INFLIGHT,BUFFERS,RUN_RECORDS (positive integers)");
        }
    }
    eo.fault = a.integer("fault", 0);                 // checker self-test (EngineOptions::fault)
    eo.fault_block = a.integer("fault-block", -1);
    // routing lookahead + prefetch (EngineOptions::lookahead): on by default only where something can be prefetched
    eo.lookahead = a.integer("lookahead", tier && (a.cmd == "run" || a.cmd == "bench") ? kDefaultLookahead : 0);
    eo.lookahead_depth = a.integer("lookahead-depth", 1);
    eo.lookahead2 = a.integer("lookahead-p2", -1);
    if (eo.lookahead < 0) die("--lookahead must be >= 0");
    if (eo.vram_slots < 0) die("--gpu-experts must be >= 0");
    if (tier && !a.has("gpu-experts")) {
        // VRAM tier size: measured by the engine once the dense model and the attention caches are loaded (the caches
        // take only their first chunks with progressive reservation, max_ctx * bytes per token without): everything that
        // is free then minus --vram-reserve-mb (EngineOptions::vram_slots = -1); --vram-gb caps it
        eo.vram_slots = -1;
        if (a.has("vram-gb")) eo.vram_slots_max = (int)std::min<double>((double)n_exp, std::max(0.0, a.num("vram-gb", 0) * 1e9 / (double)rec));
    }
    // 12-bit packing of the BF16 matrices (src/gpu/linear.h): process-wide, read by mat_upload, so it is set before the
    // engine uploads anything. --pack12 wins; else a non-empty NC_PACK12 (linear.cpp read it at start-up: "1" = on);
    // else the command's default (kDefaultPack12: run / bench).
    {
        const char* env = getenv("NC_PACK12");
        bool on = (a.cmd == "run" || a.cmd == "bench") ? kDefaultPack12 : false;
        if (env && *env) on = !strcmp(env, "1");
        if (a.has("pack12")) {
            const std::string v = a.str("pack12");
            if (v != "on" && v != "off" && v != "1" && v != "0") die("--pack12 must be on or off");
            on = v == "on" || v == "1";
        }
        gpu::linear_set_pack12(on);
        if (eo.verbose) fprintf(stderr, "dense weights: 12-bit packing of the large BF16 matrices %s\n", on ? "ON (--pack12 on)" : "off (--pack12 off)");
    }
    s.eng.reset(new Engine(s.ck, eo));
    eo.vram_slots = s.eng->slab_slots();
    if (s.mtp_on) {
        MtpOptions mo;
        mo.max_ctx = eo.max_ctx;
        mo.kv_fp8 = eo.kv_fp8;
        mo.iq_fp8 = eo.iq_fp8;
        mo.kv_grow = eo.kv_grow;
        mo.kv_chunk = eo.kv_chunk;
        mo.flush = eo.flush;
        mo.verbose = eo.verbose;
        mo.sched = eo.sched;
        mo.rank_sum = eo.rank_sum;
        mo.head_kind = s.mtp_head_name == "int4" ? MtpHeadKind::INT4 :
                       s.mtp_head_name == "short64k" ? MtpHeadKind::SHORT64K :
                       s.mtp_head_name == "split" ? MtpHeadKind::SPLIT : MtpHeadKind::FULL;
        s.mtp.reset(new MtpHead(s.ck, s.eng->output_mat(), nullptr, s.eng->slab(), mo, s.eng->output_split()));
        s.mtp_h_cur = gpu::alloc((size_t)c.dim * sizeof(f32));
        eo.vram_slots = s.eng->slab_slots(); // refresh in case MtpHead triggered a VRAM handover
    }
    if (a.has("route-log")) {       // binary trace of the routing: per MoE block evaluation, int32 block then top_k int32 expert ids
        FILE* rl = fopen(a.str("route-log").c_str(), "wb");
        if (!rl) die("cannot write %s", a.str("route-log").c_str());
        const int k = c.top_k;
        s.eng->set_route_hook([rl, k](int block, const f32*, int* ids, f32*) {
            fwrite(&block, 4, 1, rl);
            fwrite(ids, 4, (size_t)k, rl);
        });
    }
    if (tier) {
        {
            // CPU expert threads: --threads N (0 / absent = the pool's default) and where they run (kDefaultThreadPlacement)
            const std::string tp = a.str("thread-placement", kDefaultThreadPlacement ? "on" : "off");
            if (tp != "on" && tp != "off") die("--thread-placement must be on or off");
            s.thread_placement = tp == "on";
            s.n_experts = n_exp;
            s.cpu.reset(new CpuExperts(c, a.integer("threads", 0), s.thread_placement));
            if (eo.verbose && s.cpu->fast()) fprintf(stderr, "cpu experts: %s\n", s.cpu->placement().c_str());
        }
        TierOptions to;
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof ms;
        GlobalMemoryStatusEx(&ms);
        const double gib = 1024.0 * 1024.0 * 1024.0;
        const size_t n_exp_managed = s.mtp_on ? (size_t)(c.n_moe + 1) * (size_t)c.n_experts : n_exp;
        const double rest = (double)(n_exp_managed - (size_t)eo.vram_slots) * (double)rec;      // everything that is not in VRAM
        double ram = a.has("ram-gb") ? a.num("ram-gb", 0) * gib : (double)ms.ullAvailPhys - a.num("reserve-gb", 3.0) * gib;
        ram = std::max(ram, 64.0 * (double)rec);
        to.ram_bytes = (size_t)std::min(rest, ram);
        to.vram_slots = eo.vram_slots;
        to.usage_path = a.str("usage", exe_dir() + "\\usage.bin");
        s.usage_present = file_exists(to.usage_path);
        to.n_moe = s.mtp_on ? c.n_moe + 1 : 0;
        to.max_batch = s.mtp_on ? 4 : 1;
        to.mtp_ord = s.mtp_on ? c.n_moe : -1;
        to.lock_memory = !a.has("no-lock");
        to.half_life_tokens = a.num("half-life", 50.0);     // measured on real routing traces: 50 tokens halves the misses of 2000
        to.prefetch_inflight = a.integer("pf-inflight", to.prefetch_inflight);
        to.prefetch_queue = a.integer("pf-queue", to.prefetch_queue);
        to.prefetch_yield = a.has("pf-yield");
        to.prefetch_offload = !a.has("pf-no-offload");
        to.prefetch_arm = !a.has("pf-no-arm");
        to.promote_ratio = (f32)a.num("promote-ratio", to.promote_ratio);
        to.promote_margin = (f32)a.num("promote-margin", to.promote_margin);
        {
            const std::string dm = a.str("demote", kDefaultDemote);
            if (dm != "ram" && dm != "ssd" && dm != "smart") die("--demote must be ram, ssd or smart");
            to.demote_keep = dm == "ram";
            to.demote_selective = dm == "smart";
        }
        {
            auto onoff_t = [&](const char* k, bool def) {
                if (!a.has(k)) return def;
                const std::string v = a.str(k);
                if (v != "on" && v != "off") die("--%s must be on or off", k);
                return v == "on";
            };
            to.miss_offload = onoff_t("miss-offload", false);
            to.pf_split = onoff_t("pf-split", false);
            const bool io_pl = onoff_t("io-placement", false);
            if (io_pl && s.thread_placement && s.cpu && s.cpu->fast()) {
                u64 used = 0;
                for (int t = 0; t < s.cpu->threads(); t++) used |= s.cpu->thread_mask(t);
                DWORD len = 0;
                GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
                std::vector<char> buf(len ? len : 1);
                if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
                    for (DWORD off = 0; off < len;) {
                        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
                        if (p->Relationship == RelationProcessorCore && p->Processor.GroupMask[0].Group == 0) {
                            const u64 cm = (u64)p->Processor.GroupMask[0].Mask;
                            if (cm && (cm & used) == 0) { to.io_affinity = cm; break; }
                        }
                        off += p->Size;
                    }
                }
                if (eo.verbose && to.io_affinity)
                    fprintf(stderr, "tiers: I/O threads pinned to affinity mask 0x%llx\n", (unsigned long long)to.io_affinity);
            }
        }
        {
            // initial placement statistic: conversations that routed the expert (usage file v2), or raw uses
            const std::string pb = a.str("place-by", kDefaultPlaceBy);
            if (pb != "conv" && pb != "uses") die("--place-by must be conv or uses");
            to.place_by_conv = pb == "conv";
        }
        {
            const std::string fp = a.str("first-placement", "id");
            if (fp != "id" && fp != "interleave") die("--first-placement must be id or interleave");
            to.interleave = fp == "interleave";
        }
        to.verbose = eo.verbose;
        {
            // the expert-record file: auto (default) | off | PATH; refusals are reported by the tier manager in one line
            const std::string xs = a.str("expfile", kDefaultExpfile);
            if (xs == "off") to.expfile_path.clear();
            else if (xs == "auto") {
                std::string looked;
                to.expfile_path = expfile_auto_path(&looked);
                if (to.expfile_path.empty() && eo.verbose)
                    fprintf(stderr, "tiers: expert file: none found (%s); experts are read from the checkpoint shards\n", looked.c_str());
            } else to.expfile_path = xs;
            to.expfile_verify = a.has("expfile-verify");
            const std::string xv = a.str("expfile-vram", kDefaultExpfileVram ? "on" : "off");
            if (xv != "on" && xv != "off") die("--expfile-vram must be on or off");
            to.expfile_vram = xv == "on";
            to.expfile_spot = a.integer("expfile-spot", to.expfile_spot);
            to.miss_split = a.integer("miss-split", kDefaultMissSplit);
            if (to.miss_split < 1 || to.miss_split > 16) die("--miss-split must be in [1, 16]");
            if (to.expfile_spot < 0 || to.expfile_spot > 1000) die("--expfile-spot must be in [0, 1000]");
        }
        if (eo.verbose)
            fprintf(stderr, "tiers: %zu experts of %.2f MB: %d in VRAM (%.2f GB), RAM arena %.2f GB (%zu experts, %.1f GB available), %zu on SSD\n",
                    n_exp, (double)rec / 1e6, eo.vram_slots, (double)eo.vram_slots * (double)rec / 1e9, (double)to.ram_bytes / gib,
                    to.ram_bytes / rec, (double)ms.ullAvailPhys / gib,
                    n_exp - (size_t)eo.vram_slots - std::min(n_exp - (size_t)eo.vram_slots, to.ram_bytes / rec));
        s.tiers.reset(new Tiers(s.ck, s.eng->slab(), *s.cpu, to));
        s.tiers->load_initial();
        const size_t n_exp_managed_chk = s.mtp_on ? (size_t)(c.n_moe + 1) * (size_t)c.n_experts : n_exp;
        if (eo.lookahead > 0 && !a.has("lookahead") && (size_t)s.tiers->n_vram_slots() + (size_t)s.tiers->n_ram_slots() >= n_exp_managed_chk) {
            s.eng->set_lookahead(false);       // every expert is resident: nothing to prefetch, so do not pay for the prediction
            if (eo.verbose) fprintf(stderr, "lookahead: off (no expert on the SSD)\n");
        }
        TierProviderOptions tpo;
        tpo.rebalance_every = a.integer("rebalance-every", 1);
        tpo.rebalance_async = !a.has("rebalance-sync");
        // rate: --rebalance N is a FIXED rate; without it the adaptive default (asynchronous promotions), or 1 per token
        // for --rebalance-sync (the earlier behaviour: a synchronous move costs ~1 ms of the token)
        tpo.rebalance_moves = a.integer("rebalance", tpo.rebalance_async ? kDefaultRebalance : 1);
        tpo.rebalance_moves_starved = a.integer("rebalance-starved", a.has("rebalance") || !tpo.rebalance_async ? 0 : kDefaultRebalanceStarved);
        tpo.rebalance_starved_loads = a.num("starved-loads", kDefaultStarvedLoads);
        if (tpo.rebalance_moves < 0 || tpo.rebalance_moves_starved < 0 || tpo.rebalance_starved_loads < 0)
            die("--rebalance, --rebalance-starved and --starved-loads must be >= 0");
        // lookahead gate (tprov.h): measured, the lookahead costs 3.6-4.4 % when nothing is loaded from the SSD
        const double la_min = a.num("lookahead-min", kDefaultLookaheadMin);
        if (la_min < 0) die("--lookahead-min must be >= 0");
        tpo.lookahead_off_loads = la_min;
        tpo.lookahead_on_loads = la_min > 0 ? la_min + 2.0 : 0.0;
        tpo.refill_per_token = a.integer("refill", tpo.refill_per_token);
        tpo.save_every = a.integer("save-every", tpo.save_every);
        tpo.verbose = eo.verbose;
        if (tpo.refill_per_token < 0 || tpo.save_every < 0) die("--refill and --save-every must be >= 0");
        s.tprov.reset(new TierProvider(*s.tiers, tpo));
        s.base = s.tprov.get();
        s.eng->set_provider(s.base);
        if (s.mtp) s.mtp->set_provider(s.base, s.eng->slab());
        // VRAM hand-over: growing attention caches take slab slots back; the tier manager vacates them first
        const bool la_was_off = eo.lookahead > 0 && !a.has("lookahead") && !s.eng->lookahead_active();
        Session* sp = &s;
        s.eng->set_vram_grow([sp](int n) { return sp->tprov->grow_vram(n); });
        s.eng->set_vram_vacate([sp, la_was_off](int keep) {
            const int n = sp->tprov->vacate_vram(keep);
            // the lookahead was switched off because nothing was on the SSD; vacated experts may be there now
            if (la_was_off && sp->tiers->stats().vac_to_ssd > 0 && !sp->eng->lookahead_active()) {
                sp->eng->set_lookahead(true);
                if (sp->eng->options().verbose) fprintf(stderr, "lookahead: on (the VRAM hand-over moved experts to the SSD)\n");
            }
            return n;
        });
        // the slab was sized before the tier manager registered its RAM arena with the driver and before the kernels were
        // loaded: give back what those took out of --vram-reserve-mb
        s.eng->ensure_free();
        s.eo = eo;
        s.to = to;
        s.tpo = tpo;
        s.la_min = la_min;
        s.slab_start = s.eng->slab_slots();
        return;
    }
    s.eo = eo;
    s.slab_start = s.eng->slab_slots();
    s.dopt.cache_records = a.integer("cache", 320);
    s.dopt.threads = a.integer("threads", 4);
    s.dopt.scalar = a.has("scalar");
    s.dopt.rule = eo.vram_slots > 0 ? parse_rule(a.str("gpu-rule", "even")) : GpuRule::NONE;
    if (s.eng->cfg().n_moe > 0) {
        s.prov.reset(new DirectProvider(s.ck, s.dopt, s.eng->slab()));
        s.base = s.prov.get();
        s.eng->set_provider(s.prov.get());
        if (s.mtp) { s.mtp->set_provider(s.base, s.eng->slab()); s.eng->ensure_free(); }
    }
}

// One token through the whole engine so that every kernel is compiled before anything is timed.
// cands: the command samples from GPU candidates (run / bench with --gpu-sample on): the warm-up step then goes through
// step_cands, so that the candidate kernels are compiled (and their VRAM is counted by ensure_free) here and not
// inside the first sampled step of the conversation (measured: ~10 ms of the time to the first token).
static void warm_up(Session& s, int token, bool cands = false) {
    Timer t;
    if (cands) s.eng->step_cands(token, 0.0f);
    else s.eng->step(token, true);
    if (s.mtp) {
        s.mtp->step_dev(token, s.eng->hidden_dev(0), 0, true);
        s.mtp->argmax();
        int wt[2] = {token, token};
        LogitCands wc[2];
        s.eng->step_batch(wt, 2, true, cands, 0.0f, cands ? wc : nullptr, nullptr);
        s.eng->rollback(0);
        s.mtp->reset();
    }
    // the warm-up token is not a conversation of the user's: without this every start of run / bench counted
    // one more "conversation" of the 280 experts the BOS token routes in the usage file (--place-by conv, conv_min)
    if (s.tiers) s.tiers->conversation_abort();
    s.eng->reset();
    s.eng->ensure_free();          // the compiled kernels took some VRAM too
    s.eng->reset_stats();
    s.reset_provider_stats();
    s.slab_start = s.eng->slab_slots();
    if (s.eng->options().verbose) fprintf(stderr, "warm-up token (kernel compilation): %.2f s; %.2f GB VRAM free\n", t.sec(), (double)gpu::mem_free() / 1e9);
}

// ------------------------------------------------------------------------------------------------ generation
struct GenStats {
    int n_prompt = 0, n_gen = 0;
    double t_prefill = 0, t_gen = 0;
    bool eos = false, ctx_full = false;
    // the layer-major pass over the prompt (all tokens but the last), when the policy chose it
    bool ing_tried = false;
    IngestStats ing;
    // MTP speculative decoding stats
    u64 mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0, mtp_emitted = 0, mtp_gate_skip = 0;
    double mtp_draft_s = 0, mtp_verify_s = 0, mtp_catchup_s = 0;
};

struct MtpGenCfg {
    MtpHead* mtp = nullptr;
    gpu::dptr h_cur = 0;
    int draft_k = 1;
    f32 conf_thr = 0.65f;
    std::vector<f32>* h_last_io = nullptr;
};

// Per generated token (means hide the bursts): wall time between two consecutive sampled tokens (one engine
// step + one sample) and the SSD misses / loads of that engine step (Tiers::Stats::misses; loads = misses + speculative
// reads the step took over while in flight).
struct TokLog {
    std::vector<double> ms;
    std::vector<double> misses, loads;
    Tiers* tiers = nullptr;
};

// CPU accounting of a measurement window: wall clock, busy CPU time of the
// whole machine (GetSystemTimes: kernel - idle + user, all logical CPUs) and CPU time of this process (GetProcessTimes).
// foreign CPU of a window = machine busy - process (interrupt / DPC time of our own I/O counts as foreign).
// Two parts of the "foreign" time are kernel work that the engine itself causes and that Windows does not charge to the
// process: DPC + interrupt time (NVMe completions of the expert reads, the GPU driver) and the System process (pid 4:
// memory manager, driver worker threads). They are reported separately (dpc_s, system_process_s) so that a real
// disturbance (another program) can be told apart; foreign_cpu_s itself is machine busy - process.
struct CpuSnap {
    double wall = 0, sys_busy = 0, proc = 0;
    double dpc = 0, sysproc = 0;          // machine DPC + interrupt time, System process CPU (-1 if unavailable)
};
static double ft_sec(const FILETIME& f) { return (double)(((u64)f.dwHighDateTime << 32) | f.dwLowDateTime) * 1e-7; }
static double dpc_interrupt_sec() {
    // NtQuerySystemInformation(SystemProcessorPerformanceInformation = 8): per CPU {Idle, Kernel, User, Dpc, Interrupt
    // (100 ns units), InterruptCount}
    struct Perf { LARGE_INTEGER idle, kernel, user, dpc, intr; ULONG count; };
    typedef LONG(WINAPI * Fn)(int, void*, ULONG, ULONG*);
    static Fn fn = (Fn)(void*)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation");
    if (!fn) return -1;
    Perf p[256];
    ULONG got = 0;
    if (fn(8, p, sizeof p, &got) != 0) return -1;
    double s = 0;
    for (ULONG i = 0; i < got / sizeof(Perf); i++) s += (double)(p[i].dpc.QuadPart + p[i].intr.QuadPart) * 1e-7;
    return s;
}
// CPU time of the System process (pid 4). OpenProcess(4) is refused without privileges; the process list of
// NtQuerySystemInformation (SystemProcessInformation = 5) needs no handle and gives the same figure as Win32_Process
// (0.7 ms per call). x64 layout of SYSTEM_PROCESS_INFORMATION: NextEntryOffset at 0,
// UserTime at 0x28, KernelTime at 0x30, UniqueProcessId at 0x50.
static double system_process_sec() {
    typedef LONG(WINAPI * Fn)(int, void*, ULONG, ULONG*);
    static Fn fn = (Fn)(void*)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation");
    if (!fn) return -1;
    static std::vector<u8> buf((size_t)1 << 20);
    for (int tries = 0; tries < 4; tries++) {
        ULONG got = 0;
        const LONG st = fn(5, buf.data(), (ULONG)buf.size(), &got);
        if (st == (LONG)0xC0000004) {            // STATUS_INFO_LENGTH_MISMATCH: more processes / threads than the buffer holds
            buf.resize(std::max(buf.size() * 2, (size_t)got + 65536));
            continue;
        }
        if (st != 0) return -1;
        for (size_t off = 0; off + 0x58 <= buf.size();) {
            u32 next;
            i64 user, kernel;
            u64 pid;
            memcpy(&next, &buf[off], 4);
            memcpy(&user, &buf[off + 0x28], 8);
            memcpy(&kernel, &buf[off + 0x30], 8);
            memcpy(&pid, &buf[off + 0x50], 8);
            if (pid == 4) return (double)(user + kernel) * 1e-7;
            if (!next) break;
            off += next;
        }
        return -1;
    }
    return -1;
}
static double wall_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static CpuSnap cpu_snap() {
    CpuSnap s;
    s.wall = wall_now();
    FILETIME i, k, u, c, e, pk, pu;
    if (GetSystemTimes(&i, &k, &u)) s.sys_busy = ft_sec(k) - ft_sec(i) + ft_sec(u);
    if (GetProcessTimes(GetCurrentProcess(), &c, &e, &pk, &pu)) s.proc = ft_sec(pk) + ft_sec(pu);
    s.dpc = dpc_interrupt_sec();
    s.sysproc = system_process_sec();
    return s;
}
// Seconds since this process was created (GetProcessTimes creation time against the precise system clock).
static double since_process_start() {
    FILETIME c, e, k, u, now;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return -1;
    GetSystemTimePreciseAsFileTime(&now);
    return ft_sec(now) - ft_sec(c);
}
static double ram_free_gib() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    return (double)ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
}
static double g_ram_free_start = 0;      // top of main()

// optional controls and probes of generate()
struct GenCtl {
    const std::vector<int>* force = nullptr;     // --force-ids: the engine is fed these ids instead of the sampled ones
    int forced = 0, forced_match = 0;            // forced ids used / equal to the sampler's own choice
    std::vector<int>* fed = nullptr;             // every id fed to the engine is appended (session save)
    std::function<void(int n_gen)> after_token;  // after on_token, before the token is fed (session --save-at)
    // windows (always filled): c0 = start of generate (prompt handed over), c1 = end of the prefill (= g.t_prefill),
    // c2 = after the last sample. e1 / t1: engine and tier statistics at c1 (t1 only when tiers is set).
    CpuSnap c0, c1, c2;
    EngineStats e1;
    Tiers* tiers = nullptr;
    Tiers::Stats t1;
    double ttft = -1;                            // seconds from c0 to the first sampled token
};

// Feeds `feed` (not empty), then samples up to max_new tokens. on_token is called for every sampled token; the last
// sampled token is NOT fed to the engine (the caller keeps it in `unfed` to continue the conversation).
// max_new <= 0 (prefill only): the last prompt position's logits are computed and downloaded, then generate returns.
template <class F>
static GenStats generate(Engine& eng, Sampler& smp, const std::vector<int>& feed, int max_new, int eos, int* unfed, F&& on_token,
                         bool all_logits = false, TokLog* tl = nullptr, GenCtl* ctl = nullptr, MtpGenCfg* mtp_cfg = nullptr) {
    GenStats g;
    GenCtl ctl_local;
    GenCtl& C = ctl ? *ctl : ctl_local;
    const int vocab = eng.cfg().vocab;
    const int dim = eng.cfg().dim;
    const bool has_mtp = mtp_cfg && mtp_cfg->mtp && mtp_cfg->h_cur;
    const bool use_mtp = has_mtp && !all_logits && !C.force && !C.after_token && max_new > 0;
    g.n_prompt = (int)feed.size();
    *unfed = -1;
    C.c0 = C.c1 = C.c2 = cpu_snap();
    C.e1 = eng.stats();
    if (C.tiers) C.t1 = C.tiers->stats();
    if (eng.pos() + (int)feed.size() > eng.options().max_ctx) { g.ctx_full = true; return g; }
    Timer t;
    const f32* logits = nullptr;
    const LogitCands* cd = nullptr;
    f32 delta = 0.0f;
    // all_logits (bench --logits: "every step costs what a generation step costs" with the whole row on the host) keeps
    // the full download at the sampled steps too (the candidates path would make them cheaper than the prompt steps)
    const bool gs = g_gpu_sample && !all_logits && smp.cand_delta(&delta);
    auto step_logits = [&](int tk) {          // a step whose logits are sampled
        if (gs) {
            cd = eng.step_cands(tk, delta);
            logits = cd ? nullptr : eng.fetch_logits();      // too many candidates: the whole row
        } else {
            cd = nullptr;
            logits = eng.step(tk, true);
        }
    };
    const int pos_start = eng.pos();
    if (has_mtp && pos_start > 0 && mtp_cfg->h_last_io && (int)mtp_cfg->h_last_io->size() == dim)
        mtp_cfg->mtp->step(feed[0], mtp_cfg->h_last_io->data(), pos_start - 1, false);
    size_t first = 0;
    // everything but the last prompt token through the layer-major pass when the policy says so (the last token is a
    // token step: its logits, the sampler and the provider are the token path's own); when the pass is not run (plan does
    // not fit, host memory) the tokens go through step() below
    {
        const int n_pass = (int)feed.size() - 1;
        if (g_ing.pass_for(n_pass)) {
            g.ing_tried = true;
            IngestOptions io = g_ing.io;
            std::vector<f32> h_ing;
            if (has_mtp) io.h_out = &h_ing;
            if (eng.ingest(feed.data(), n_pass, io, &g.ing) == n_pass) {
                if (has_mtp) {
                    for (int p = 0; p < n_pass; p++)
                        mtp_cfg->mtp->step(feed[(size_t)p + 1], h_ing.data() + (size_t)p * (size_t)dim, pos_start + p, false);
                }
                first = (size_t)n_pass;
                if (C.fed) C.fed->insert(C.fed->end(), feed.begin(), feed.begin() + n_pass);
            } else warn_ingest_refused(g.ing);
        }
    }
    for (size_t i = first; i < feed.size(); i++) {
        if (has_mtp && i > first)
            mtp_cfg->mtp->step_dev(feed[i], mtp_cfg->h_cur, eng.pos() - 1, false);
        if (i + 1 == feed.size()) {
            if (max_new > 0) step_logits(feed[i]);
            else logits = eng.step(feed[i], true);      // prefill only: up to the last position's logits
        } else logits = eng.step(feed[i], all_logits);
        if (has_mtp) gpu::copy(mtp_cfg->h_cur, eng.hidden_dev(0), (size_t)dim * sizeof(f32));
        if (C.fed) C.fed->push_back(feed[i]);
    }
    g.t_prefill = t.sec();
    // the snapshots are taken BEFORE the generation timer starts (a CpuSnap costs ~0.7 ms since it reads
    // the System process): the printed tokens/s are not charged for the instrumentation; the "generation" window of
    // run.json starts at c1's wall clock, i.e. it contains these few hundred microseconds
    C.c1 = cpu_snap();
    C.e1 = eng.stats();
    if (C.tiers) C.t1 = C.tiers->stats();
    C.c2 = C.c1;
    t.reset();
    if (tl) { tl->ms.clear(); tl->misses.clear(); tl->loads.clear(); }
    double t_prev = 0;
    u64 m0 = 0, l0 = 0;
    auto counters = [&](u64* m, u64* l) {
        if (!tl || !tl->tiers) { *m = *l = 0; return; }
        const Tiers::Stats s = tl->tiers->stats();
        *m = s.misses;
        *l = s.misses + s.pf_used_inflight;
    };
    if (use_mtp) {
        MtpHead* mtp = mtp_cfg->mtp;
        int tok = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
        if (tok < 0) {
            if (!logits) logits = eng.fetch_logits();
            tok = smp.sample(logits, vocab);
        }
        g.n_gen++;
        g.t_gen = t.sec();
        C.ttft = wall_now() - C.c0.wall;
        t_prev = g.t_gen;
        *unfed = tok;
        on_token(tok);
        if (tok == eos) { g.eos = true; }
        int s = tok;
        while (!g.eos && g.n_gen < max_new) {
            if (eng.pos() >= eng.options().max_ctx) { g.ctx_full = true; break; }
            const int P = eng.pos() - 1;
            const int max_room = std::min({mtp_cfg->draft_k, max_new - g.n_gen - 1, eng.options().max_ctx - eng.pos() - 1});
            if (max_room <= 0) {
                counters(&m0, &l0);
                mtp->step_dev(s, mtp_cfg->h_cur, P, false);
                step_logits(s);
                gpu::copy(mtp_cfg->h_cur, eng.hidden_dev(0), (size_t)dim * sizeof(f32));
                if (C.fed) C.fed->push_back(s);
                *unfed = -1;
                tok = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
                if (tok < 0) {
                    if (!logits) logits = eng.fetch_logits();
                    tok = smp.sample(logits, vocab);
                }
                g.n_gen++;
                g.t_gen = t.sec();
                if (tl) {
                    tl->ms.push_back((g.t_gen - t_prev) * 1e3);
                    u64 m1, l1; counters(&m1, &l1);
                    tl->misses.push_back((double)(m1 >= m0 ? m1 - m0 : m1));
                    tl->loads.push_back((double)(l1 >= l0 ? l1 - l0 : l1));
                }
                t_prev = g.t_gen;
                *unfed = tok; s = tok;
                on_token(tok);
                if (tok == eos) { g.eos = true; break; }
                continue;
            }
            counters(&m0, &l0);
            int d[3] = {0, 0, 0};
            int k_used = 0;
            {
                Timer td;
                mtp->step_dev(s, mtp_cfg->h_cur, P, true);
                d[0] = mtp->argmax();
                const f32 p0 = mtp->max_prob();
                if (!(mtp_cfg->conf_thr > 0.0f && p0 < mtp_cfg->conf_thr)) {
                    k_used = 1;
                    for (int j = 1; j < max_room; j++) {
                        mtp->step_dev(d[j - 1], mtp->hidden_dev(), P + j, true);
                        const int dj = mtp->argmax();
                        const f32 pj = mtp->max_prob();
                        if (mtp_cfg->conf_thr > 0.0f && pj < mtp_cfg->conf_thr) break;
                        d[j] = dj;
                        k_used++;
                    }
                }
                g.mtp_draft_s += td.sec();
            }
            if (k_used == 0) {
                g.mtp_gate_skip++;
                step_logits(s);
                gpu::copy(mtp_cfg->h_cur, eng.hidden_dev(0), (size_t)dim * sizeof(f32));
                if (C.fed) C.fed->push_back(s);
                *unfed = -1;
                tok = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
                if (tok < 0) {
                    if (!logits) logits = eng.fetch_logits();
                    tok = smp.sample(logits, vocab);
                }
                g.n_gen++;
                g.t_gen = t.sec();
                if (tl) {
                    tl->ms.push_back((g.t_gen - t_prev) * 1e3);
                    u64 m1, l1; counters(&m1, &l1);
                    tl->misses.push_back((double)(m1 >= m0 ? m1 - m0 : m1));
                    tl->loads.push_back((double)(l1 >= l0 ? l1 - l0 : l1));
                }
                t_prev = g.t_gen;
                *unfed = tok; s = tok;
                on_token(tok);
                if (tok == eos) { g.eos = true; break; }
                continue;
            }
            const int B = k_used + 1;
            int vtok[4] = {s, d[0], d[1], d[2]};
            LogitCands cands[4];
            const f32* lrows[4] = {};
            {
                Timer tv;
                eng.step_batch(vtok, B, true, gs, delta, gs ? cands : nullptr, lrows);
                g.mtp_verify_s += tv.sec();
            }
            int a = 0, nxt = -1;
            bool eos_in_draft = false;
            auto sample_row = [&](int r) -> int {
                int y = (gs && cands[r].n > 0) ? smp.sample_cands(cands[r].id, cands[r].val, cands[r].n, cands[r].max) : -1;
                if (y < 0) {
                    const f32* row = lrows[r] ? lrows[r] : eng.fetch_logits_row(r);
                    y = smp.sample(row, vocab);
                }
                return y;
            };
            for (int j = 0; j < k_used; j++) {
                const int y = sample_row(j);
                if (y == d[j]) {
                    a++;
                    if (y == eos) { eos_in_draft = true; break; }
                } else {
                    nxt = y;
                    break;
                }
            }
            if (!eos_in_draft && a == k_used) nxt = sample_row(k_used);
            g.mtp_rounds++;
            g.mtp_drafted += (u64)k_used;
            g.mtp_accepted += (u64)a;
            if (eos_in_draft) {
                eng.rollback(P + 1 + a);
                if (C.fed) {
                    C.fed->push_back(s);
                    for (int j = 0; j < a - 1; j++) C.fed->push_back(d[j]);
                }
                gpu::copy(mtp_cfg->h_cur, eng.hidden_dev(a - 1), (size_t)dim * sizeof(f32));
                {
                    Timer tc;
                    mtp->truncate(P + 1);
                    for (int j = 0; j < a - 1; j++) mtp->step_dev(d[j], eng.hidden_dev(j), P + 1 + j, false);
                    g.mtp_catchup_s += tc.sec();
                }
                g.t_gen = t.sec();
                const double r_ms = (g.t_gen - t_prev) * 1e3;
                u64 m1, l1; counters(&m1, &l1);
                const double dm = (double)(m1 >= m0 ? m1 - m0 : m1) / (double)a;
                const double dl = (double)(l1 >= l0 ? l1 - l0 : l1) / (double)a;
                for (int j = 0; j < a; j++) {
                    g.n_gen++;
                    g.mtp_emitted++;
                    if (tl) { tl->ms.push_back(r_ms / (double)a); tl->misses.push_back(dm); tl->loads.push_back(dl); }
                    on_token(d[j]);
                }
                t_prev = g.t_gen;
                *unfed = eos;
                g.eos = true;
                break;
            }
            if (a < k_used) eng.rollback(P + 2 + a);
            if (C.fed) {
                C.fed->push_back(s);
                for (int j = 0; j < a; j++) C.fed->push_back(d[j]);
            }
            gpu::copy(mtp_cfg->h_cur, eng.hidden_dev(a), (size_t)dim * sizeof(f32));
            {
                Timer tc;
                mtp->truncate(P + 1);
                for (int j = 0; j < a; j++) mtp->step_dev(d[j], eng.hidden_dev(j), P + 1 + j, false);
                g.mtp_catchup_s += tc.sec();
            }
            const int n_emit = a + 1;
            g.t_gen = t.sec();
            const double r_ms = (g.t_gen - t_prev) * 1e3;
            u64 m1, l1; counters(&m1, &l1);
            const double dm = (double)(m1 >= m0 ? m1 - m0 : m1) / (double)n_emit;
            const double dl = (double)(l1 >= l0 ? l1 - l0 : l1) / (double)n_emit;
            for (int j = 0; j < a; j++) {
                g.n_gen++;
                g.mtp_emitted++;
                if (tl) { tl->ms.push_back(r_ms / (double)n_emit); tl->misses.push_back(dm); tl->loads.push_back(dl); }
                on_token(d[j]);
            }
            g.n_gen++;
            g.mtp_emitted++;
            if (tl) { tl->ms.push_back(r_ms / (double)n_emit); tl->misses.push_back(dm); tl->loads.push_back(dl); }
            on_token(nxt);
            t_prev = g.t_gen;
            *unfed = nxt;
            s = nxt;
            if (nxt == eos) { g.eos = true; break; }
            if (g.n_gen >= max_new) break;
        }
        if (g.n_gen > 0) C.c2 = cpu_snap();
        if (has_mtp && mtp_cfg->h_last_io && eng.pos() > 0) {
            mtp_cfg->h_last_io->resize((size_t)dim);
            gpu::download(mtp_cfg->h_last_io->data(), mtp_cfg->h_cur, (size_t)dim * sizeof(f32));
        }
        return g;
    }
    while (g.n_gen < max_new) {
        int tok = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
        if (tok < 0) {                          // no candidates, or they cannot decide (non-finite maximum): the whole row
            if (!logits) logits = eng.fetch_logits();
            tok = smp.sample(logits, vocab);
        }
        if (C.force) {                          // replay: the sampler has drawn as usual (same random stream); feed the forced id
            if (g.n_gen >= (int)C.force->size()) break;
            const int f = (*C.force)[(size_t)g.n_gen];
            C.forced++;
            C.forced_match += f == tok;
            tok = f;
        }
        g.n_gen++;
        g.t_gen = t.sec();
        if (g.n_gen == 1) C.ttft = wall_now() - C.c0.wall;      // wall clock: includes the snapshots between the two timers
        if (tl && g.n_gen > 1) {
            tl->ms.push_back((g.t_gen - t_prev) * 1e3);
            u64 m1, l1;
            counters(&m1, &l1);
            tl->misses.push_back((double)(m1 >= m0 ? m1 - m0 : m1));      // the counters may have been reset in between
            tl->loads.push_back((double)(l1 >= l0 ? l1 - l0 : l1));
        }
        t_prev = g.t_gen;
        *unfed = tok;
        on_token(tok);
        if (C.after_token) C.after_token(g.n_gen);
        if (tok == eos) { g.eos = true; break; }
        if (g.n_gen == max_new) break;
        if (C.force && g.n_gen >= (int)C.force->size()) break;
        if (eng.pos() >= eng.options().max_ctx) { g.ctx_full = true; break; }
        counters(&m0, &l0);
        step_logits(tok);
        if (C.fed) C.fed->push_back(tok);
        *unfed = -1;
    }
    if (g.n_gen > 0) C.c2 = cpu_snap();         // end of the generation window (the last sample + its on_token)
    if (has_mtp && mtp_cfg->h_last_io && eng.pos() > 0) {
        mtp_cfg->h_last_io->resize((size_t)dim);
        gpu::download(mtp_cfg->h_last_io->data(), mtp_cfg->h_cur, (size_t)dim * sizeof(f32));
    }
    return g;
}

// "median X, p90 X, p99 X, max X" (nearest-rank percentiles)
static std::string dist_line(std::vector<double> v, const char* fmt) {
    if (v.empty()) return "(none)";
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)std::ceil(p * (double)v.size()) - (p > 0 ? 1 : 0))]; };
    double sum = 0;
    for (double x : v) sum += x;
    std::string f = strf("mean %s, median %s, p90 %s, p99 %s, max %s", fmt, fmt, fmt, fmt, fmt);
    return strf(f.c_str(), sum / (double)v.size(), q(0.5), q(0.9), q(0.99), v.back());
}
static void print_tok_log(const TokLog& tl) {
    if (tl.ms.empty()) return;
    printf("generation latency per token (engine step + sample, %zu tokens): %s ms\n", tl.ms.size(), dist_line(tl.ms, "%.2f").c_str());
    if (!tl.tiers) return;
    size_t zero = 0;
    double sum = 0, top = 0;
    std::vector<double> s = tl.misses;
    for (double x : s) { zero += x == 0; sum += x; }
    std::sort(s.begin(), s.end(), std::greater<double>());
    for (size_t i = 0; i < s.size() / 10; i++) top += s[i];
    printf("SSD misses per generated token: %s; %.1f%% of the tokens without a miss, the 10%% worst tokens carry %.1f%% of the misses\n",
           dist_line(tl.misses, "%.1f").c_str(), 100.0 * (double)zero / (double)tl.misses.size(), sum > 0 ? 100.0 * top / sum : 0.0);
    printf("SSD loads per generated token (misses + prefetch reads waited for): %s\n", dist_line(tl.loads, "%.1f").c_str());
}

// one line for an ingestion by the layer-major pass
static std::string ingest_line(const IngestStats& i) {
    if (i.status == 0) return strf("ingestion: NOT by the pass (%s): %d tokens fed by token steps", i.note.c_str(), i.tokens);
    if (i.status < 0) return strf("ingestion: CANCELLED after %.2f s (sequence reset)", i.sec);
    return strf("ingestion: %d tokens by the layer-major pass in %.3f s (%.1f tokens/s; prepare %.3f s, pass %.3f s, after %.3f s), %d segment(s) of %d, %d bank set(s); "
                "experts: %llu read in VRAM, %llu from RAM, %llu from the SSD (%.2f GB, %.2f s waiting for reads); slab %d -> %d -> %d slots; "
                "VRAM free >= %.2f GB; host: %.2f GB planned, process commit %.2f (before the slab shrink) / %.2f -> %.2f GB peak -> %.2f GB after, RAM available %.2f GB before, %.2f GB at least",
                i.tokens, i.sec, i.sec > 0 ? i.tokens / i.sec : 0.0, i.sec_prepare, i.sec_pass, i.sec_after, i.segments, i.segment, i.bank_sets,
                (unsigned long long)i.rec_vram, (unsigned long long)i.rec_ram, (unsigned long long)i.rec_ssd, i.bytes_read / 1e9, i.sec_wait_reads,
                i.slab_before, i.slab_during, i.slab_after, i.vram_min_free / 1e9, i.host_planned / 1e9, i.commit_start / 1e9, i.commit_before / 1e9, i.commit_peak / 1e9,
                i.commit_after / 1e9, i.ram_avail_gb, i.ram_avail_min_gb);
}

static void print_gen_stats(const GenStats& g, Session& s, const TokLog* tl = nullptr) {
    printf("prompt tokens: %d, generated tokens: %d%s%s\n", g.n_prompt, g.n_gen, g.eos ? " (stopped at </s>)" : " (token limit)",
           g.ctx_full ? " [context full]" : "");
    // the logits of the first generated token come from the last prefill step: n_gen tokens cost n_gen - 1 engine steps
    printf("prefill: %.2f tokens/s (%d tokens in %.3f s); generation: %.2f tokens/s (%d engine steps + %d samples in %.3f s)\n",
           g.t_prefill > 0 ? g.n_prompt / g.t_prefill : 0.0, g.n_prompt, g.t_prefill, g.t_gen > 0 && g.n_gen > 1 ? (g.n_gen - 1) / g.t_gen : 0.0,
           g.n_gen > 0 ? g.n_gen - 1 : 0, g.n_gen, g.t_gen);
    if (g.ing_tried) printf("%s\n", ingest_line(g.ing).c_str());
    if (g.mtp_rounds > 0) {
        const double nr = (double)g.mtp_rounds;
        printf("MTP: %llu rounds, %llu drafted, %llu accepted (%.1f%%, E[a]=%.3f, %.3f tok/round), gate_skip=%llu; "
               "draft %.2f ms, verify %.2f ms, catchup %.2f ms / round (head %s, K=%d, conf>=%.2f)\n",
               (unsigned long long)g.mtp_rounds, (unsigned long long)g.mtp_drafted, (unsigned long long)g.mtp_accepted,
               g.mtp_drafted ? 100.0 * (double)g.mtp_accepted / (double)g.mtp_drafted : 0.0,
               (double)g.mtp_accepted / nr, (double)g.mtp_emitted / nr, (unsigned long long)g.mtp_gate_skip,
               g.mtp_draft_s * 1e3 / nr, g.mtp_verify_s * 1e3 / nr, g.mtp_catchup_s * 1e3 / nr,
               s.mtp_head_name.c_str(), s.draft_k, (double)s.mtp_conf_thr);
    }
    if (tl) print_tok_log(*tl);
    printf("dense weights: 12-bit packing %s; dense model %.3f GB of VRAM, expert slab %d slots\n", gpu::linear_pack12() ? "on" : "off",
           (double)s.eng->vram_dense_bytes() / 1e9, s.eng->slab_slots());
    print_breakdown(stdout, s.eng->stats(), "time breakdown");
    if (s.base) printf("%s\n", s.provider_stats().c_str());
    printf("%s\n", s.eng->kv_line().c_str());
}

// Prints generated text as it arrives; reasoning hidden, or dimmed / bracketed with --show-thinking.
struct Streamer {
    OutputParser parser;
    bool show_thinking, ansi;
    int last_channel = OutputParser::CONTENT;
    int hidden_tokens = 0;
    int reasoning_tokens = 0;        // tokens produced inside [THINK]..[/THINK] (shown or not), as the server counts them
    bool content_seen = false;       // answer text (CONTENT channel) has been produced
    bool quiet = false;              // parse only, print nothing
    Streamer(const Tekken& tok, bool show) : parser(tok), show_thinking(show), ansi(stdout_is_console()) {}
    void put(const std::string& s) { if (!quiet) fwrite(s.data(), 1, s.size(), stdout); }
    void enter(int ch) {
        if (ch == last_channel) return;
        if (last_channel == OutputParser::REASONING && show_thinking) put(ansi ? "\x1b[0m\n" : "[/THINK]\n");
        if (ch == OutputParser::REASONING && show_thinking) put(ansi ? "\x1b[2m" : "[THINK]");
        if (ch == OutputParser::TOOL_NAME) put("\n[tool call] ");
        if (ch == OutputParser::TOOL_ARGS) put(" ");
        last_channel = ch;
    }
    void token(int id) {
        std::vector<OutputParser::Delta> d;
        const int before = parser.state;
        parser.feed(id, &d);
        if (before == OutputParser::REASONING || parser.state == OutputParser::REASONING) {
            hidden_tokens += show_thinking ? 0 : 1;
            reasoning_tokens++;
        }
        emit(d);
    }
    void emit(const std::vector<OutputParser::Delta>& d) {
        for (const auto& x : d) {
            if (x.channel == OutputParser::CONTENT && !x.text.empty()) content_seen = true;
            enter(x.channel);
            if (x.channel == OutputParser::REASONING && !show_thinking) continue;
            put(x.text);
        }
        fflush(stdout);
    }
    void finish() {
        std::vector<OutputParser::Delta> d;
        parser.finish(&d);
        emit(d);
        if (last_channel == OutputParser::REASONING && show_thinking) put(ansi ? "\x1b[0m\n(stopped inside the reasoning)" : "\n(stopped inside the reasoning)");
        last_channel = OutputParser::CONTENT;
        put("\n");
        fflush(stdout);
    }
};

static bool read_line(std::string& out) {
    out.clear();
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(h, &mode)) {
        std::wstring w;
        wchar_t buf[1024];
        for (;;) {
            DWORD n = 0;
            if (!ReadConsoleW(h, buf, 1024, &n, nullptr) || n == 0) return !w.empty();
            w.append(buf, n);
            if (w.back() == L'\n') break;
        }
        out = narrow(w.data(), (int)w.size());
    } else {
        char buf[4096];
        bool any = false;
        while (fgets(buf, sizeof buf, stdin)) {
            any = true;
            out += buf;
            if (!out.empty() && out.back() == '\n') break;
        }
        if (!any) return false;
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return true;
}

// --prompt TEXT or --prompt-file FILE (UTF-8; for prompts beyond the command-line limit)
static bool has_prompt(const Args& a) { return a.has("prompt") || a.has("prompt-file"); }
static std::string prompt_text(const Args& a, const char* def = "") {
    if (a.has("prompt") && a.has("prompt-file")) die("--prompt and --prompt-file are exclusive");
    if (!a.has("prompt-file")) return a.str("prompt", def);
    FILE* f = fopen(a.str("prompt-file").c_str(), "rb");
    if (!f) die("cannot read %s", a.str("prompt-file").c_str());
    std::string t;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
    fclose(f);
    if (t.size() >= 3 && (u8)t[0] == 0xEF && (u8)t[1] == 0xBB && (u8)t[2] == 0xBF) t.erase(0, 3);      // BOM
    if (t.empty()) die("%s is empty", a.str("prompt-file").c_str());
    return t;
}
static std::string read_ids_file(const Args& a) {
    FILE* f = fopen(a.str("ids-file").c_str(), "rb");
    if (!f) die("cannot read %s", a.str("ids-file").c_str());
    std::string t;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
    fclose(f);
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r' || t.back() == ' ')) t.pop_back();
    return t;
}

// ------------------------------------------------------------------------------------------------ run.json
// Minimal JSON object writer (strings through json_quote of src/server/api.h: valid UTF-8, escaped).
struct JObj {
    std::string s = "{";
    bool any = false;
    int indent = 2;
    explicit JObj(int ind = 2) : indent(ind) {}
    void key(const char* k) {
        if (any) s += ",";
        any = true;
        s += "\n";
        s.append((size_t)indent, ' ');
        json_quote(s, k);
        s += ": ";
    }
    static std::string num_text(double v) {
        if (!std::isfinite(v)) return "null";
        std::string t = strf("%.10g", v);
        return t;
    }
    JObj& num(const char* k, double v) { key(k); s += num_text(v); return *this; }
    JObj& integer(const char* k, long long v) { key(k); s += strf("%lld", v); return *this; }
    JObj& u64v(const char* k, unsigned long long v) { key(k); s += strf("%llu", v); return *this; }
    JObj& str(const char* k, const std::string& v) { key(k); json_quote(s, v); return *this; }
    JObj& boolean(const char* k, bool v) { key(k); s += v ? "true" : "false"; return *this; }
    JObj& null(const char* k) { key(k); s += "null"; return *this; }
    JObj& raw(const char* k, const std::string& json) { key(k); s += json; return *this; }
    std::string done() const {
        std::string t = s;
        t += "\n";
        t.append((size_t)(indent >= 2 ? indent - 2 : 0), ' ');
        t += "}";
        return t;
    }
};
static std::string json_ids(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += strf(i ? ",%d" : "%d", v[i]);
    return s + "]";
}

// One measurement window: wall time, foreign CPU (machine busy minus this process), this process' CPU.
static double foreign_of(const CpuSnap& a, const CpuSnap& b) { return std::max(0.0, (b.sys_busy - a.sys_busy) - (b.proc - a.proc)); }
// foreign CPU minus the kernel work Windows does not charge to any process we can see as ours (DPC + interrupts, System)
static double foreign_other_of(const CpuSnap& a, const CpuSnap& b) {
    double f = foreign_of(a, b);
    if (a.dpc >= 0 && b.dpc >= 0) f -= b.dpc - a.dpc;
    if (a.sysproc >= 0 && b.sysproc >= 0) f -= b.sysproc - a.sysproc;
    return std::max(0.0, f);
}
static std::string json_window(const CpuSnap& a, const CpuSnap& b, int ind) {
    JObj o(ind);
    o.num("wall_s", b.wall - a.wall);
    o.num("foreign_cpu_s", foreign_of(a, b));
    o.num("process_cpu_s", b.proc - a.proc);
    o.num("dpc_interrupt_s", a.dpc >= 0 && b.dpc >= 0 ? b.dpc - a.dpc : NAN);
    o.num("system_process_s", a.sysproc >= 0 && b.sysproc >= 0 ? b.sysproc - a.sysproc : NAN);
    o.num("foreign_other_s", foreign_other_of(a, b));
    return o.done();
}

// Per-token phase times (ms) of the engine between two statistics snapshots (keys: embed, gpu_queue, sync_a, routing,
// lookahead, cpu_experts, sync_b, logits, end_token).
static std::string json_phases(const EngineStats& a, const EngineStats& b, int ind) {
    static const char* const names[PH_COUNT] = {"embed", "gpu_queue", "sync_a", "routing", "lookahead", "cpu_experts", "sync_b", "logits", "end_token"};
    const double n = b.tokens > a.tokens ? (double)(b.tokens - a.tokens) : 0.0;
    JObj o(ind);
    o.u64v("tokens", b.tokens - a.tokens);
    double tot = 0;
    for (int p = 0; p < PH_COUNT; p++) {
        const double d = b.sec[p] - a.sec[p];
        tot += d;
        if (n > 0) o.num(names[p], d * 1e3 / n);
        else o.null(names[p]);
    }
    if (n > 0) o.num("total", tot * 1e3 / n);
    else o.null("total");
    o.num("launches_per_token", n > 0 ? (double)(b.launches - a.launches) / n : NAN);
    return o.done();
}

// Tier statistics between two snapshots. Every routed id is in exactly one of VRAM hit, RAM hit, miss, prefetch read in
// flight (Tiers::Stats): the four percentages add up to 100.
static std::string json_tiers(const Tiers& T, const Tiers::Stats& a, const Tiers::Stats& b, u64 tokens, int ind) {
    const double hv = (double)(b.hits_vram - a.hits_vram), hr = (double)(b.hits_ram - a.hits_ram), ms = (double)(b.misses - a.misses),
                 fi = (double)(b.pf_used_inflight - a.pf_used_inflight);
    const double tot = hv + hr + ms + fi, d = tot > 0 ? 100.0 / tot : NAN;
    JObj o(ind);
    o.num("vram_pct", hv * d);
    o.num("ram_pct", hr * d);
    o.num("miss_pct", ms * d);
    o.num("inflight_pct", fi * d);
    o.num("misses_per_token", tokens ? ms / (double)tokens : NAN);
    o.num("loads_per_token", tokens ? (ms + fi) / (double)tokens : NAN);
    o.u64v("routed_pairs", (u64)tot);
    o.u64v("misses", b.misses - a.misses);
    o.u64v("ssd_bytes_read", (b.bytes_read - a.bytes_read) + (b.pf_bytes - a.pf_bytes));
    o.u64v("promotions", b.promotions - a.promotions);
    o.u64v("evictions", b.evictions - a.evictions);
    o.integer("experts_in_vram", T.n_vram_slots());
    o.integer("experts_in_ram", T.n_ram_slots());
    return o.done();
}

// Everything of a run that the caller knows besides the GenStats / GenCtl of generate().
struct RunInfo {
    std::string command;                 // "run" / "bench"
    std::string effort;
    int output_budget = 0;
    SamplerParams sp;
    std::string stop_reason;
    std::vector<int> gen_ids;
    int reasoning_tokens = -1;
    double first_content_s = -1;         // from the prompt hand-over to the first answer (non-reasoning) text
    double load_s = -1, tokenize_s = -1;
    CpuSnap c_start, c_ready;            // top of main(), engine ready (after warm-up)
    std::string session_json;            // "" or an object
    std::string extra_json;              // "" or an object (bench passes)
    std::string measurement = "free";
};

static std::string run_json(const Args& a, Session& s, const GenStats& g, const GenCtl& C, const RunInfo& r) {
    const EngineOptions& eo = s.eng->options();
    const bool tier = s.tiers != nullptr;
    auto opt_or = [&](const char* k, const std::string& def) { return a.has(k) ? a.str(k) : def; };
    // ---- config: the options of the engine (constant within a series; what varies per run is outside it)
    JObj cf(4);
    cf.str("provider", s.tprov ? "tier" : "direct");
    cf.str("kv", eo.kv_fp8 ? "fp8" : "fp32");
    cf.str("iq", a.has("iq") ? a.str("iq") : "as_kv");          // the effective value is in "effective"
    cf.integer("ctx", eo.max_ctx);
    cf.boolean("kv_grow", eo.kv_grow);
    cf.boolean("pack12", gpu::linear_pack12());
    cf.integer("lookahead", eo.lookahead);
    cf.integer("lookahead_depth", eo.lookahead_depth);
    if (tier) {
        cf.num("lookahead_min", s.la_min);
        cf.str("rebalance", a.has("rebalance") ? a.str("rebalance") : "adaptive");
        cf.boolean("rebalance_sync", !s.tpo.rebalance_async);
        cf.str("demote", s.to.demote_keep ? "ram" : "ssd");
        cf.str("place_by", s.to.place_by_conv ? "conv" : "uses");
        cf.num("half_life", s.to.half_life_tokens);
        cf.str("first_placement", s.to.interleave ? "interleave" : "id");
        cf.integer("refill", s.tpo.refill_per_token);
        cf.boolean("lock_memory", s.to.lock_memory);
        cf.str("expfile", opt_or("expfile", kDefaultExpfile));
        cf.boolean("expfile_verify", s.to.expfile_verify);
        cf.boolean("expfile_vram", s.to.expfile_vram);
        cf.integer("miss_split", s.to.miss_split);
    }
    cf.str("threads", opt_or("threads", "auto"));
    if (tier) cf.str("thread_placement", s.thread_placement ? "on" : "off");
    cf.str("ram_gb", opt_or("ram-gb", "auto"));
    cf.str("gpu_experts", opt_or("gpu-experts", "auto"));
    cf.str("vram_gb", opt_or("vram-gb", "none"));
    cf.num("vram_reserve_mb", a.num("vram-reserve-mb", kDefaultVramReserveMb));
    cf.boolean("rank_sum", eo.rank_sum);
    cf.str("sched", eo.sched ? "d" : "old");
    cf.boolean("fuse", eo.fuse);
    cf.boolean("fuse_db", eo.fuse_db);
    cf.boolean("gpu_sample", g_gpu_sample);
    cf.boolean("mtp", s.mtp_on);
    cf.integer("draft_k", s.draft_k);
    cf.str("mtp_head", s.mtp_head_name);
    cf.num("mtp_conf_thr", (double)s.mtp_conf_thr);
    cf.boolean("regrow", eo.regrow);
    cf.str("ingest", g_ing.mode == 0 ? "auto" : g_ing.mode == 1 ? "pass" : "steps");
    cf.integer("ingest_min", g_ing.min_tokens);
    cf.integer("ingest_segment", g_ing.io.segment);
    cf.integer("ingest_seg_max", g_ing.io.seg_max);
    cf.str("gemm_order", g_ing.io.gemm_order ? "mv" : "seq");
    cf.integer("ingest_sets", g_ing.io.bank_sets);
    cf.str("ingest_source", !g_ing.io.src_vram ? "ssd" : g_ing.io.src_ram ? "tiers" : "vram");
    cf.num("ingest_keep_gb", g_ing.io.host_keep_ram_gb);
    cf.str("effort", r.effort);
    cf.num("temperature", (double)r.sp.temperature);
    cf.num("min_p", (double)r.sp.min_p);
    cf.num("top_p", (double)r.sp.top_p);
    cf.integer("top_k", r.sp.top_k);

    JObj o;
    o.str("schema", "nc-run/1");
    o.str("command", r.command);
    o.raw("config", cf.done());
    o.u64v("seed", r.sp.seed);
    o.str("reasoning", r.effort);
    o.integer("output_budget", r.output_budget);
    o.str("measurement", r.measurement);
    o.integer("prompt_tokens", g.n_prompt);
    o.integer("generated_tokens", g.n_gen);
    o.num("prefill_tps", g.t_prefill > 0 ? g.n_prompt / g.t_prefill : NAN);
    if (g.n_gen > 1 && g.t_gen > 0) o.num("gen_tps", (g.n_gen - 1) / g.t_gen);
    else o.null("gen_tps");
    // wall_s / foreign_cpu_s: the window of the run's primary metric (generation when tokens were generated, else the
    // prefill); every window is in "windows".
    const bool gen_primary = g.n_gen > 1;
    const CpuSnap& w0 = gen_primary ? C.c1 : C.c0;
    const CpuSnap& w1 = gen_primary ? C.c2 : C.c1;
    o.str("primary_window", gen_primary ? "generation" : "prefill");
    o.num("wall_s", w1.wall - w0.wall);
    o.num("foreign_cpu_s", foreign_of(w0, w1));
    o.num("foreign_other_cpu_s", foreign_other_of(w0, w1));      // without DPC / interrupts and the System process
    o.num("ram_free_start_gib", g_ram_free_start);
    o.num("ram_free_gb", ram_free_gib());
    o.num("load_s", r.load_s);
    o.num("ttft_s", C.ttft >= 0 ? C.ttft : NAN);
    o.num("first_content_s", r.first_content_s >= 0 ? r.first_content_s : NAN);
    o.num("tokenize_s", r.tokenize_s >= 0 ? r.tokenize_s : NAN);
    o.str("stop_reason", r.stop_reason);
    if (r.reasoning_tokens >= 0) o.integer("reasoning_tokens", r.reasoning_tokens);
    else o.null("reasoning_tokens");
    o.integer("context_tokens", s.eng->pos());
    {
        JObj w(4);
        w.raw("load", json_window(r.c_start, r.c_ready, 6));
        w.raw("prefill", json_window(C.c0, C.c1, 6));
        w.raw("generation", json_window(C.c1, C.c2, 6));
        o.raw("windows", w.done());
    }
    const EngineStats& e2 = s.eng->stats();
    o.raw("phases_ms", json_phases(C.e1, e2, 4));
    {
        EngineStats z;
        o.raw("phases_ms_prefill", json_phases(z, C.e1, 4));     // the engine statistics are reset after the warm-up
    }
    if (tier) {
        const Tiers::Stats t2 = s.tiers->stats();
        o.raw("tiers", json_tiers(*s.tiers, C.t1, t2, e2.tokens - C.e1.tokens, 4));
        Tiers::Stats z;
        o.raw("tiers_prefill", json_tiers(*s.tiers, z, C.t1, C.e1.tokens, 4));
    }
    {   // ingestion of the prompt (all but its last token) by the layer-major pass
        JObj ig(4);
        const IngestStats& i = g.ing;
        ig.boolean("tried", g.ing_tried);
        ig.str("result", !g.ing_tried ? "token_steps" : i.status > 0 ? "pass" : i.status < 0 ? "cancelled" : "not_run");
        ig.str("note", i.note);
        ig.integer("tokens", g.ing_tried && i.status > 0 ? i.tokens : 0);
        ig.num("seconds", g.ing_tried ? i.sec : 0.0);
        ig.num("tokens_per_s", g.ing_tried && i.status > 0 && i.sec > 0 ? i.tokens / i.sec : NAN);
        ig.num("prepare_s", i.sec_prepare);
        ig.num("pass_s", i.sec_pass);
        ig.num("after_s", i.sec_after);
        ig.num("wait_reads_s", i.sec_wait_reads);
        ig.integer("segments", i.segments);
        ig.integer("segment", i.segment);
        ig.integer("bank_sets", i.bank_sets);
        ig.u64v("bytes_read", i.bytes_read);
        ig.u64v("experts_vram", i.rec_vram);
        ig.u64v("experts_ram", i.rec_ram);
        ig.u64v("experts_ssd", i.rec_ssd);
        ig.integer("slab_before", i.slab_before);
        ig.integer("slab_during", i.slab_during);
        ig.integer("slab_after", i.slab_after);
        ig.num("vram_min_free_gb", (double)i.vram_min_free / 1e9);
        ig.num("host_planned_gb", (double)i.host_planned / 1e9);
        ig.num("commit_before_gb", (double)i.commit_before / 1e9);
        ig.num("commit_peak_gb", (double)i.commit_peak / 1e9);
        ig.num("commit_after_gb", (double)i.commit_after / 1e9);
        ig.num("ram_avail_gb", i.ram_avail_gb);
        ig.num("ram_avail_min_gb", i.ram_avail_min_gb);
        o.raw("ingest", ig.done());
    }
    if (r.measurement == "replay") {
        JObj f(4);
        f.integer("forced", C.forced);
        f.integer("matched_sampler", C.forced_match);
        o.raw("replay", f.done());
    }
    // ---- effective state (varies with the machine: outside config)
    std::vector<std::string> bad;
    {
        JObj ef(4);
        ef.str("iq", eo.iq_fp8 ? "fp8" : "fp32");
        ef.boolean("lookahead_running", s.eng->lookahead_active());
        ef.integer("slab_slots_start", s.slab_start);
        ef.integer("slab_slots_end", s.eng->slab_slots());
        ef.integer("slab_slots_target", s.eng->slab_target());
        ef.num("vram_dense_gb", (double)s.eng->vram_dense_bytes() / 1e9);
        ef.num("vram_slab_gb", (double)s.eng->vram_slab_bytes() / 1e9);
        ef.num("kv_committed_gb", (double)s.eng->kv_bytes_committed() / 1e9);
        ef.num("vram_free_gb_end", (double)gpu::mem_free() / 1e9);
        const KvStats& kv = s.eng->kv_stats();
        ef.integer("kv_handovers", kv.handovers);
        ef.integer("kv_handover_slots", kv.slots);
        ef.integer("slab_regrows", kv.regrows);
        if (tier) {
            ef.str("usage_file", s.to.usage_path);
            ef.boolean("usage_present", s.usage_present);
            ef.boolean("usage_loaded", s.tiers->usage_loaded());
            ef.u64v("usage_conversations", s.tiers->conversations());
            ef.boolean("memory_locked", s.tiers->memory_locked());
            ef.num("ram_arena_gb", (double)s.tiers->n_ram_slots() * (double)s.tiers->ram_stride() / 1e9);
            ef.integer("experts_in_ram", s.tiers->n_ram_slots());
            ef.str("expfile_path", s.to.expfile_path);                  // "" = none
            ef.boolean("expfile_in_use", s.tiers->expfile_active());
            // a file that was given or found and is not in use at the end (refused at open, or dropped after
            // a failed read): the run is correct but 5-14 % slower than this configuration normally is
            if (!s.to.expfile_path.empty() && !s.tiers->expfile_active()) bad.push_back("expert file present but not in use");
            if (s.usage_present && !s.tiers->usage_loaded()) bad.push_back("usage file present but ignored");
            if (s.to.lock_memory && !s.tiers->memory_locked()) bad.push_back("RAM arena not pinned");
        }
        if (a.has("gpu-experts") && s.slab_start < a.integer("gpu-experts", 0)) bad.push_back("expert slab smaller than --gpu-experts");
        o.raw("effective", ef.done());
    }
    // nominal budgets (the requested values: identical in both arms of a comparison; null when automatic)
    if (a.has("ram-gb")) o.num("ram_budget_mib", a.num("ram-gb", 0) * 1024.0);
    else o.null("ram_budget_mib");
    if (a.has("gpu-experts") && s.ck.cfg.n_moe > 0) o.num("vram_budget_mib", (double)a.integer("gpu-experts", 0) * (double)expert_bytes(s.ck.cfg) / 1048576.0);
    else if (a.has("vram-gb")) o.num("vram_budget_mib", a.num("vram-gb", 0) * 1e9 / 1048576.0);
    else o.null("vram_budget_mib");
    o.num("vram_gb", (double)(s.eng->vram_dense_bytes() + s.eng->vram_slab_bytes()) / 1e9);
    if (!r.session_json.empty()) o.raw("session", r.session_json);
    if (!r.extra_json.empty()) o.raw("bench", r.extra_json);
    o.str("status", bad.empty() ? "ok" : "degraded");
    {
        std::string b = "[";
        for (size_t i = 0; i < bad.size(); i++) { if (i) b += ","; json_quote(b, bad[i]); }
        o.raw("status_reasons", b + "]");
    }
    o.boolean("disturbed", false);
    o.raw("generated_ids", json_ids(r.gen_ids));
    if (g.mtp_rounds > 0) {
        JObj mp(4);
        const double nr = (double)g.mtp_rounds;
        mp.u64v("rounds", g.mtp_rounds);
        mp.u64v("drafted", g.mtp_drafted);
        mp.u64v("accepted", g.mtp_accepted);
        mp.u64v("emitted", g.mtp_emitted);
        mp.u64v("gate_skip", g.mtp_gate_skip);
        mp.num("mean_accepted", (double)g.mtp_accepted / nr);
        mp.num("tok_per_round", (double)g.mtp_emitted / nr);
        mp.num("draft_ms_round", g.mtp_draft_s * 1e3 / nr);
        mp.num("verify_ms_round", g.mtp_verify_s * 1e3 / nr);
        mp.num("catchup_ms_round", g.mtp_catchup_s * 1e3 / nr);
        o.raw("mtp", mp.done());
    }
    return o.done() + "\n";
}

static void write_text_file(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    FILE* f = _wfopen(widen_path(tmp).c_str(), L"wb");
    if (!f) die("cannot write %s", tmp.c_str());
    if (fwrite(text.data(), 1, text.size(), f) != text.size() || fclose(f) != 0) die("write error on %s", tmp.c_str());
    if (!MoveFileExW(widen_path(tmp).c_str(), widen_path(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        die("cannot rename %s to %s", tmp.c_str(), path.c_str());
}

static std::string stop_reason(const GenStats& g, int max_new) {
    if (max_new <= 0) return "prefill_only";
    if (g.eos) return "eos";
    if (g.ctx_full) return "context_full";
    return "length";
}

static SamplerParams sampler_params(const Args& a) {
    SamplerParams sp;
    sp.temperature = (f32)a.num("temp", 1.0);
    sp.min_p = (f32)a.num("min-p", 0.005);
    sp.top_p = (f32)a.num("top-p", 1.0);
    sp.top_k = a.integer("top-k", 0);
    sp.seed = a.has("seed") ? (u64)a.num("seed", 0) : (u64)std::chrono::steady_clock::now().time_since_epoch().count();
    return sp;
}

// ------------------------------------------------------------------------------------------------ sessions
// What the command line keeps to save a conversation (the engine keeps no ids): src/model/session.h.
struct ConvState {
    std::vector<int> fed;              // every id fed since the last reset (exactly eng.pos() ids)
    int pending = -1;                  // the next id to feed: the last sampled token (never fed), or a prompt id held back
    bool pending_prompt = false;       // pending is a prompt id (a prefill-only save holds the last prompt id back, so
                                       // that the continuation computes its logits), not a sampled token
    std::vector<f32> h_last;           // optional: h_{pos-1} for MTP continuation
};

static std::string hex_encode(const void* data, size_t n) {
    static const char H[] = "0123456789abcdef";
    const u8* p = (const u8*)data;
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; i++) { s.push_back(H[p[i] >> 4]); s.push_back(H[p[i] & 15]); }
    return s;
}
static bool hex_decode(const std::string& s, void* dst, size_t n) {
    if (s.size() != n * 2) return false;
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    u8* p = (u8*)dst;
    for (size_t i = 0; i < n; i++) {
        const int hi = hv(s[2 * i]), lo = hv(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        p[i] = (u8)((hi << 4) | lo);
    }
    return true;
}

static u64 g_ident = 0;
static bool g_have_ident = false;
static double g_ident_s = 0;
static u64 checkpoint_identity(const Checkpoint& ck) {        // session_identity, once per process
    if (!g_have_ident) {
        Timer t;
        g_ident = session_identity(ck);
        g_ident_s = t.sec();
        g_have_ident = true;
    }
    return g_ident;
}

// SessionMeta::extra of the command line: the chat and sampler settings (adopted by a load unless given again) and
// what the pending token is.
static std::string session_extra(const std::string& effort, const std::string& system, const SamplerParams& sp, const ConvState& cs) {
    JObj o;
    o.integer("v", 1);
    o.str("pending_kind", cs.pending_prompt ? "prompt" : "sampled");
    o.str("effort", effort);
    o.str("system", system);
    o.str("temp", strf("%.9g", (double)sp.temperature));
    o.str("min_p", strf("%.9g", (double)sp.min_p));
    o.str("top_p", strf("%.9g", (double)sp.top_p));
    o.integer("top_k", sp.top_k);
    o.u64v("seed", sp.seed);
    if (!cs.h_last.empty()) o.str("h_last_hex", hex_encode(cs.h_last.data(), cs.h_last.size() * sizeof(f32)));
    return o.done();
}
struct SavedExtra {
    bool ok = false, pending_prompt = false;
    std::string effort, system, temp, min_p, top_p, h_last_hex;
    int top_k = 0;
    u64 seed = 0;
};
static SavedExtra parse_extra(const std::vector<u8>& x) {
    SavedExtra e;
    if (x.empty()) return e;
    const std::string_view t((const char*)x.data(), x.size());
    if (!json_validate(t).empty()) return e;                 // not ours: ignore
    Json j = Json::parse(t.data(), t.size());
    if (!j.is_object() || j.i64_or("v", 0) != 1) return e;
    e.ok = true;
    e.pending_prompt = j.string_or("pending_kind", "sampled") == "prompt";
    e.effort = j.string_or("effort", "high");
    e.system = j.string_or("system", "");
    e.temp = j.string_or("temp", "1");
    e.min_p = j.string_or("min_p", "0.005");
    e.top_p = j.string_or("top_p", "1");
    e.top_k = (int)j.i64_or("top_k", 0);
    e.h_last_hex = j.string_or("h_last_hex", "");
    if (const Json* s = j.find("seed"); s && s->is_int()) e.seed = (u64)s->as_i64();
    else if (s && s->is_number()) e.seed = (u64)s->as_double();
    return e;
}

static bool session_save_conv(Session& s, const std::string& path, const ConvState& cs, const Sampler& smp, const std::string& extra,
                              SessionStats* st, std::string* err) {
    SessionMeta m;
    m.pos = s.eng->pos();
    if ((int)cs.fed.size() != m.pos) die("session save: %zu ids recorded for position %d (internal error)", cs.fed.size(), m.pos);
    m.tokens.assign(cs.fed.begin(), cs.fed.end());
    m.pending = cs.pending;
    m.has_rng = true;
    for (int i = 0; i < 4; i++) m.rng[i] = smp.rng().s[i];
    m.extra.assign(extra.begin(), extra.end());
    std::vector<gpu::AttCore*> att = s.eng->attn_cores();
    SessionSaveOpts so;
    if (s.mtp) {
        s.mtp->truncate(std::min(s.mtp->len(), std::max(0, m.pos - 1)));
        att.push_back(s.mtp->att());
        so.aux_att = 1;
    }
    return session_save(path, checkpoint_identity(s.ck), m, s.eng->gdp_cores(), att, err, so, st);
}

// Loads a session into the engine (no reset first: session_load waits for the queued GPU work and empties the cores
// itself). session_load checks the header, the checkpoint identity and the shapes - and with `verify` every
// CRC - BEFORE it touches a core: a file refused there leaves the running conversation exactly as it was (*kept = true,
// cs untouched): a corrupt file given to /load must not wipe the conversation, which is what the verification is for.
// A failure while the cores are being filled (possible only with
// --session-verify off, or on a read error) leaves the engine reset (an empty conversation, *kept = false).
static bool session_load_conv(Session& s, const std::string& path, bool verify, ConvState& cs, SessionMeta& m, SessionStats* st,
                              std::string* err, bool* kept = nullptr) {
    const u64 id = checkpoint_identity(s.ck);
    const int pos0 = s.eng->pos();
    const int handovers0 = s.eng->kv_stats().handovers;
    SessionLoadOpts lo;
    lo.verify_first = verify;
    if (kept) *kept = false;
    std::vector<gpu::AttCore*> att_load = s.eng->attn_cores();
    const size_t n_trunk_att = att_load.size();
    SessionInfo info_peek;
    if (session_peek(path, &info_peek, err)) {
        if (s.mtp && info_peek.n_att == (int)n_trunk_att + 1) att_load.push_back(s.mtp->att());
        else if (s.mtp && info_peek.n_att != (int)n_trunk_att + 1) {
            if (err) *err = "session has no MTP cache state (start without --mtp on)";
            return false;
        }
    }
    if (!session_load(path, id, s.eng->gdp_cores(), att_load, &m, err, lo, st)) {
        // untouched attention cores still hold pos0 rows each; a failed filling pass leaves them empty (session.h)
        const std::vector<gpu::AttCore*> att = s.eng->attn_cores();
        bool intact = pos0 > 0 && !att.empty();
        for (gpu::AttCore* c : att) intact = intact && gpu::attn_len(c) == pos0;
        if (intact) {
            if (kept) *kept = true;
            return false;
        }
        s.eng->reset();
        if (s.mtp) s.mtp->reset();
        cs = ConvState();
        return false;
    }
    s.eng->restore_pos(m.pos);        // also tells the provider that another sequence starts (as reset() does)
    // the session replaced a longer conversation: the VRAM its caches released goes back to the expert slab, as after
    // a reset(); not when the load itself took VRAM from the slab (the hand-over's margin would be undone at once)
    if (s.eng->kv_stats().handovers == handovers0) s.eng->regrow_slab();
    cs.fed.assign(m.tokens.begin(), m.tokens.end());
    cs.pending = m.pending;
    SavedExtra sx = parse_extra(m.extra);
    cs.pending_prompt = sx.pending_prompt;
    cs.h_last.clear();
    if (s.mtp && !sx.h_last_hex.empty()) {
        cs.h_last.resize((size_t)s.ck.cfg.dim);
        if (!hex_decode(sx.h_last_hex, cs.h_last.data(), cs.h_last.size() * sizeof(f32))) cs.h_last.clear();
    }
    return true;
}

// The ids that must precede a NEW USER TURN: the pending token, then the EOS that closes the assistant turn when the
// pending token is a sampled one other than EOS (the chat loop's rule since E2).
static std::vector<int> turn_carry(const ConvState& cs, int eos) {
    std::vector<int> c;
    if (cs.pending >= 0) c.push_back(cs.pending);
    if (!cs.pending_prompt && cs.pending != eos) c.push_back(eos);
    return c;
}

static bool onoff_arg(const Args& a, const char* k, bool def) {
    if (!a.has(k)) return def;
    const std::string v = a.str(k);
    if (v != "on" && v != "off") die("--%s must be on or off", k);
    return v == "on";
}

static CpuSnap g_c_start;                // top of main()

static int cmd_run(const Args& a_in) {
    Args a = a_in;
    RunInfo ri;
    ri.command = "run";
    ri.c_start = g_c_start;
    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    Tekken tok = Tekken::load(s.ck.dir() + "/tekken.json");
    tok.check_model_vocab(s.ck.cfg.vocab);
    const bool loading = a.has("load-session"), saving = a.has("save-session");
    const bool verify = onoff_arg(a, "session-verify", true);
    const bool cont = a.has("continue");
    const int n_inputs = (int)has_prompt(a) + (int)a.has("ids-file") + (int)cont;
    if (n_inputs > 1) die("--prompt / --prompt-file, --ids-file and --continue are exclusive");
    if (cont && !loading) die("--continue needs --load-session");
    const bool oneshot = n_inputs == 1;
    if (a.has("save-at") && (!oneshot || !saving)) die("--save-at N needs --save-session FILE and a one-shot run");
    if (a.has("json") && !oneshot) die("--json needs a one-shot run (--prompt, --ids-file or --continue)");
    if (a.has("force-ids") && !oneshot) die("--force-ids needs a one-shot run");
    const std::string lpath = a.str("load-session"), spath = a.str("save-session");
    if (loading) {
        // the cache mode of the file is the engine's unless --kv / --iq say otherwise (then they must agree)
        SessionInfo info;
        std::string err;
        if (!session_peek(lpath, &info, &err)) die("--load-session %s: %s", lpath.c_str(), err.c_str());
        const char* fkv = info.fp8 ? "fp8" : "fp32";
        const char* fiq = info.fp8_query ? "fp8" : "fp32";
        if (!a.has("kv")) a.kv["kv"] = fkv;
        else if (a.str("kv") != fkv) die("--load-session: the session was saved with --kv %s, not %s", fkv, a.str("kv").c_str());
        if (!a.has("iq")) a.kv["iq"] = fiq;
        else if (a.str("iq") != fiq) die("--load-session: the session was saved with --iq %s, not %s", fiq, a.str("iq").c_str());
        const int ctx = a.integer("ctx", kDefaultCtx);
        if (info.n_ctx >= ctx) die("--load-session: the session holds %d tokens; --ctx %d leaves no room", info.n_ctx, ctx);
    }
    open_session(a, s, false, -1, "tier");
    warm_up(s, tok.bos, g_gpu_sample);
    ri.c_ready = cpu_snap();
    ri.load_s = since_process_start();

    ConvState cs;
    SessionMeta meta;
    SavedExtra sx;
    JObj sj(4);
    bool any_session = false;
    if (loading) {
        SessionStats st;
        std::string err;
        if (!session_load_conv(s, lpath, verify, cs, meta, &st, &err)) die("--load-session %s: %s", lpath.c_str(), err.c_str());
        sx = parse_extra(meta.extra);
        fprintf(stderr, "session: loaded %s: %d tokens, pending token %d (%s), %.1f MB in %.3f s (verification %.3f s, %s); checkpoint identity %.3f s\n",
                lpath.c_str(), meta.pos, meta.pending, cs.pending_prompt ? "prompt" : "sampled", (double)st.file_bytes / 1e6, st.sec, st.sec_verify,
                st.unbuffered ? "unbuffered" : "buffered", g_ident_s);
        any_session = true;
        sj.str("loaded", lpath);
        sj.integer("loaded_tokens", meta.pos);
        sj.u64v("load_bytes", st.file_bytes);
        sj.num("load_s", st.sec);
        sj.num("load_verify_s", st.sec_verify);
        sj.num("identity_s", g_ident_s);
        if (sx.ok && meta.pos > 0) {
            // the effort and the system prompt are part of the ids already ingested: giving them again cannot
            // change the loaded conversation - say so instead of silently ignoring the option
            if (a.has("effort") && a.str("effort") != sx.effort)
                fprintf(stderr, "warning: --effort %s has no effect on the loaded conversation (it was started with effort %s)\n", a.str("effort").c_str(),
                        sx.effort.c_str());
            if (a.has("system") && a.str("system") != sx.system)
                fprintf(stderr, "warning: --system has no effect on the loaded conversation (its system prompt is already part of the context)\n");
        }
        if (sx.ok) {     // the saved chat / sampler settings, unless given again
            if (!a.has("effort")) a.kv["effort"] = sx.effort;
            if (!a.has("system") && !sx.system.empty()) a.kv["system"] = sx.system;
            if (!a.has("temp")) a.kv["temp"] = sx.temp;
            if (!a.has("min-p")) a.kv["min-p"] = sx.min_p;
            if (!a.has("top-p")) a.kv["top-p"] = sx.top_p;
            if (!a.has("top-k")) a.kv["top-k"] = strf("%d", sx.top_k);
        }
    }
    const std::string effort = a.str("effort", "high");
    int max_new = a.integer("max-tokens", 512);
    SamplerParams sp = sampler_params(a);
    if (loading && meta.has_rng && !a_in.has("seed")) sp.seed = sx.seed;      // informative: the generator state is restored below
    Sampler smp(sp);
    if (loading && meta.has_rng && !a_in.has("seed")) smp.set_rng(meta.rng);
    const bool show = a.has("show-thinking");
    std::string system = a.str("system");
    ri.effort = effort;
    ri.sp = sp;

    if (oneshot) {
        Timer ttok;
        std::vector<int> ids;
        if (cont && cs.pending < 0) die("--continue: the session has no pending token to continue from");
        // a session saved before any turn (chat: /save on a new conversation) holds nothing: the prompt is
        // then built as for a new conversation (BOS, system, settings), not as a turn appended after an EOS
        const bool resumed = loading && (meta.pos > 0 || cs.pending >= 0);
        if (resumed) {
            if (cont) {
                ids.push_back(cs.pending);
            } else if (a.has("ids-file")) {
                if (cs.pending >= 0) ids.push_back(cs.pending);
                std::vector<int> more = parse_ids(read_ids_file(a), s.ck.cfg.vocab);
                ids.insert(ids.end(), more.begin(), more.end());
            } else {
                ids = turn_carry(cs, tok.eos);
                chat_user(tok, prompt_text(a), ids);
            }
            cs.pending = -1;
            cs.pending_prompt = false;
        } else if (a.has("ids-file")) {
            ids = parse_ids(read_ids_file(a), s.ck.cfg.vocab);
        } else {
            std::vector<ChatMessage> msgs;
            if (!system.empty()) msgs.push_back({"system", system, "", {}});
            msgs.push_back({"user", prompt_text(a), "", {}});
            ids = build_prompt(tok, msgs, effort);
        }
        ri.tokenize_s = ttok.sec();
        std::vector<int> force;
        if (a.has("force-ids")) {
            Args fa;
            fa.kv["ids-file"] = a.str("force-ids");
            force = parse_ids(read_ids_file(fa), s.ck.cfg.vocab);
            max_new = a.has("max-tokens") ? std::min(max_new, (int)force.size()) : (int)force.size();
            ri.measurement = "replay";
        }
        // a prefill-only run that saves: the last prompt id is held back (pending), so that a continuation computes its
        // logits; the measurement then covers ids.size() - 1 positions without the last logits
        bool held = false;
        if (saving && max_new <= 0 && !ids.empty()) {
            cs.pending = ids.back();
            cs.pending_prompt = true;
            ids.pop_back();
            held = true;
        }
        Streamer st(tok, show);
        int unfed = -1;
        u64 id_hash = 0xCBF29CE484222325ull;          // FNV-1a over the generated token ids: equal hash = same generation
        TokLog tl;
        tl.tiers = s.tiers.get();
        GenCtl ctl;
        ctl.fed = &cs.fed;
        ctl.tiers = s.tiers.get();
        if (!force.empty()) ctl.force = &force;
        const int save_at = a.integer("save-at", 0);
        if (a.has("save-at") && save_at < 1) die("--save-at must be >= 1");
        bool saved = false;
        auto save_now = [&](const char* when) {
            SessionStats sst;
            std::string err;
            const std::string extra = session_extra(effort, system, sp, cs);
            if (!session_save_conv(s, spath, cs, smp, extra, &sst, &err)) die("--save-session %s: %s", spath.c_str(), err.c_str());
            fprintf(stderr, "session: saved %s %s: %d tokens + pending %d, %.1f MB in %.3f s (flush + rename %.3f s, %s)\n", spath.c_str(), when,
                    s.eng->pos(), cs.pending, (double)sst.file_bytes / 1e6, sst.sec, sst.sec_flush, sst.unbuffered ? "unbuffered" : "buffered");
            any_session = true;
            sj.str("saved", spath);
            sj.integer("saved_tokens", s.eng->pos());
            sj.u64v("save_bytes", sst.file_bytes);
            sj.num("save_s", sst.sec);
            sj.num("save_flush_s", sst.sec_flush);
            sj.num("identity_s", g_ident_s);
            saved = true;
        };
        if (save_at > 0)
            ctl.after_token = [&](int n) {
                if (n != save_at) return;
                cs.pending = unfed;
                cs.pending_prompt = false;
                save_now(strf("at generated token %d", n).c_str());
                sj.integer("saved_at_token", n);
                cs.pending = -1;
            };
        GenStats g;
        MtpGenCfg mg;
        if (s.mtp) { mg.mtp = s.mtp.get(); mg.h_cur = s.mtp_h_cur; mg.draft_k = s.draft_k; mg.conf_thr = s.mtp_conf_thr; mg.h_last_io = &cs.h_last; }
        if (!ids.empty()) {
            g = generate(*s.eng, smp, ids, max_new, tok.eos, &unfed, [&](int t) {
                for (int i = 0; i < 4; i++) id_hash = (id_hash ^ (u64)((t >> (8 * i)) & 0xFF)) * 0x100000001B3ull;
                ri.gen_ids.push_back(t);
                st.token(t);
                if (ri.first_content_s < 0 && st.content_seen)       // the wall clock of CpuSnap alone (a full snapshot costs ~0.7 ms)
                    ri.first_content_s = wall_now() - ctl.c0.wall;
            }, false, &tl, &ctl, s.mtp ? &mg : nullptr);
        } else {
            ctl.c0 = ctl.c1 = ctl.c2 = cpu_snap();
            ctl.e1 = s.eng->stats();
            if (s.tiers) ctl.t1 = s.tiers->stats();
        }
        st.finish();
        if (g.ctx_full && g.n_gen == 0) die("the prompt (%zu tokens) does not fit in the context (--ctx %d)", ids.size(), s.eng->options().max_ctx);
        if (st.hidden_tokens) printf("(%d reasoning tokens hidden; --show-thinking prints them)\n", st.hidden_tokens);
        printf("\n");
        print_gen_stats(g, s, &tl);
        printf("sampler: temperature %g, min_p %g, top_p %g, top_k %d, seed %llu%s\n", (double)sp.temperature, (double)sp.min_p, (double)sp.top_p, sp.top_k,
               (unsigned long long)sp.seed, loading && meta.has_rng && !a_in.has("seed") ? " (random state restored from the session)" : "");
        printf("generated ids hash: %016llx (%d tokens)\n", (unsigned long long)id_hash, g.n_gen);
        if (!force.empty())
            printf("replay: %d forced ids fed, %d equal to the sampler's own choice\n", ctl.forced, ctl.forced_match);
        if (saving && !saved) {
            if (!held) {
                cs.pending = g.n_gen > 0 ? unfed : -1;
                cs.pending_prompt = false;
            }
            save_now("at the end");
        }
        if (a.has("json")) {
            ri.output_budget = max_new;
            ri.stop_reason = stop_reason(g, max_new);
            if (!force.empty() && !g.eos && !g.ctx_full && g.n_gen == (int)force.size()) ri.stop_reason = "forced_end";
            if (held) ri.stop_reason = "prefill_only_held";
            ri.reasoning_tokens = st.reasoning_tokens;
            if (any_session) ri.session_json = sj.done();
            write_text_file(a.str("json"), run_json(a, s, g, ctl, ri));
        }
        s.finish();
        return 0;
    }

    // interactive chat: the conversation is extended incrementally (the engine state is the cache)
    printf("interactive chat (effort %s). /reset starts a new conversation, /save [FILE] and /load FILE save and restore it, "
           "/exit or an empty line quits.\n", effort.c_str());
    bool fresh = !loading || (meta.pos == 0 && cs.pending < 0);      // an empty session is a new conversation
    std::vector<int> carry;          // tokens generated but not yet fed (the last sampled token; EOS closes the turn)
    if (loading) {
        if (!fresh) carry = turn_carry(cs, tok.eos);
        printf("(conversation of %d tokens restored from %s)\n", s.eng->pos(), lpath.c_str());
    }
    auto chat_save = [&](const std::string& path) {
        SessionStats sst;
        std::string err;
        if (!session_save_conv(s, path, cs, smp, session_extra(effort, system, sp, cs), &sst, &err)) { printf("(save failed: %s)\n", err.c_str()); return; }
        printf("(saved %s: %d tokens, %.1f MB in %.3f s)\n", path.c_str(), s.eng->pos(), (double)sst.file_bytes / 1e6, sst.sec);
    };
    for (;;) {
        printf("\n> ");
        fflush(stdout);
        std::string line;
        if (!read_line(line) || line.empty() || line == "/exit") break;
        if (line == "/reset") { s.eng->reset(); if (s.mtp) s.mtp->reset(); fresh = true; carry.clear(); cs = ConvState(); printf("(new conversation)\n"); continue; }
        if (line == "/save" || line.rfind("/save ", 0) == 0) {
            const std::string p = line.size() > 6 ? line.substr(6) : spath;
            if (p.empty()) printf("(/save FILE, or start with --save-session FILE)\n");
            else chat_save(p);
            continue;
        }
        if (line.rfind("/load ", 0) == 0) {
            SessionMeta m;
            SessionStats sst;
            std::string err;
            SessionInfo info;
            const std::string p = line.substr(6);
            if (!session_peek(p, &info, &err)) { printf("(load failed: %s)\n", err.c_str()); continue; }
            if (info.fp8 != s.eng->options().kv_fp8 || info.fp8_query != s.eng->options().iq_fp8 || info.n_ctx >= s.eng->options().max_ctx) {
                printf("(load refused: the session's cache mode or length does not fit this engine)\n");
                continue;
            }
            bool kept = false;
            if (!session_load_conv(s, p, verify, cs, m, &sst, &err, &kept)) {
                if (kept) { printf("(load failed: %s; the current conversation is unchanged)\n", err.c_str()); continue; }
                printf("(load failed: %s; new conversation)\n", err.c_str());
                fresh = true;
                carry.clear();
                continue;
            }
            if (m.has_rng) smp.set_rng(m.rng);
            fresh = m.pos == 0 && cs.pending < 0;
            carry.clear();
            if (!fresh) carry = turn_carry(cs, tok.eos);
            printf("(loaded %s: %d tokens, %.1f MB in %.3f s)\n", p.c_str(), m.pos, (double)sst.file_bytes / 1e6, sst.sec);
            continue;
        }
        std::vector<int> ids = carry;
        if (fresh) chat_begin(tok, system.empty() ? nullptr : &system, effort, "", ids);
        chat_user(tok, line, ids);
        Streamer st(tok, show);
        int unfed;
        s.eng->reset_stats();
        GenCtl ctl;
        ctl.fed = &cs.fed;
        MtpGenCfg mg;
        if (s.mtp) { mg.mtp = s.mtp.get(); mg.h_cur = s.mtp_h_cur; mg.draft_k = s.draft_k; mg.conf_thr = s.mtp_conf_thr; mg.h_last_io = &cs.h_last; }
        GenStats g = generate(*s.eng, smp, ids, max_new, tok.eos, &unfed, [&](int t) { st.token(t); }, false, nullptr, &ctl, s.mtp ? &mg : nullptr);
        st.finish();
        if (g.ctx_full) { printf("(context full: %d of %d tokens used; /reset to start over)\n", s.eng->pos(), s.eng->options().max_ctx); if (g.n_gen == 0) continue; }
        carry.clear();
        if (unfed >= 0) carry.push_back(unfed);
        if (unfed != tok.eos) carry.push_back(tok.eos);
        cs.pending = unfed;
        cs.pending_prompt = false;
        fresh = false;
        printf("[%d prompt + %d generated tokens; prefill %.1f tok/s, generation %.2f tok/s]\n", g.n_prompt, g.n_gen,
               g.t_prefill > 0 ? g.n_prompt / g.t_prefill : 0.0, g.t_gen > 0 && g.n_gen > 1 ? (g.n_gen - 1) / g.t_gen : 0.0);
    }
    if (saving && !fresh) chat_save(spath);
    s.finish();
    return 0;
}

static int cmd_bench(const Args& a) {
    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    const int n_new = a.integer("tokens", 128);
    const bool replay = a.has("replay"), all_logits = a.has("logits");
    const int repeat = std::max(replay ? 2 : 1, a.integer("repeat", 1));
    std::unique_ptr<Tekken> tok;
    std::vector<int> ids;
    int eos = -1, bos = 1;
    if (a.has("ids") || a.has("ids-file")) {
        ids = parse_ids(a.has("ids-file") ? read_ids_file(a) : a.str("ids"), s.ck.cfg.vocab);
        bos = ids[0];
    } else {
        tok.reset(new Tekken(Tekken::load(s.ck.dir() + "/tekken.json")));
        tok->check_model_vocab(s.ck.cfg.vocab);
        std::vector<ChatMessage> msgs;
        if (a.has("system")) msgs.push_back({"system", a.str("system"), "", {}});
        msgs.push_back({"user", prompt_text(a, "Explain in a few paragraphs how a refrigerator works."), "", {}});
        ids = build_prompt(*tok, msgs, a.str("effort", "high"));
        eos = tok->eos;
        bos = tok->bos;
    }
    SamplerParams sp;
    sp.temperature = 0.0f;       // greedy
    Sampler smp(sp);
    open_session(a, s, false, -1, "tier");
    if (replay) g_ing.mode = 2;          // the replay records and replays the provider's begin() calls: token steps only
    warm_up(s, bos, g_gpu_sample);
    const CpuSnap c_ready = cpu_snap();
    const double load_s = since_process_start();
    std::string pass_json = "[";
    if (replay) {
        if (!s.base) die("bench --replay: the model has no MoE block");
        s.replay.reset(new ReplayProvider(s.base, s.ck.cfg.top_k, s.ck.cfg.latent));
        s.eng->set_provider(s.replay.get());
    }
    printf("bench: %zu prompt tokens, up to %d generated tokens, greedy, %d pass%s%s%s\n", ids.size(), n_new, repeat, repeat == 1 ? "" : "es",
           all_logits ? ", logits at every step" : "", replay ? ", pass 1 recorded and replayed by the later passes" : "");
    std::vector<int> gen1;
    // --kv-reserve-pattern 10: pass r uses the --kv-reserve emulation of a long context iff the pattern's character r
    // (cyclic) is 1; the other passes start from a reset without it (the slab grows back)
    const std::string kvpat = a.str("kv-reserve-pattern");
    const int kvres = a.integer("kv-reserve", 0);
    for (char ch : kvpat) if (ch != '0' && ch != '1') die("--kv-reserve-pattern must be a string of 0 and 1");
    for (int r = 0; r < repeat; r++) {
        if (!kvpat.empty()) s.eng->set_kv_reserve(kvpat[(size_t)r % kvpat.size()] == '1' ? kvres : 0);
        s.eng->reset();
        if (s.mtp) { s.mtp->reset(); s.mtp->reset_stats(); }
        gpu::sync();                 // the state reset is queued: keep it out of the first token's time
        s.eng->reset_stats();
        if (!(replay && r > 0)) s.reset_provider_stats();
        if (replay) { if (r == 0) s.replay->start_record(); else s.replay->start_replay(); }
        std::vector<int> gen;
        int unfed;
        TokLog tl;
        tl.tiers = replay && r > 0 ? nullptr : s.tiers.get();
        GenCtl ctl;
        ctl.tiers = replay && r > 0 ? nullptr : s.tiers.get();
        MtpGenCfg mg;
        if (s.mtp) { mg.mtp = s.mtp.get(); mg.h_cur = s.mtp_h_cur; mg.draft_k = s.draft_k; mg.conf_thr = s.mtp_conf_thr; }
        GenStats g = generate(*s.eng, smp, ids, n_new, eos, &unfed, [&](int t) { gen.push_back(t); }, all_logits, &tl, &ctl, s.mtp ? &mg : nullptr);
        if (g.ctx_full) die("bench: the sequence does not fit in the context (--ctx %d)", s.eng->options().max_ctx);
        printf("\n---- pass %d of %d%s\n", r + 1, repeat, replay ? (r == 0 ? " (recording)" : " (REPLAY: CPU expert time ~0)") : "");
        print_gen_stats(g, s, &tl);
        if (r == 0) gen1 = gen;
        else printf("generated ids %s those of pass 1\n", gen == gen1 ? "identical to" : "DIFFER from");
        {   // --json: one entry per pass; the file (written after the last pass) is the last pass with the list
            JObj p(6);
            p.integer("pass", r + 1);
            p.num("prefill_tps", g.t_prefill > 0 ? g.n_prompt / g.t_prefill : NAN);
            p.num("gen_tps", g.n_gen > 1 && g.t_gen > 0 ? (g.n_gen - 1) / g.t_gen : NAN);
            p.integer("generated_tokens", g.n_gen);
            p.boolean("ids_equal_pass1", gen == gen1);
            pass_json += (pass_json.size() > 1 ? ",\n      " : "\n      ") + p.done();
        }
        if (r == repeat - 1 && a.has("json")) {
            RunInfo ri;
            ri.command = "bench";
            ri.c_start = g_c_start;
            ri.c_ready = c_ready;
            ri.load_s = load_s;
            ri.effort = tok ? a.str("effort", "high") : "ids";
            ri.output_budget = n_new;
            ri.sp = sp;
            ri.gen_ids = gen;
            ri.stop_reason = stop_reason(g, n_new);
            ri.measurement = replay ? "engine_replay" : "free";
            JObj b(4);
            b.integer("passes", repeat);
            b.boolean("all_logits", all_logits);
            b.boolean("expert_replay", replay);
            b.raw("per_pass", pass_json + "\n    ]");
            ri.extra_json = b.done();
            if (tok) {      // reasoning tokens of the last pass
                Streamer st(*tok, false);
                st.quiet = true;
                for (int t : gen) st.token(t);
                ri.reasoning_tokens = st.reasoning_tokens;
            }
            write_text_file(a.str("json"), run_json(a, s, g, ctl, ri));
        }
        if (a.has("time-attn") && !gen.empty()) {
            // the attention blocks' GPU time at this context: 64 more steps with synchronisation around every attention
            // mixer (EngineOptions::time_attn), so that the generation figures above stay undisturbed
            s.eng->reset_stats();
            s.eng->set_time_attn(true);
            for (int i = 0; i < 64 && s.eng->pos() < s.eng->options().max_ctx; i++) s.eng->step(gen.back(), true);
            s.eng->set_time_attn(false);
            const EngineStats& es = s.eng->stats();
            const double n = es.tokens ? (double)es.tokens : 1.0;
            printf("attention at context %d: %.3f ms per token in the %d attention mixers (projections + attn_step + wo, synchronised), attn_step alone "
                   "%.3f ms; whole step %.3f ms with these synchronisations (64 steps)\n", s.eng->pos(), es.attn_mixer_sec * 1e3 / n, s.eng->n_attn(),
                   es.attn_core_sec * 1e3 / n, es.total() * 1e3 / n);
        }
        if (r == repeat - 1 && !gen.empty()) {
            std::string ids_s;
            for (size_t i = 0; i < gen.size(); i++) ids_s += strf(i ? ",%d" : "%d", gen[i]);
            printf("generated ids: %s\n", ids_s.c_str());
            if (tok) printf("generated text: %s\n", tok->decode(gen, true).c_str());
        }
    }
    printf("\nengine load %.2f s; VRAM: dense model %.3f GB, expert slab %.3f GB\n", s.eng->load_seconds(), (double)s.eng->vram_dense_bytes() / 1e9,
           (double)s.eng->vram_slab_bytes() / 1e9);
    printf("%s\n", s.eng->kv_line().c_str());
    s.finish();
    return 0;
}

static int cmd_check(const Args& a) {
    if (!a.has("ref")) die("nc check needs --ref dump.npz\n%s", USAGE);
    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    Npz ref(a.str("ref"));
    CheckOptions co;
    co.tol = a.num("tol", 2e-4);
    co.floor = a.num("floor", 1e-6);
    const std::string gate = a.str("gate", "array");
    if (gate != "array" && gate != "elem") die("--gate must be array or elem");
    co.gate_elem = gate == "elem";
    co.max_tokens = a.integer("tokens", -1);
    co.follow_near_ties = !a.has("no-follow");
    co.tol_logits = a.num("tol-logits", -1);
    co.explained_ties = a.has("explained-ties");
    const bool long_dump = is_long_dump(ref);
    const int nb = long_dump ? (int)ref.read_int("nblocks")[0] : dump_blocks(ref);
    open_session(a, s, true, nb);
    printf("%s\n", s.eng->kv_line().c_str());
    if (long_dump) {     // tools/kv_lref.py dump: long sequence, normal mode + traced sparse rows
        printf("== long check against %s, experts: %s\n", a.str("ref").c_str(), s.tprov ? "tier manager" : "direct provider");
        if (s.prov && s.eng->slab()) die("check of a long dump: use --provider tier or no --gpu-experts");
        const bool ok = check_long(*s.eng, ref, co, stdout).pass;
        if (s.base) printf("  %s\n", s.provider_stats().c_str());
        printf("  %s\n", s.eng->kv_line().c_str());
        printf("ALL: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (s.tprov) {       // --provider tier: one pass with the tier manager as it is placed
        printf("== check against %s, experts: tier manager\n", a.str("ref").c_str());
        bool ok = check_against(*s.eng, ref, co, stdout).pass;
        printf("  %s\n", s.provider_stats().c_str());
        ok = ok && check_logits_untraced(*s.eng, ref, co, false, stdout).pass && check_logits_untraced(*s.eng, ref, co, true, stdout).pass;
        printf("  %s\n", s.provider_stats().c_str());
        print_lookahead(stdout, s.eng->stats());
        printf("ALL: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (!s.prov) {       // no MoE block: a single pass
        printf("== check against %s\n", a.str("ref").c_str());
        bool ok = check_against(*s.eng, ref, co, stdout).pass;
        ok = ok && check_logits_untraced(*s.eng, ref, co, false, stdout).pass && check_logits_untraced(*s.eng, ref, co, true, stdout).pass;
        printf("ALL: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    std::string rules = a.str("rules", s.eng->slab() ? a.str("gpu-rule", "even") : "cpu");
    bool all_ok = true;
    size_t p = 0;
    while (p <= rules.size()) {
        size_t q = rules.find(',', p);
        if (q == std::string::npos) q = rules.size();
        std::string r = rules.substr(p, q - p);
        p = q + 1;
        if (r.empty()) continue;
        DirectOptions d = s.dopt;
        d.rule = parse_rule(r);
        if (d.rule != GpuRule::NONE && !s.eng->slab()) die("rule \"%s\" needs --gpu-experts N", r.c_str());
        s.eng->set_provider(nullptr);
        s.prov.reset(new DirectProvider(s.ck, d, s.eng->slab()));
        s.eng->set_provider(s.prov.get());
        s.eng->reset_stats();
        printf("== check against %s, experts: %s\n", a.str("ref").c_str(),
               d.rule == GpuRule::NONE ? "CPU only" : d.rule == GpuRule::ALL ? "GPU (every expert while slots last)" : "mixed (even global ids on the GPU while slots last)");
        Timer t;
        CheckResult res = check_against(*s.eng, ref, co, stdout);
        printf("  %s\n  expert pairs: %llu GPU, %llu CPU; %.1f s\n", s.prov->stats_line().c_str(), (unsigned long long)s.eng->stats().gpu_pairs,
               (unsigned long long)s.eng->stats().cpu_pairs, t.sec());
        all_ok = all_ok && res.pass;
        if (res.pass) {      // the normal mode of the engine (no trace, no extra synchronisation) on the same sequence
            CheckResult u1 = check_logits_untraced(*s.eng, ref, co, false, stdout), u2 = check_logits_untraced(*s.eng, ref, co, true, stdout);
            // DirectProvider is deterministic and its VRAM placement is fixed after the first pass: a second sequence after
            // reset(), with the unembedding skipped during the prefix, must reproduce the last logits bit for bit
            const bool bit = u1.last_row.size() == u2.last_row.size() && !u1.last_row.empty() &&
                             memcmp(u1.last_row.data(), u2.last_row.data(), u1.last_row.size() * sizeof(f32)) == 0;
            printf("  reset() + prefix without logits vs logits at every token, last row: %s\n", bit ? "bit-identical" : "NOT bit-identical: FAIL");
            all_ok = all_ok && u1.pass && u2.pass && bit;
        }
        fflush(stdout);
    }
    printf("ALL: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

// Teacher-forced logits: feeds --ids-file, and writes the logits of every row t >= --from as raw little-endian f32
// [rows][vocab] to --out (no sampling). For comparing cache modes on identical inputs.
static int cmd_logits(const Args& a) {
    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    if (!a.has("ids-file") || !a.has("out")) die("nc logits needs --ids-file FILE and --out FILE");
    std::vector<int> ids = parse_ids(read_ids_file(a), s.ck.cfg.vocab);
    const int from = a.integer("from", 0);
    if (from < 0 || from >= (int)ids.size()) die("--from %d outside the %zu ids", from, ids.size());
    open_session(a, s, false, -1, "tier");
    warm_up(s, ids[0]);
    FILE* f = fopen(a.str("out").c_str(), "wb");
    if (!f) die("cannot write %s", a.str("out").c_str());
    const int V = s.ck.cfg.vocab;
    Timer t;
    size_t first = 0;
    if (g_ing.pass_for(from)) {        // --ingest pass|auto: the rows before --from through the layer-major pass
        IngestStats ist;
        if (s.eng->ingest(ids.data(), from, g_ing.io, &ist) == from) first = (size_t)from;
        fprintf(stderr, "%s\n", ingest_line(ist).c_str());
        warn_ingest_refused(ist);
    }
    for (size_t i = first; i < ids.size(); i++) {
        const f32* lg = s.eng->step(ids[i], (int)i >= from);
        if (lg && fwrite(lg, sizeof(f32), (size_t)V, f) != (size_t)V) die("write error on %s", a.str("out").c_str());
    }
    fclose(f);
    printf("logits: %zu ids, rows %d..%zu written to %s (%.1f s)\n%s\n", ids.size(), from, ids.size() - 1, a.str("out").c_str(), t.sec(),
           s.eng->kv_line().c_str());
    s.finish();
    return 0;
}

// nc usage --rlogs a.rlog,b.rlog,... --usage OUT : builds a usage file (version 2: uses AND conversation counts) from
// recorded routing (--route-log files: per MoE block evaluation an int32 block index then top_k int32 expert ids), one
// conversation per file. OUT is read first if it exists and matches the checkpoint (counts are added), then written.
static int cmd_usage(const Args& a) {
    if (!a.has("rlogs") || !a.has("usage")) die("nc usage needs --rlogs FILE[,FILE...] and --usage OUT");
    Checkpoint ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    const ModelConfig& c = ck.cfg;
    if (c.n_moe <= 0) die("nc usage: the model has no MoE block");
    CpuExperts cpu(c, 1);
    TierOptions to;
    to.ram_bytes = (size_t)c.top_k * ((expert_bytes(c) + 63) & ~(size_t)63);
    to.usage_path = a.str("usage");
    to.lock_memory = false;
    to.verbose = !a.has("quiet");
    Tiers T(ck, nullptr, cpu, to);
    const u64 conv0 = T.conversations();
    std::vector<int> ord_of((size_t)c.n_blocks, -1);
    for (int b = 0; b < c.n_blocks; b++) ord_of[(size_t)b] = c.blocks[(size_t)b].moe_ord;
    std::string list = a.str("rlogs");
    size_t files = 0;
    u64 evals = 0;
    for (size_t p = 0; p <= list.size();) {
        size_t q = list.find(',', p);
        if (q == std::string::npos) q = list.size();
        const std::string path = list.substr(p, q - p);
        p = q + 1;
        if (path.empty()) continue;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) die("nc usage: cannot read %s", path.c_str());
        std::vector<i32> rec((size_t)c.top_k + 1);
        std::vector<u32> counts((size_t)T.n_managed(), 0);
        u64 n = 0;
        while (fread(rec.data(), 4, rec.size(), f) == rec.size()) {
            const int b = rec[0];
            if (b < 0 || b >= c.n_blocks || ord_of[(size_t)b] < 0) die("nc usage: %s: record %llu names block %d, not a MoE block", path.c_str(), (unsigned long long)n, b);
            for (int i = 0; i < c.top_k; i++) {
                const int e = rec[(size_t)i + 1];
                if (e < 0 || e >= c.n_experts) die("nc usage: %s: record %llu: expert id %d", path.c_str(), (unsigned long long)n, e);
                counts[(size_t)ord_of[(size_t)b] * (size_t)c.n_experts + (size_t)e]++;
            }
            n++;
        }
        fclose(f);
        if (n % (u64)c.n_moe) die("nc usage: %s: %llu block evaluations is not a multiple of %d MoE blocks", path.c_str(), (unsigned long long)n, c.n_moe);
        T.add_counts(counts.data(), (int)(n / (u64)c.n_moe), true);
        T.conversation_end();            // one recorded file = one conversation (add_counts joins the current one)
        files++;
        evals += n;
        printf("usage: %s: %llu tokens\n", path.c_str(), (unsigned long long)(n / (u64)c.n_moe));
    }
    T.save_usage();
    printf("usage: %zu conversation(s), %llu tokens added; %s now holds %llu conversations (%llu before)\n", files,
           (unsigned long long)(evals / (u64)c.n_moe), to.usage_path.c_str(), (unsigned long long)T.conversations(), (unsigned long long)conv0);
    return 0;
}

// teacher-forced scoring straight into an NPZ archive (layout: src/model/npzw.h and the usage text of `nc score`):
// row i (0 <= i < N = len(ids) - 1) holds the logits after ids[i]; its target is ids[i + 1]. The summaries are computed
// in double from the fp32 row (npzw.h score_row) on a helper thread while the engine computes the next row; the full
// rows at the --full-pos positions are streamed into the archive (no 2 GiB raw file).
static std::vector<int> read_int_list(const std::string& path) {
    std::vector<char> b;
    if (!read_file(path, b)) die("cannot read %s", path.c_str());
    std::vector<int> v;
    std::string t(b.begin(), b.end());
    const char* p = t.c_str();
    for (;;) {
        while (*p && (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == '[' || *p == ']')) p++;
        if (!*p) break;
        char* end = nullptr;
        const long x = strtol(p, &end, 10);
        if (end == p) die("%s: \"%.20s\" is not an integer", path.c_str(), p);
        v.push_back((int)x);
        p = end;
    }
    return v;
}

static int cmd_score(const Args& a) {
    if (!a.has("ids-file") || !a.has("out")) die("nc score needs --ids-file FILE and --out S.npz");
    if (!a.has("kv") || !a.has("iq"))
        die("nc score: give --kv and --iq explicitly (fp32 fp32 = the exact reference; there is no default)");
    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    const std::vector<int> ids = parse_ids(read_ids_file(a), s.ck.cfg.vocab);
    if (ids.size() < 2) die("nc score: at least 2 ids are needed (one row and its target)");
    const int N = (int)ids.size() - 1, V = s.ck.cfg.vocab;
    const int K = a.integer("topk", 64);
    if (K < 1 || K > V) die("--topk must be in 1..%d", V);
    std::vector<int> full;
    if (a.has("full-pos")) {
        full = read_int_list(a.str("full-pos"));
        for (size_t j = 0; j < full.size(); j++)
            if (full[j] < 0 || full[j] >= N || (j && full[j] <= full[j - 1]))
                die("--full-pos: positions must be strictly increasing in 0..%d (entry %zu = %d)", N - 1, j, full[j]);
    }
    const u64 F = full.size();
    if (N > a.integer("ctx", kDefaultCtx)) die("nc score: %d rows do not fit in --ctx", N);
    open_session(a, s, false, -1, "tier");
    warm_up(s, ids[0]);
    NpzWriter w;
    std::string err;
    if (!w.open(a.str("out"), &err)) die("nc score: %s", err.c_str());
    if (!w.begin("full_logits", "<f4", {F, (u64)V})) die("nc score: %s", w.error().c_str());
    std::vector<double> lpt((size_t)N), ent((size_t)N), lse((size_t)N), mn((size_t)N);
    std::vector<i32> tki((size_t)N * (size_t)K);
    std::vector<f32> tkl((size_t)N * (size_t)K), row((size_t)V);
    std::atomic<int> bad{-1};
    std::atomic<bool> wfail{false};
    size_t next_full = 0;
    auto work = [&](int i) {
        RowStats rs;
        if (!score_row(row.data(), V, ids[(size_t)i + 1], K, tki.data() + (size_t)i * (size_t)K, tkl.data() + (size_t)i * (size_t)K, &rs)) {
            bad = i;
            return;
        }
        lpt[(size_t)i] = rs.logprob_target;
        ent[(size_t)i] = rs.entropy;
        lse[(size_t)i] = rs.logsumexp;
        mn[(size_t)i] = rs.min_logprob;
        if (next_full < full.size() && full[next_full] == i) {
            if (!w.write(row.data(), (size_t)V * sizeof(f32))) wfail = true;
            next_full++;
        }
    };
    Timer t;
    std::thread th;
    double nll = 0;
    for (int i = 0; i < N; i++) {
        const f32* lg = s.eng->step(ids[(size_t)i], true);
        if (th.joinable()) th.join();
        if (bad >= 0) die("nc score: non-finite logit in row %d: support failure, nothing exported", (int)bad);
        if (wfail) die("nc score: %s", w.error().c_str());
        memcpy(row.data(), lg, (size_t)V * sizeof(f32));
        th = std::thread(work, i);
        if (i > 0) nll -= lpt[(size_t)i - 1];
        if (!a.has("quiet") && (i + 1) % 512 == 0) fprintf(stderr, "score: %d / %d rows (%.1f rows/s)\n", i + 1, N, (i + 1) / t.sec());
    }
    th.join();
    if (bad >= 0) die("nc score: non-finite logit in row %d: support failure, nothing exported", (int)bad);
    if (wfail) die("nc score: %s", w.error().c_str());
    nll -= lpt[(size_t)N - 1];
    const double t_eng = t.sec();
    std::vector<i32> ids32(ids.begin(), ids.end()), full32(full.begin(), full.end());
    const u64 n = (u64)N, k = (u64)K;
    bool ok = w.end() && w.add("ids", "<i4", {n + 1}, ids32.data(), ids32.size() * 4) &&
              w.add("logprob_target", "<f8", {n}, lpt.data(), lpt.size() * 8) && w.add("entropy", "<f8", {n}, ent.data(), ent.size() * 8) &&
              w.add("logsumexp", "<f8", {n}, lse.data(), lse.size() * 8) && w.add("topk_ids", "<i4", {n, k}, tki.data(), tki.size() * 4) &&
              w.add("topk_logits", "<f4", {n, k}, tkl.data(), tkl.size() * 4) && w.add("full_pos", "<i4", {F}, full32.data(), full32.size() * 4) &&
              w.add("min_logprob", "<f8", {n}, mn.data(), mn.size() * 8);
    ok = ok && w.close();
    if (!ok) die("nc score: %s", w.error().c_str());
    printf("score: %d rows (%zu ids), %llu full rows, top-%d; mean NLL %.6f nats (perplexity %.4f); %.1f s (%.1f rows/s) -> %s\n%s\n", N, ids.size(),
           (unsigned long long)F, K, nll / N, std::exp(nll / N), t_eng, N / t_eng, a.str("out").c_str(), s.eng->kv_line().c_str());
    s.finish();
    return 0;
}

// ------------------------------------------------------------------------------------------------ nc serve
// The engine behind src/server/api.h (EngineGenerator):
// one conversation state, reused when a request's rendered ids extend the ids fed so far (token level), or when the
// request is "the previous conversation + the answer we produced + one user message" (message level: re-tokenising a
// generated answer does not always give back the sampled ids); otherwise reset and full prefill. Sampling goes through
// the GPU candidates as in run (--gpu-sample). Cancellation (client gone, server stopping) is checked before every
// prompt token and before every generated token.
// Live statistics of the engine for /health (ApiOptions::health_extra): written by the engine thread only (after every
// generated token, at the end of every answer), read by the server's I/O threads. A sequence counter makes a reader see
// one consistent publication (it retries while a write is in progress); every value is a relaxed atomic, so a reader
// never blocks the engine. Cost per generated token: one copy of Tiers::Stats and a few stores (no GPU query: the VRAM
// figures are sampled at the end of an answer only).
static std::chrono::steady_clock::time_point g_t_start;     // top of main(): the origin of uptime_ms
struct LiveStats {
    enum { UPTIME, TOKENS, LOOKUPS, VRAM_HITS, RAM_HITS, SSD_LOADS, SSD_BYTES, IN_VRAM, IN_RAM, TOTAL, VRAM_USED, VRAM_TOTAL, RAM_BYTES, N };
    std::atomic<u64> seq{0};
    std::atomic<u64> v[N] = {};
    bool tiers = false;              // the tier provider is in use (constant once the server runs)
    bool vram_known = false;         // engine thread: the VRAM figures have been sampled at least once
    std::atomic<bool> vram_pub{false};
    // engine thread only
    u64 tokens = 0;
    u64 vram_used = 0, vram_total = 0;
    u64 raw_prev[5] = {}, offset[5] = {};          // Tiers::stats() may be reset: published sums never decrease
    // the four counters of the request (expert_lookups, vram_hits, ram_hits, ssd_loads) and ssd_bytes_read from Tiers::Stats
    static void counts(const Tiers::Stats& t, u64 out[5]) {
        out[1] = t.hits_vram;
        out[2] = t.hits_ram;
        out[3] = t.misses + t.pf_used_inflight;
        out[0] = out[1] + out[2] + out[3];
        out[4] = t.bytes_read + t.pf_bytes;
    }
    void sample_vram() {
        vram_total = (u64)gpu::mem_total();
        const u64 f = (u64)gpu::mem_free();
        vram_used = vram_total > f ? vram_total - f : 0;
        vram_known = vram_total > 0;
    }
    void publish(const Session& s) {
        u64 val[N] = {};
        val[UPTIME] = (u64)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - g_t_start).count();
        val[TOKENS] = tokens;
        if (tiers) {
            u64 raw[5];
            counts(s.tiers->stats(), raw);
            if (raw[0] < raw_prev[0])
                for (int i = 0; i < 5; i++) offset[i] += raw_prev[i];
            for (int i = 0; i < 5; i++) { raw_prev[i] = raw[i]; val[LOOKUPS + i] = offset[i] + raw[i]; }
            val[IN_VRAM] = (u64)s.tiers->n_vram_slots();
            val[IN_RAM] = (u64)s.tiers->n_ram_slots();
            val[TOTAL] = (u64)s.n_experts;
            val[RAM_BYTES] = (u64)s.tiers->n_ram_slots() * (u64)s.tiers->ram_stride();
        }
        val[VRAM_USED] = vram_used;
        val[VRAM_TOTAL] = vram_total;
        const u64 q = seq.load(std::memory_order_relaxed);
        seq.store(q + 1, std::memory_order_relaxed);             // odd: a write is in progress
        std::atomic_thread_fence(std::memory_order_release);
        for (int i = 0; i < N; i++) v[i].store(val[i], std::memory_order_relaxed);
        vram_pub.store(vram_known, std::memory_order_relaxed);
        seq.store(q + 2, std::memory_order_release);
    }
    // any thread: the JSON object of /health "engine" ("" until the first publication)
    std::string json() const {
        u64 val[N];
        bool vk = false;
        for (int tries = 0;; tries++) {
            const u64 q1 = seq.load(std::memory_order_acquire);
            if (q1 == 0) return std::string();
            if (q1 & 1) { if (tries > 1000) return std::string(); std::this_thread::yield(); continue; }
            for (int i = 0; i < N; i++) val[i] = v[i].load(std::memory_order_relaxed);
            vk = vram_pub.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq.load(std::memory_order_relaxed) == q1) break;
            if (tries > 1000) return std::string();
        }
        std::string r = strf("{\"uptime_ms\":%llu,\"tokens_generated\":%llu", (unsigned long long)val[UPTIME], (unsigned long long)val[TOKENS]);
        if (tiers)
            r += strf(",\"expert_lookups\":%llu,\"vram_hits\":%llu,\"ram_hits\":%llu,\"ssd_loads\":%llu,\"ssd_bytes_read\":%llu,"
                      "\"experts_in_vram\":%llu,\"experts_in_ram\":%llu,\"experts_total\":%llu",
                      (unsigned long long)val[LOOKUPS], (unsigned long long)val[VRAM_HITS], (unsigned long long)val[RAM_HITS],
                      (unsigned long long)val[SSD_LOADS], (unsigned long long)val[SSD_BYTES], (unsigned long long)val[IN_VRAM],
                      (unsigned long long)val[IN_RAM], (unsigned long long)val[TOTAL]);
        if (vk) r += strf(",\"vram_used_bytes\":%llu,\"vram_total_bytes\":%llu", (unsigned long long)val[VRAM_USED], (unsigned long long)val[VRAM_TOTAL]);
        if (tiers) r += strf(",\"ram_experts_bytes\":%llu", (unsigned long long)val[RAM_BYTES]);
        return r + "}";
    }
};

struct EngineGenerator : Generator {
    Session& s;
    LiveStats* live = nullptr;    // /health statistics (may be null)
    const Tekken& tok;
    std::string id;
    std::vector<int> held;        // exactly the ids the engine has consumed since its last reset
    std::vector<f32> held_h_last; // h_{held.size()-1} for MTP continuation across turns/prefix reuse
    std::vector<ChatMessage> last_msgs;
    std::string last_effort, last_content, last_reasoning;
    bool last_eos = false;
    int default_max = 2048;
    EngineGenerator(Session& s_, const Tekken& t, std::string i) : s(s_), tok(t), id(std::move(i)) {}
    GeneratorInfo info() const override {
        GeneratorInfo g;
        g.model_id = id;
        g.context_length = s.eng->options().max_ctx;
        g.default_max_tokens = default_max;
        g.default_min_p = 0.005f;
        return g;
    }
    std::string check(const ChatRequest& r) const override { return chat_error(r.messages, r.reasoning_effort); }
    static bool same(const ChatMessage& a, const ChatMessage& b) { return a.role == b.role && a.content == b.content && a.reasoning == b.reasoning; }
    void chat(const ChatRequest& r, TokenSink& sink) override {
        Engine& eng = *s.eng;
        const int ctx = eng.options().max_ctx;
        Timer t_all;
        std::vector<int> ids;
        size_t from = 0;
        const size_t n = last_msgs.size();
        const bool extends = last_eos && !held.empty() && r.reasoning_effort == last_effort && r.messages.size() == n + 2 &&
                             r.messages[n].role == "assistant" && r.messages[n].content == last_content && r.messages[n].reasoning == last_reasoning &&
                             r.messages[n + 1].role == "user" && std::equal(last_msgs.begin(), last_msgs.end(), r.messages.begin(), same);
        const char* how = "reset";
        if (extends) {
            ids = held;
            ids.push_back(tok.eos);
            chat_user(tok, r.messages[n + 1].content, ids);
            from = held.size();
            how = "message-level";
        } else {
            ids = build_prompt(tok, r.messages, r.reasoning_effort);
            if (!held.empty() && held.size() < ids.size() && std::equal(held.begin(), held.end(), ids.begin())) {
                from = held.size();
                how = "token-level";
            }
        }
        last_eos = false;
        if ((int)ids.size() >= ctx)
            return sink.error(400, strf("the prompt has %zu tokens, the context %d", ids.size(), ctx), "context_length_exceeded");
        if (from == 0) { eng.reset(); if (s.mtp) s.mtp->reset(); held.clear(); held_h_last.clear(); }
        Usage u;
        u.prompt_tokens = (int)ids.size();
        u.cached_tokens = (int)from;
        SamplerParams sp;
        sp.temperature = r.temperature;
        sp.top_p = r.top_p;
        sp.min_p = r.min_p;
        sp.top_k = r.top_k;
        sp.seed = r.has_seed ? (u64)r.seed : (u64)std::chrono::steady_clock::now().time_since_epoch().count();
        Sampler smp(sp);
        f32 delta = 0;
        const bool gs = g_gpu_sample && smp.cand_delta(&delta);
        const f32* logits = nullptr;
        const LogitCands* cd = nullptr;
        auto step_logits = [&](int tk) {
            if (gs) { cd = eng.step_cands(tk, delta); logits = nullptr; }
            else { cd = nullptr; logits = eng.step(tk, true); }
        };
        const bool use_mtp_srv = s.mtp && s.mtp_h_cur;
        const int dim = eng.cfg().dim;
        const int pos_start = eng.pos();
        if (use_mtp_srv && pos_start > 0 && (int)held_h_last.size() == dim)
            s.mtp->step(ids[from], held_h_last.data(), pos_start - 1, false);
        Timer t_pf;
        // the new part of the prompt but its last token through the layer-major pass when the policy says so; the
        // client vanishing (or the server stopping) during the pass is checked before every block of it: the sequence is
        // then reset (its state is undefined) and the next request starts from scratch
        const char* ing_how = "token steps";
        std::string ing_result = "token_steps", ing_note;      // usage.engine "ingest" / "ingest_note" (run report's ingest.result)
        {
            const int n_pass = (int)(ids.size() - from) - 1;
            if (g_ing.pass_for(n_pass)) {
                IngestOptions io = g_ing.io;
                std::vector<f32> h_ing;
                if (use_mtp_srv) io.h_out = &h_ing;
                io.cancel = [&sink] { return sink.cancelled(); };
                IngestStats ist;
                const int got = eng.ingest(ids.data() + from, n_pass, io, &ist);
                if (got < 0) {
                    held.clear();
                    held_h_last.clear();
                    if (s.mtp) s.mtp->reset();
                    if (s.eng->options().verbose)
                        fprintf(stderr, "serve: %s cancelled during the ingestion pass (%d new tokens, %.2f s; the engine was free %.0f ms after the cancel)\n",
                                r.id.c_str(), n_pass, ist.sec, ist.sec_cancel * 1e3);
                    return;
                }
                if (s.eng->options().verbose) fprintf(stderr, "serve: %s: %s\n", r.id.c_str(), ingest_line(ist).c_str());
                if (got == n_pass) {
                    if (use_mtp_srv) {
                        for (int q = 0; q < n_pass; q++)
                            s.mtp->step(ids[from + (size_t)q + 1], h_ing.data() + (size_t)q * (size_t)dim, pos_start + q, false);
                    }
                    held.insert(held.end(), ids.begin() + (long long)from, ids.begin() + (long long)from + n_pass);
                    from += (size_t)n_pass;
                    ing_how = "layer-major pass";
                    ing_result = "pass";
                } else {
                    ing_result = "not_run";
                    ing_note = ist.note;
                    warn_ingest_refused(ist);
                }
            }
        }
        const size_t pf_first = from;
        for (size_t i = from; i < ids.size(); i++) {
            if (sink.cancelled()) {             // every token (an atomic read), not every 16: ~0.4 s at 40 tokens/s
                if (use_mtp_srv && eng.pos() > 0) {
                    held_h_last.resize((size_t)dim);
                    gpu::download(held_h_last.data(), s.mtp_h_cur, (size_t)dim * sizeof(f32));
                }
                if (s.eng->options().verbose) fprintf(stderr, "serve: %s cancelled during the prompt (%zu of %zu new tokens fed)\n", r.id.c_str(), i - from, ids.size() - from);
                return;                                            // held stays equal to what was fed
            }
            if (use_mtp_srv && i > pf_first)
                s.mtp->step_dev(ids[i], s.mtp_h_cur, eng.pos() - 1, false);
            if (i + 1 == ids.size()) step_logits(ids[i]);
            else eng.step(ids[i], false);
            if (use_mtp_srv) gpu::copy(s.mtp_h_cur, eng.hidden_dev(0), (size_t)dim * sizeof(f32));
            held.push_back(ids[i]);
        }
        const double s_pf = t_pf.sec();
        OutputParser p(tok);
        std::vector<OutputParser::Delta> d;
        std::string content, reasoning;
        bool other_channel = false;
        auto emit = [&] {
            for (auto& x : d) {
                if (x.channel == OutputParser::REASONING) { sink.reasoning(x.text); reasoning += x.text; }
                else if (x.channel == OutputParser::CONTENT) { sink.content(x.text); content += x.text; }
                else other_channel = true;
            }
            d.clear();
        };
        FinishReason why = FinishReason::Length;
        u64 st0[5] = {};                              // usage.engine: the tier counters of the generation loop
        if (s.tiers) LiveStats::counts(s.tiers->stats(), st0);
        Timer t_gen;
        bool cancelled = false;
        auto emit_tok = [&](int t) -> bool {
            u.completion_tokens++;
            if (live) { live->tokens++; live->publish(s); }
            const bool was_r = p.state == OutputParser::REASONING;
            const bool more = p.feed(t, &d);
            if (was_r || p.state == OutputParser::REASONING) u.reasoning_tokens++;
            emit();
            return more;
        };
        if (use_mtp_srv) {
            MtpHead* mtp = s.mtp.get();
            if (sink.cancelled()) cancelled = true;
            else {
                int t = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
                if (t < 0) { if (!logits) logits = eng.fetch_logits(); t = smp.sample(logits, eng.cfg().vocab); }
                if (!emit_tok(t)) why = FinishReason::Stop;
                int cur = t;
                while (why != FinishReason::Stop && u.completion_tokens < r.max_tokens && eng.pos() < ctx) {
                    if (sink.cancelled()) { cancelled = true; break; }
                    const int P = eng.pos() - 1;
                    const int max_room = std::min({s.draft_k, r.max_tokens - u.completion_tokens - 1, ctx - eng.pos() - 1});
                    if (max_room <= 0) {
                        mtp->step_dev(cur, s.mtp_h_cur, P, false);
                        step_logits(cur);
                        gpu::copy(s.mtp_h_cur, eng.hidden_dev(0), (size_t)dim * sizeof(f32));
                        held.push_back(cur);
                        t = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
                        if (t < 0) { if (!logits) logits = eng.fetch_logits(); t = smp.sample(logits, eng.cfg().vocab); }
                        if (!emit_tok(t)) { why = FinishReason::Stop; break; }
                        cur = t;
                        continue;
                    }
                    mtp->step_dev(cur, s.mtp_h_cur, P, true);
                    int dr[3] = {0, 0, 0};
                    int k_used = 0;
                    dr[0] = mtp->argmax();
                    if (!(s.mtp_conf_thr > 0.0f && mtp->max_prob() < s.mtp_conf_thr)) {
                        k_used = 1;
                        for (int j = 1; j < max_room; j++) {
                            mtp->step_dev(dr[j - 1], mtp->hidden_dev(), P + j, true);
                            const int dj = mtp->argmax();
                            if (s.mtp_conf_thr > 0.0f && mtp->max_prob() < s.mtp_conf_thr) break;
                            dr[j] = dj;
                            k_used++;
                        }
                    }
                    if (k_used == 0) {
                        step_logits(cur);
                        gpu::copy(s.mtp_h_cur, eng.hidden_dev(0), (size_t)dim * sizeof(f32));
                        held.push_back(cur);
                        t = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
                        if (t < 0) { if (!logits) logits = eng.fetch_logits(); t = smp.sample(logits, eng.cfg().vocab); }
                        if (!emit_tok(t)) { why = FinishReason::Stop; break; }
                        cur = t;
                        continue;
                    }
                    const int B = k_used + 1;
                    int vtok[4] = {cur, dr[0], dr[1], dr[2]};
                    LogitCands cands[4];
                    const f32* lrows[4] = {};
                    eng.step_batch(vtok, B, true, gs, delta, gs ? cands : nullptr, lrows);
                    auto sample_row = [&](int rr) -> int {
                        int y = (gs && cands[rr].n > 0) ? smp.sample_cands(cands[rr].id, cands[rr].val, cands[rr].n, cands[rr].max) : -1;
                        if (y < 0) {
                            const f32* row = lrows[rr] ? lrows[rr] : eng.fetch_logits_row(rr);
                            y = smp.sample(row, eng.cfg().vocab);
                        }
                        return y;
                    };
                    int a = 0, nxt = -1;
                    bool eos_in_draft = false;
                    for (int j = 0; j < k_used; j++) {
                        const int y = sample_row(j);
                        if (y == dr[j]) {
                            a++;
                            if (y == tok.eos) { eos_in_draft = true; break; }
                        } else { nxt = y; break; }
                    }
                    if (!eos_in_draft && a == k_used) nxt = sample_row(k_used);
                    if (eos_in_draft) {
                        eng.rollback(P + 1 + a);
                        held.push_back(cur);
                        for (int j = 0; j < a - 1; j++) held.push_back(dr[j]);
                        gpu::copy(s.mtp_h_cur, eng.hidden_dev(a - 1), (size_t)dim * sizeof(f32));
                        mtp->truncate(P + 1);
                        for (int j = 0; j < a - 1; j++) mtp->step_dev(dr[j], eng.hidden_dev(j), P + 1 + j, false);
                        for (int j = 0; j < a; j++) emit_tok(dr[j]);
                        why = FinishReason::Stop;
                        break;
                    }
                    if (a < k_used) eng.rollback(P + 2 + a);
                    held.push_back(cur);
                    for (int j = 0; j < a; j++) held.push_back(dr[j]);
                    gpu::copy(s.mtp_h_cur, eng.hidden_dev(a), (size_t)dim * sizeof(f32));
                    mtp->truncate(P + 1);
                    for (int j = 0; j < a; j++) mtp->step_dev(dr[j], eng.hidden_dev(j), P + 1 + j, false);
                    for (int j = 0; j < a; j++) emit_tok(dr[j]);
                    if (!emit_tok(nxt)) { why = FinishReason::Stop; break; }
                    cur = nxt;
                }
            }
            if (eng.pos() > 0) {
                held_h_last.resize((size_t)dim);
                gpu::download(held_h_last.data(), s.mtp_h_cur, (size_t)dim * sizeof(f32));
            }
        } else {
            for (int k = 0; k < r.max_tokens; k++) {
                if (sink.cancelled()) { cancelled = true; break; }
                int t = cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
                if (t < 0) {
                    if (!logits) logits = eng.fetch_logits();
                    t = smp.sample(logits, eng.cfg().vocab);
                }
                if (!emit_tok(t)) { why = FinishReason::Stop; break; }          // EOS: not fed (the next prompt contains it)
                if (k + 1 == r.max_tokens || eng.pos() >= ctx) break;     // the last token is not fed either
                step_logits(t);
                held.push_back(t);
            }
        }
        const double s_gen = t_gen.sec();
        u64 st1[5] = {};
        if (s.tiers) LiveStats::counts(s.tiers->stats(), st1);
        if (live) { live->sample_vram(); live->publish(s); }      // the end of an answer: the VRAM figures too
        if (s.eng->options().verbose)
            fprintf(stderr, "serve: %s: %d prompt tokens, %d reused (%s), %zu ingested in %.2f s (%.1f tokens/s, %s); %d generated (%d reasoning) in %.2f s "
                    "(%.2f tokens/s)%s; context %d\n", r.id.c_str(), u.prompt_tokens, u.cached_tokens, how, ids.size() - (size_t)u.cached_tokens, s_pf,
                    s_pf > 0 ? (double)(ids.size() - (size_t)u.cached_tokens) / s_pf : 0.0, ing_how, u.completion_tokens, u.reasoning_tokens, s_gen,
                    u.completion_tokens > 1 && s_gen > 0 ? (u.completion_tokens - 1) / s_gen : 0.0,
                    cancelled ? ", CANCELLED (client gone)" : why == FinishReason::Stop ? ", stop" : ", length", eng.pos());
        if (cancelled) return;
        // usage.engine: exact figures of this answer (fields absent when not available: --provider direct has no tiers)
        u.engine_json = strf("{\"prompt_ms\":%.1f,\"generation_ms\":%.1f,\"tokens_per_second\":%.2f", s_pf * 1e3, s_gen * 1e3,
                             u.completion_tokens > 1 && s_gen > 0 ? (u.completion_tokens - 1) / s_gen : 0.0);
        u.engine_json += ",\"ingest\":";
        json_quote(u.engine_json, ing_result);
        if (!ing_note.empty()) { u.engine_json += ",\"ingest_note\":"; json_quote(u.engine_json, ing_note); }
        if (s.tiers && st1[0] >= st0[0] && st1[1] >= st0[1] && st1[2] >= st0[2] && st1[3] >= st0[3] && st1[4] >= st0[4]) {
            u.engine_json += strf(",\"expert_lookups\":%llu,\"vram_hits\":%llu,\"ram_hits\":%llu,\"ssd_loads\":%llu,\"ssd_bytes_read\":%llu",
                                  (unsigned long long)(st1[0] - st0[0]), (unsigned long long)(st1[1] - st0[1]), (unsigned long long)(st1[2] - st0[2]),
                                  (unsigned long long)(st1[3] - st0[3]), (unsigned long long)(st1[4] - st0[4]));
        }
        if (s.tiers) {
            u.engine_json += strf(",\"experts_in_vram\":%d,\"experts_in_ram\":%d,\"experts_total\":%zu", s.tiers->n_vram_slots(), s.tiers->n_ram_slots(),
                                  s.n_experts);
            if (live && live->vram_known)
                u.engine_json += strf(",\"vram_used_bytes\":%llu,\"vram_total_bytes\":%llu", (unsigned long long)live->vram_used,
                                      (unsigned long long)live->vram_total);
            u.engine_json += strf(",\"ram_experts_bytes\":%llu", (unsigned long long)s.tiers->n_ram_slots() * (unsigned long long)s.tiers->ram_stride());
        }
        u.engine_json += "}";
        p.finish(&d);
        emit();
        if (why == FinishReason::Stop && !other_channel && !sink.cancelled()) {
            last_msgs = r.messages;
            last_effort = r.reasoning_effort;
            last_content = content;
            last_reasoning = reasoning;
            last_eos = true;
        }
        sink.finish(why, u);
    }
};

// the console handler and the --quit-on-stdin thread run on their own threads and may fire while cmd_serve
// is already leaving (the stdin thread can still sit in fgets when Ctrl+C stopped the server): they reach the server
// only through this pointer, under the mutex that cmd_serve takes to clear it before the server is destroyed.
static ApiServer* g_srv = nullptr;
static std::mutex g_srv_mu;
static void stop_server() {
    std::lock_guard<std::mutex> g(g_srv_mu);
    if (g_srv) g_srv->stop();
}
static BOOL WINAPI on_ctrl(DWORD type) {
    stop_server();
    if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT) Sleep(3000);      // window closed: let main() save the usage file
    return TRUE;
}

static int cmd_serve(const Args& a) {
    // bind address: loopback unless a non-loopback --host is asked for explicitly together with --allow-remote
    const std::string host = a.str("host", "127.0.0.1");
    if (!http::is_loopback_address(host) && !a.has("allow-remote"))
        die("serve: --host %s is not a loopback address: add --allow-remote to accept connections from the network (and set --api-key)", host.c_str());
    // the other serve options are checked before the model is loaded too (a bad --port was reported after
    // 10 s of loading; --max-tokens 0 or less silently became 1 token per request, the API's lower clamp)
    const int port = a.integer("port", 8080), queue = a.integer("queue", 4), default_max = a.integer("max-tokens", 2048);
    if (port < 0 || port > 65535) die("serve: --port %d outside 0..65535 (0 = any free port)", port);
    if (queue < 0) die("serve: --queue must be >= 0");
    if (default_max < 1) die("serve: --max-tokens (the default of a request without max_tokens) must be >= 1");
    // --page FILE: served at GET / instead of the built-in page, read once here, before the model is loaded
    std::string page;
    if (a.has("page")) {
        const std::string pf = a.str("page");
        const long long kMaxPage = 4ll << 20;
        FILE* f = _wfopen(widen_path(pf).c_str(), L"rb");
        if (!f) die("serve: cannot read --page %s (no such file, or it cannot be opened)", pf.c_str());
        long long n = -1;
        if (_fseeki64(f, 0, SEEK_END) == 0) n = _ftelli64(f);
        if (n < 0 || _fseeki64(f, 0, SEEK_SET) != 0) { fclose(f); die("serve: cannot read --page %s", pf.c_str()); }
        if (n == 0) { fclose(f); die("serve: --page %s is empty", pf.c_str()); }
        if (n > kMaxPage) { fclose(f); die("serve: --page %s is %lld bytes, more than the limit of %lld (4 MB)", pf.c_str(), n, kMaxPage); }
        page.resize((size_t)n);
        const size_t got = fread(page.data(), 1, (size_t)n, f);
        fclose(f);
        if (got != (size_t)n) die("serve: cannot read --page %s (read %zu of %lld bytes)", pf.c_str(), got, n);
        if (!utf8_valid(page)) die("serve: --page %s is not valid UTF-8", pf.c_str());
    }
    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    Tekken tok = Tekken::load(s.ck.dir() + "/tekken.json");
    tok.check_model_vocab(s.ck.cfg.vocab);
    Args aa = a;
    aa.cmd = "run";              // the run defaults (FP8 caches, lookahead, 12-bit packing)
    open_session(aa, s, false, -1, "tier");
    warm_up(s, tok.bos, g_gpu_sample);
    EngineGenerator gen(s, tok, a.str("model-name", "mistral-5-nano"));
    gen.default_max = default_max;
    LiveStats live;                               // /health "engine"
    live.tiers = s.tiers != nullptr;
    live.sample_vram();
    live.publish(s);
    gen.live = &live;
    ApiOptions o;
    o.page_html = std::move(page);
    o.health_extra = [&live] { return live.json(); };
    o.http.bind = host;
    o.http.port = port;
    o.api_key = a.str("api-key", "");
    if (o.api_key.empty())
        if (const char* k = getenv("NC_API_KEY")) o.api_key = k;
    o.max_queue = queue;
    o.log = [](const std::string& l) { fprintf(stderr, "%s\n", l.c_str()); };
    if (!http::is_loopback_address(o.http.bind) && o.api_key.empty())
        fprintf(stderr, "warning: %s is reachable from the network and no --api-key is set\n", o.http.bind.c_str());
    ApiServer srv(gen, o);
    if (std::string e = srv.start(); !e.empty()) die("serve: %s", e.c_str());
    {
        std::lock_guard<std::mutex> g(g_srv_mu);
        g_srv = &srv;
    }
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    // the line starts with "serve: http" (scripts wait for it); the product names itself after the address
    fprintf(stderr, "serve: http://%s:%d/ (ChonkStream; model %s, context %d, queue %d%s%s)\n", host.c_str(), srv.port(), gen.id.c_str(),
            s.eng->options().max_ctx, o.max_queue, o.api_key.empty() ? "" : ", API key required", o.page_html.empty() ? "" : ", page from --page");
    fflush(stderr);
    std::thread quit;
    if (a.has("quit-on-stdin")) {       // tests / scripts: "quit" or the end of stdin stops the server cleanly
        quit = std::thread([] {
            char buf[256];
            while (fgets(buf, sizeof buf, stdin))
                if (!strncmp(buf, "quit", 4) || !strncmp(buf, "exit", 4)) break;
            stop_server();
        });
    }
    srv.run();                                   // generation on this thread (the engine's) until stop()
    // run() returns as soon as a stop() has BEGUN on another thread; this stop() returns when that one is
    // complete (I/O threads joined), so that the request cancelled by the stop is in the statistics below (it was
    // missing: "27 chat requests: 18 completed, 2 cancelled, 6 errors")
    srv.stop();
    SetConsoleCtrlHandler(on_ctrl, FALSE);
    {
        std::lock_guard<std::mutex> g(g_srv_mu);
        g_srv = nullptr;
    }
    const ApiStats st = srv.stats();
    fprintf(stderr, "serve: stopped; %llu chat requests: %llu completed, %llu cancelled, %llu busy, %llu errors\n", st.chat_requests, st.completed,
            st.cancelled, st.rejected_busy, st.errors);
    if (quit.joinable()) quit.detach();          // may still be blocked in fgets; the process ends below
    s.finish();                                  // saves the usage file
    return 0;
}

static int cmd_tokens(const Args& a) {
    if (!has_prompt(a)) die("nc tokens needs --prompt TEXT or --prompt-file FILE\n%s", USAGE);
    Tekken tok = Tekken::load(ckpt_dir(a) + "/tekken.json");
    std::vector<ChatMessage> msgs;
    if (a.has("system")) msgs.push_back({"system", a.str("system"), "", {}});
    msgs.push_back({"user", prompt_text(a), "", {}});
    std::vector<int> ids = build_prompt(tok, msgs, a.str("effort", "high"));
    std::string s;
    for (size_t i = 0; i < ids.size(); i++) s += strf(i ? ",%d" : "%d", ids[i]);
    printf("%s\n", s.c_str());
    fprintf(stderr, "%zu tokens: %s\n", ids.size(), tok.decode(ids, true).c_str());
    if (a.has("out")) {
        FILE* f = fopen(a.str("out").c_str(), "wb");
        if (!f) die("cannot write %s", a.str("out").c_str());
        fputs(s.c_str(), f);
        fclose(f);
    }
    return 0;
}

int main() {
    g_t_start = std::chrono::steady_clock::now();
    g_c_start = cpu_snap();                  // run.json: load window and free RAM before any allocation
    g_ram_free_start = ram_free_gib();
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    {   // ANSI escapes (dimmed reasoning) on a console
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD m;
        if (GetConsoleMode(h, &m)) SetConsoleMode(h, m | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
    Args a = parse_args();
    if (a.cmd.empty() || a.cmd == "help" || a.has("help")) { fputs(USAGE, stdout); return a.cmd.empty() && !a.has("help") ? 2 : 0; }
    if (a.cmd == "run") return cmd_run(a);
    if (a.cmd == "bench") return cmd_bench(a);
    if (a.cmd == "check") return cmd_check(a);
    if (a.cmd == "tokens") return cmd_tokens(a);
    if (a.cmd == "usage") return cmd_usage(a);
    if (a.cmd == "logits") return cmd_logits(a);
    if (a.cmd == "score") return cmd_score(a);
    if (a.cmd == "serve") return cmd_serve(a);
    die("unknown command \"%s\"\n%s", a.cmd.c_str(), USAGE);
}
