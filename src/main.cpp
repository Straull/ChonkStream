// main.cpp â€” the `nc` command line of ChonkStream: run (chat / one prompt), serve (local server), score, bench, check
// (validation against ref/ncref.py), usage, tokens, logits, help.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <shellapi.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "common/config.h"
#include "common/cpudispatch.h"
#include "common/opsrt.h"
#include "common/program_dir.h"
#include "gpu/graph.h"
#include "gpu/linear.h"
#include "gpu/vram.h"
#include "load/json.h"
#include "model/check.h"
#include "model/direct.h"
#include "model/engine.h"
#include "model/npzw.h"
#include "model/replay.h"
#include "model/draftgen.h"
#include "model/mtpdraft.h"
#include "model/sampler.h"
#include "model/session.h"
#include "runs/jobs.h"
#include "runs/recorder.h"
#include "server/api.h"
#include "server/guard.h"
#include "server/privacy.h"
#include "server/hooks.h"
#include "server/internals.h"
#include "server/reqlog.h"
#include "server/sessions.h"
#include "tok/chat.h"
#include "common/version.h"
#include "cpu/cpuexp.h"
#include "tier/tier.h"
#include "tier/program_file.h"
#include "tier/topics_make.h"
#include "tier/tprov.h"
#include "tier/vmode.h"
#include "vision/vision.h"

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
    "            [--model-name ID (mistral-5-nano)] [--max-tokens N (32768, at most half of --ctx: a request without max_tokens)] [--page FILE]\n"
    "            [--workspace-dir DIR|off] [--quit-on-stdin]\n"
    "            local server: GET / serves a chat page; http://HOST:PORT/v1 is the OpenAI-compatible base URL\n"
    "            (POST /v1/chat/completions with text + image_url vision inputs, GET /v1/models); /api/* stores\n"
    "            projects, conversations and attached files on disk under --workspace-dir (default data\\workspace);\n"
    "            GET /health: state and engine statistics. Tier options as for run. --queue: requests that may wait\n"
    "            behind the running one.\n"
    "            --allow-remote opens the server to other computers and needs a key (nc newkey makes one), with --host 0.0.0.0\n"
    "            or the address of one network card; with a loopback --host: for a proxy or tunnel on this PC. The key gives\n"
    "            the model only; --remote-chats, --remote-tools, --remote-mcp, --remote-folders, --remote-jobs, --remote-runs,\n"
    "            --remote-snapshots, --remote-backup and --remote-settings each open one part more (docs/SECURITY-MODEL.md).\n"
    "            A first lock over plain HTTP: not fit for the public internet\n"
    "            --allow-host NAME[,NAME] (more names accepted in the address of the server; default: localhost and, with\n"
    "            a non-loopback --host, IP addresses). The /api/ routes need the header X-NC-Token: the page has it, scripts of\n"
    "            this Windows account find it in data\\run\\server-PORT.json while the server runs\n"
    "            --page FILE: serve FILE at GET / instead of the built-in chat page (for example web\\chat.html; read once\n"
    "            at start, at most 4 MB, UTF-8; same headers and content security policy as the built-in page, so its\n"
    "            <script> and <style> tags need nonce=\"__NC_NONCE__\")\n"
    "            --quit-on-stdin: a line \"quit\" or the end of stdin stops the server cleanly (the usage file is saved): the\n"
    "            way scripts stop it\n"
    "            --sessions-gb N (disk quota of the named snapshots in data\\sessions, default 64)\n"
    "            --internals-gb N (disk quota of the recordings in data\\internals that requests with \"internals\" ask for,\n"
    "                          default 2, 0 = no files; see the internals API in the documentation)\n"
    "            --prompt-cache-gb N (on-disk prompt cache in data\\prompt-cache; default 0 = off)  --prompt-cache-min T (the\n"
    "                          shortest prompt, in tokens, whose state is cached; default 4096)\n"
    "            --put-aside on|off (one long conversation waits in data\\runs, in clear text, while an unrelated request or a\n"
    "                          job runs, and is deleted when it goes on and when the server stops; default on)\n"
    "            --put-aside-minutes N (and at the latest N minutes after it was written; default 15, 0 = no limit)\n"
    "            --restore-points N (states of earlier turns kept in RAM, about 32 MB each: a request that changes the last turns\n"
    "                          reads the conversation from there on; 0 to 32, 0 = only that of the last turn; default 4)\n"
    "            --request-log FILE|off (one JSON line per request, default data\\logs\\requests.jsonl; off = none)\n"
    "            --log-content (the request log also keeps the messages and answers; default: sizes and timings only)\n"
    "            --tools on|off (the server's tools; default on, every tool still needs to be enabled in data\\tools.json)\n"
    "            --record on|off (keeps every run with tools in data\\runs, in clear text, for exact replays and forks; default on)\n"
    "            --record-gb N (disk quota of the recorded runs, the oldest go first; default 2)\n"
    "            --mcp on|off (connect to the MCP servers of data\\mcp.json; default off)\n"
    "            --game-mode off|auto (auto: while a full-screen game runs, the expert slab in VRAM shrinks to --game-vram-gb\n"
    "                          and grows back 30 s after it ends; same tokens, slower; default off)  --game-vram-gb N (default 2)\n"
    "            POST /api/admin/vram {\"mode\":\"reduced\",\"vram_gb\":N} (or mode normal / freed) switches it by hand\n"
    "            (test: nc run --vram-test \"N:MODE[:GB],...\" switches after generated token N; MODE normal|reduced|freed|regrow)\n"
    "  nc score  --ids-file FILE --out S.npz --kv fp32|fp8 --iq fp32|fp8 [--full-pos FILE] [--topk K (64)]\n"
    "            teacher-forced scoring written as an NPZ archive: row i = after ids[i], target ids[i+1]; float64 summaries\n"
    "            (logprob_target, entropy, logsumexp, min_logprob), top-K ids and logits, fp32 full rows (full_logits) at\n"
    "            the --full-pos positions (text file)\n"
    "  nc bench  [--tokens N] [--prompt TEXT | --prompt-file FILE | --ids a,b,c | --ids-file FILE] [--system TEXT] [--effort E] [--repeat R]\n"
    "            [--logits] [--replay] [--time-attn]\n"
    "            fixed prompt, greedy, statistics only (R passes over the same sequence: later passes find a warm cache)\n"
    "            --logits: download the logits at every prompt token too (every step costs what a generation step costs)\n"
    "            --replay: pass 1 records the expert results, the later passes replay them with a CPU expert time of ~0:\n"
    "                      the time per token of those passes is the engine's own floor (implies --repeat >= 2 and --rebalance 0)\n"
    "            --time-attn: synchronise around every attention mixer and report its GPU time per token (measurement only)\n"
    "  nc abbench --configs \"A: OPTIONS; B: OPTIONS[; ...]\" (--convs \"NAME|PROMPT_FILE|SEED|EFFORT[;...]\" | --prompt-file F --seed S\n"
    "            [--effort E]) [--max-tokens N (500)] [--order ABBA] [--rounds R (1)] [--warm-tokens N (64)] [--lead-tokens N (= --max-tokens)]\n"
    "            [--max-foreign X (3)]   (a PROMPT_FILE that ends in .ids holds token ids, given to the model as they are)\n"
    "            paired timing of option sets on ONE loaded engine: the model is loaded once; the tier state (placement, slot\n"
    "            contents, usage statistics, heat, the provider's counters) is snapshotted after the warm-up and restored before\n"
    "            every run, so that each run replays the same conversation (prompt, seed, sampler as for run) from the same\n"
    "            state; the letters of --order name the configurations (A = the first), the pattern runs once per round and\n"
    "            conversation, after one discarded run of --warm-tokens tokens per configuration and one discarded lead-in run\n"
    "            of --lead-tokens tokens (the first measured run's conversation and configuration; without it the first measured\n"
    "            run of a process is slower than its repetitions, which biases the comparison; 0 = none). Per run: tokens/s, ms per\n"
    "            generated token, SSD misses, read time per miss, generated-ids hash, CPU seconds of other processes (runs above\n"
    "            --max-foreign seconds, DPC / interrupts and the System process excluded, are DISTURBED and left out); then the\n"
    "            medians with min-max per configuration and the paired difference to A. A configuration may set only options\n"
    "            that can change on a loaded engine: --sched --fuse --flush on|off --early-flush --gap-probe --bell --bell-limit-us\n"
    "            --bell-submit --bell-blocks --early-cpu --gpu-sample\n"
    "            --lookahead P (0 = paused) --lookahead-min --rebalance --rebalance-starved --starved-loads --rebalance-every\n"
    "            --refill --promote-ratio --promote-margin --demote --threads --thread-placement. Everything else is fixed for\n"
    "            the process (the arena --ram-gb, --vram-gb, the expert files, --pack12, --fuse-db, --kv / --iq, --rank-sum,\n"
    "            --half-life, --usage): compare those with one process per run. abbench never writes the usage file.\n"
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
    "  nc topics --rlogs FILE[,FILE...] --out FILE     makes a library of routings (--topics) from recorded routing: one byte per\n"
    "            expert and file, its uses per token; no text. The first token of every file (the warm-up of nc run) is left out\n"
    "            --route-scores FILE (run, abbench): records what tools/route_map/route_map.py makes the map of --warm-guess from: per token\n"
    "            and MoE block the token id, the experts and the router outputs (about 58 kB per token)\n"
    "  nc tokens --prompt TEXT [--system TEXT] [--effort E] [--out ids.txt]     prints the prompt's token ids\n"
    "  nc logits --ids-file FILE --out FILE [--from N]   teacher-forced logits of rows >= N as raw f32 [rows][vocab]\n"
    "  nc config [show] [serve|run|bench] [--config FILE|off] [--profile NAME]\n"
    "            prints every option the command line and the configuration file set for that command (default serve),\n"
    "            with where each value comes from (cli, profile:NAME, file), then the data folders\n"
    "  nc mcp    [--url URL (http://127.0.0.1:8080)] [--api-key K | env NC_API_KEY] [--allow-dir \"A;B\" (the current folder)]\n"
    "            an MCP server on stdin / stdout that forwards to a running nc serve\n"
    "  nc version, nc --version   prints the version and the build's commit\n"
    "  nc help   this text\n"
    "common:     --ckpt DIR (default %NC_CKPT%)  --params FILE (when DIR has no params.json)\n"
    "            --provider tier|direct   tier (default for run / bench / serve / logits / score): experts tiered over VRAM /\n"
    "                                     RAM / SSD, AVX-512 / AVX2 CPU kernel; direct (default for check): simple validation provider\n"
    "            tier options: --vram-gb X (VRAM for experts; default: what the dense model leaves free)  --ram-gb X (RAM arena;\n"
    "                          default: available RAM minus --reserve-gb, 3)  --usage FILE (usage statistics, default usage.bin next to nc.exe)\n"
    "                          --rebalance N (VRAM promotions per token, fixed; 0 = off; default: adaptive, 2 per token and 4 while more\n"
    "                          than 20 experts per token are loaded from the SSD)  --rebalance-starved N --starved-loads X (the adaptive\n"
    "                          rate and its threshold; --rebalance-starved 0 = fixed rate)  --no-lock (do not pin the arena)\n"
    "                          --rebalance-every N (promotions every N tokens, default 1)  --rebalance-sync (synchronous promotions on the\n"
    "                          engine thread, the earlier behaviour; default: prepared on an I/O thread, copied asynchronously)\n"
    "                          --promote-ratio X --promote-margin X (hysteresis: heat(RAM) > X * heat(VRAM) + margin; default 1.5, 10)\n"
    "                          --demote ram|ssd (the displaced VRAM expert: downloaded back into RAM, or dropped; default ssd;\n"
    "                          always kept in RAM while VRAM + RAM hold every expert; not used by --rebalance-sync, which swaps)\n"
    "                          --first-placement id|interleave (without usage history: blocks in ascending order, default, or an even share\n"
    "                          of VRAM / RAM per MoE block; measured slower on this model, src/tier/tier.h)\n"
    "                          --half-life N (tokens; how fast the expert placement follows the conversation, default 50)\n"
    "                          --place-by conv|uses (initial placement: experts used by the most CONVERSATIONS first, from a usage file\n"
    "                          of version 2 holding at least 8 conversations, else by raw uses; default conv)  --save-every N (the\n"
    "                          usage file is also written every N tokens, atomically; default 512, 0 = only at exit; a periodic save\n"
    "                          that fails is reported once and does not stop the generation)\n"
    "                          --refill N (after the slab grew back: free VRAM slots refilled with the hottest experts, at most N\n"
    "                          started per token, default 12; 0 = off; no effect with --rebalance-sync, whose moves fill free slots)\n"
    "                          --expfile auto|v1|off|PATH (SSD reads come from the derived expert-record file, records already in\n"
    "                          the CPU kernel's layout, read straight into the arena: docs/EXPFILE.md; auto = %NC_EXPFILE% if set, else\n"
    "                          data\\experts.ncx beside the directory of nc.exe; a missing, partial, foreign or damaged file is reported\n"
    "                          in one line and the shards are read; v1 = the same without compact records (the engine before them);\n"
    "                          off = the shards only; default auto)\n"
    "                          --expfile2 auto|off|PATH (COMPACT records in the RAM arena, read from data\\experts2.ncx: the same\n"
    "                          results, more experts per GB of arena, shorter reads; auto = %NC_EXPFILE2% if set, else data\\experts2.ncx\n"
    "                          beside the directory of nc.exe, used with 3 or more CPU expert threads (AVX2 kernel: any number) and\n"
    "                          --rank-sum on; a refused file leaves the arena raw; reads that fail at run time fall back to the first\n"
    "                          expert file, then the shards;\n"
    "                          default auto with --expfile auto, else off)  --expfile2-verify (checksum of every compact record read)\n"
    "                          --expfile2-spot N (compact records checked at open, default 6 + 2)  --expfile-verify (checksum of every record read from the\n"
    "                          file; a mismatch: re-read from the shards, file dropped)  --expfile-vram on|off (the start-up fill of the\n"
    "                          VRAM slab reads the file too; default on)  --expfile-spot N (records checked at open, default 6 + 2)\n"
    "                          --miss-split N (a miss alone on the SSD is read from the expert file as N concurrent pieces, 1..16;\n"
    "                          default 16; reads from the shards are never split)  --miss-split-all on|off (also the misses that are\n"
    "                          not alone, when they are read from the compact file; default on)\n"
    "            --lookahead P (routing lookahead: predict the next MoE block's routing at every MoE block and prefetch its top-P\n"
    "                          experts from the SSD; 0 = off; default 6)  --lookahead-depth 1|2 (2: also predict the block after the next;\n"
    "                          default 1)  --lookahead-p2 P (P of the second block ahead, default = P)\n"
    "                          --lookahead-wrap on|off (the last MoE block also predicts the first MoE block of the next token: its\n"
    "                          speculative reads run during the output head; default off)\n"
    "                          --lookahead-skip 0|1 (1: predict from the MoE block after the next one on: one more block of lead for\n"
    "                          the read; default 0)  --lookahead-split on|off (read the router back before the prediction is computed)\n"
    "                          --lookahead-min X (the lookahead pauses while fewer than X experts per token are loaded from the SSD,\n"
    "                          moving average, and resumes above X + 2; default 5; 0 = never pause)\n"
    "                          measurement knobs: --pf-inflight N (speculative reads in flight, default 1)  --pf-queue N (predictions\n"
    "                          queued, default 8)  --pf-yield (speculative reads only while no real miss is being read)\n"
    "                          --pf-no-offload (issue speculative reads on the engine thread)  --pf-no-arm (with --pf-yield)\n"
    "                          --pf-prio normal|low (low: speculative reads go through file handles with the low I/O priority hint,\n"
    "                          so the demand reads of a step pass them in the storage queue; default normal)\n"
    "                          --miss-io ring|port (reads of routed experts from the compact file: a Windows 11 I/O ring, or\n"
    "                          the completion port; default port)  --promote-stream on|off (promotions into the VRAM are\n"
    "                          copied on a stream of their own)  --promote-tail on|off (promotions are prepared and issued during the\n"
    "                          output head instead of at the end of the token)  --read-back N (after them, up to N of the experts that\n"
    "                          promotions threw out of the VRAM are read back into the RAM; 0 = never; default 2)\n"
    "                          --mix0-cache N (the large product of the first block, kept for the last N distinct tokens, 74 kB of RAM\n"
    "                          each; same values; default 1024, 0 = computed every time)\n"
    "                          --emb-cache N (embedding rows of the N first token ids, and of up to 5120 others once used, stay in\n"
    "                          RAM; the arena is smaller by what more than 5120 take; default 32768, 0: every token reads its\n"
    "                          row from the file)\n"
    "                          --evict-by heat|use (the RAM resident that leaves for a new expert: the one with the lowest heat, usage\n"
    "                          file included, or the one this conversation used least)\n"
    "                          --topics auto|off|PATH (library of past expert routings made by nc topics: the experts that similar\n"
    "                          texts used stay in RAM; auto, the default = experts-topics.bin beside nc.exe, else in assets\\ or data\\\n"
    "                          beside the directory of nc.exe, when it exists; without effect after a prompt of 1,024 tokens or more)\n"
    "                          --renew-prior on|off (without a library: every conversation starts from the placement of the start)\n"
    "                          --host-trim, --pool-tail (also auto), --warm, --l2-entry on|off (time only, for comparisons: engine-thread\n"
    "                          work, end of a CPU expert call, L2 prefetch in the GPU mat-vecs)\n"
    "                          --ram-classes N (slots of N sizes, 1..16, in a compact RAM arena: a few more records in the same\n"
    "                          bytes; the sizes follow the usage file, without one there is a single size; default 16)\n"
    "                          --warm-guess N (0..10: the N experts that the next block will most likely use, guessed on the\n"
    "                          processor, are read from the RAM into the L3 cache ahead of time; twice as many in a step of two\n"
    "                          tokens; default 6, 0 = off; needs --warm on)\n"
    "                          --route-map auto|off|PATH (the map of that guess, 23 MB of RAM; auto = experts-guess.bin beside\n"
    "                          nc.exe, else in assets\\ or data\\ beside the directory of nc.exe, when it exists)\n"
    "            GPU chain (time only, same values): --gpu-ahead N (0..31, sum of: 1 the doorbell gate reads the next weights into the\n"
    "                          GPU's L2 while it waits, 2 the residual behind the experts, 4 the router readback, 8 the GDP step,\n"
    "                          16 the residual behind the mixer; default 21, 0 off)  --gpu-ahead-mix-mb X (MB of the mixer\n"
    "                          matrix, default 24)  --gpu-ahead-min-cpu N (1 only for blocks with a demand read or N experts on the\n"
    "                          CPU, default 6)  --gpu-reader MB (0..40: MB of the next mixer matrix read into the L2 by a kernel\n"
    "                          beside the others, in place of 1 and 4 of --gpu-ahead; needs --graphs on; default 24, 0 = off)\n"
    "                          --ffn-cols on|off (dense and shared feed-forwards in two launches, the second reads a needed column\n"
    "                          once for all rows; default on)  --ffn1-w2pre on|off (with --ffn-cols off; default off)  --expert-geo auto|r1,ru1,r2,ru2,pipe,w2pre (thread\n"
    "                          geometry of the GPU experts, default 32,4,4,4,0,0)  --slab-cols on|off (the second matrix of the\n"
    "                          experts in VRAM by columns, only those of non-zero activations read; default on)\n"
    "                          --mix11 on|off (the mixer matrices at 11.35 bits per weight instead of 12.25, lossless; needs\n"
    "                          --pack12 on; default on; off with --lookup 2 or 3)\n"
    "                          --expert-tail on|single|gdp|off (the GPU experts are queued with the mixer of their block and run beside its\n"
    "                          end; single: not in steps of two tokens; gdp: only in blocks without attention; default on)\n"
    "                          --graphs on|off (the kernels of a block are submitted as one CUDA graph; default on)\n"
    "                          --chain-gates on|off (steps of one token: the kernels of the next blocks are queued before their routing\n"
    "                          is known, a few blocks per graph; needs --graphs, --bell and --expert-tail; default on)\n"
    "                          --late-lookahead on|off (beside the shared expert the GPU predicts the experts of the next block, and\n"
    "                          idle CPU threads read those in RAM into the L3; 22 MB of VRAM. --lookahead then runs only after a\n"
    "                          prompt of 1,024 tokens or more; default on)\n"
    "                          --inject-gate N, --inject-mix N (measurement: N empty kernels behind the gate / behind the mixer)\n"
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
    "                          --vram-floor-mb auto|N (the expert slab follows the memory physically free on the card, as NVML reports it, and keeps N MB\n"
    "                          of it free for other programs, at least 512; slots go back while the engine runs when less is free; 0 = off: only\n"
    "                          --vram-reserve-mb counts; default auto: 512, or the reserve when larger, with a --vram-reserve-mb below 1024, else off)\n"
    "            --pack12 on|off (12-bit lossless packing of the large BF16 matrices in VRAM, src/gpu/linear.h; default on for\n"
    "                          run / bench / serve, off for check / logits; the environment variable NC_PACK12=0|1 overrides the default)\n"
    "            --sched old|d (MoE block schedule, default d: the mixer and the shared expert are queued before the router\n"
    "                          readback, z_cpu and the embedding are read from host-mapped memory; old = the earlier order)\n"
    "            --fuse on|off (fused small kernels, default on)  --fuse-db on|off (one mat-vec for wqkvg|wdb, default on; with\n"
    "                          --pack12 on it moves the logits in their last bits and can change the generated ids)\n"
    "            --lookup N (0 to 3, default 0 = off: N tokens that followed an earlier occurrence of the last --lookup-min tokens,\n"
    "                          default 6, are computed in the same pass and kept when the sampler draws them: same tokens;\n"
    "                          nc run and nc abbench only; the draft head is not used then)\n"
    "            --gpu-sample on|off (run / bench: the sampler's candidates are selected on the GPU, default on; the whole\n"
    "                          logits row is downloaded only when they do not fit, with min_p = 0 or with bench --logits)\n"
    "            --rank-sum on|off (default on: every routed expert is evaluated UNWEIGHTED in the canonical arithmetic of\n"
    "                          src/cpu/canon.h on whichever tier holds it, and z = sum w_k y_k is formed once in the router's order:\n"
    "                          results independent of placement / SSD completion order; off = the earlier z_gpu + z_cpu)\n"
    "            --early-flush on|off (submit a MoE block's routed sum, up projection and FFN write to the GPU as soon as the\n"
    "                          CPU experts' rows are written, not with the next block's router; same kernels, same order: identical\n"
    "                          results; default off)  --gap-probe on|off (measurement: GPU idle time around those kernels, timing\n"
    "                          events, printed with the time breakdown; default off)\n"
    "            --bell on|off (doorbell with queue-ahead: in a MoE block with CPU work the kernels up to the next MoE block's\n"
    "                          shared expert are submitted before the CPU experts finish, behind a GPU gate the host releases with\n"
    "                          one store; same kernels, same order: identical results; default on)  --bell-limit-us N (longest\n"
    "                          wait of one gate on the GPU, then the kernels behind it do nothing and are queued again; default\n"
    "                          4000)  --bell-sleep-ns N (GPU sleep between two polls, default 0)  --bell-submit one|two (the GPU\n"
    "                          experts and the gated kernels in one submission, or two; default one)  --bell-blocks all|nomiss|miss\n"
    "                          (measurement: which MoE blocks with CPU work take the doorbell, by demand reads; default all)\n"
    "            --early-cpu on|off (tier provider, schedule D: the CPU experts' helpers start on a MoE block's RAM residents\n"
    "                          right after the routing, before the GPU experts are queued; identical results; default on)\n"
    "            --head2 on|off (two-pass certified output head with --pack12 on: the head stored as two complementary planes,\n"
    "                          a coarse pass over the 8-bit plane with a proven error bound selects every row the sampler can keep,\n"
    "                          only those are re-scored exactly: same tokens, same logits for the rows it returns; every command that\n"
    "                          needs the whole row runs the full pass; default on)  --head2-verify (check every two-pass step\n"
    "                          against the full pass: re-scored logits bit for bit, selection, sampled token; slower)\n"
    "            --draft-head on|off (with --head2 on: a 1-bit copy of the head proposes each token, the certified head runs once\n"
    "                          for four tokens, mostly while the engine waits for the SSD, and corrects a wrong proposal before\n"
    "                          the token is shown: same tokens; takes about 165 MB of VRAM; text appears in groups of up to four\n"
    "                          tokens; default on)  --draft-fault MODE[:N] (tests: disturbs every N-th proposal)\n"
    "            --mtp-spec off|on|probe (experimental: the checkpoint's MTP block guesses the token after the next one; on: a sure\n"
    "                          enough guess runs together with the next token, same tokens; probe, nc run only: guesses are only\n"
    "                          counted; default off)  --mtp-experts N (experts of that block kept in VRAM; default 256)\n"
    "                          --mtp-bits 2|4 (bits per weight of these experts: 1.8 or 3.3 MB each; default 2)\n"
    "                          --mtp-window N (tokens it remembers; default 32768)  --mtp-gate X (confidence needed, 0..1; default 0.5)\n"
    "                          --mtp-policy auto|always (auto: only while the guesses save time, by the times and the hits of the\n"
    "                          text so far; default auto)  --mtp-ahead on|off (a guess is queued behind the output head of the\n"
    "                          step before; default on)  --mtp-fault N (tests: every guess runs, every N-th one is a wrong token)\n"
    "            --ffn1 on|off (dense FFNs and shared experts in ONE launch each, their second matrix stored by columns and the\n"
    "                          columns of hidden units that are exactly +0 not read: bit-identical results; default on)\n"
    "            --no-flush (do not flush the driver queue before CPU work: measurement only)  --quiet (no load log)\n"
    "            --kernel-cache auto|driver|DIR (where the driver keeps the engine's compiled kernels; auto: kernel-cache next to\n"
    "                          nc.exe, else ChonkStream\\kernel-cache in the user's local application data folder; driver: the\n"
    "                          driver's folder shared by every CUDA program, where other programs can evict them; default auto,\n"
    "                          or %NC_KERNEL_CACHE%; a CUDA_CACHE_PATH set in the environment is left as it is)\n"
    "            prompt ingestion: --ingest auto|pass|steps (run / chat turns / bench / serve: auto = a prompt whose part\n"
    "                          before its last token has at least --ingest-min tokens (default 150) goes through the layer-major\n"
    "                          pass of src/prefill, shorter ones through token steps; pass = always; steps = never; logits: steps\n"
    "                          unless given, then the rows before --from go through the pass)  --ingest-segment N (tokens per\n"
    "                          segment, 0 = one segment up to --ingest-seg-max, default 65536, else equal segments)\n"
    "                          --gemm-order seq|mv (accumulation order of the pass's dense products; mv = the token engine's\n"
    "                          mat-vec order: far closer to token steps, +6 % at 4K, +30 % at 16K; default mv)  --ingest-sets 1|2 (expert bank slot sets, default 1)\n"
    "                          --ingest-source tiers|vram|ssd (where the pass takes the experts: slab in place + RAM arena converted\n"
    "                          + SSD, default tiers; vram: slab + SSD; ssd: every expert from the SSD)  --ingest-threads N (RAM\n"
    "                          records converted in parallel, default 3)  --ingest-verbose (one line per segment and block)\n"
    "                          --ingest-park auto|off|all (very long contexts: attention caches that leave no room for large segments wait\n"
    "                          in RAM during the pass and take turns on the GPU; same results; default auto; all = every cache, for tests)\n"
    "                          --ingest-long-reserve-mb N (VRAM kept free during the pass when the wanted segment does not fit with\n"
    "                          --vram-reserve-mb; at least 256; 0 = off, the default)\n"
    "                          --ingest-keep-gb X (GB of RAM that must stay available while the pass runs, at least 0.5,\n"
    "                          default 1.5; with less, the prompt is fed by token steps, much slower, and a warning names the remedy)\n"
    "                          --ingest-budget graded|fixed (graded: when the RAM available does not leave --ingest-keep-gb next to the\n"
    "                          pass's SSD reader of 16 reads in flight x 48 buffers x 4 records, the smaller readers 16x32x4, 8x12x4 and\n"
    "                          4x8x2 are tried before the prompt is fed by token steps; fixed: the default reader or none; default\n"
    "                          graded; --ingest-io INFLIGHT,BUFFERS,RECORDS[,RAM BUFFERS] fixes the reader)\n"
    "                          --ingest-ahead SHARE[,FIRST[,RAM[,N[,ROUTER]]]] (measurement: experts read before the routing of their block: all of\n"
    "                          the next block's when a block needed at least SHARE of its own, of the first block from FIRST tokens on;\n"
    "                          else, from RAM tokens on, those in RAM and the N most used on the SSD; below ROUTER\n"
    "                          tokens the next block's router runs early and orders them; default 0.6,8192,150,24,8192)\n"
    "                          --ingest-heat legacy|exact|mix (how the prompt's routing counts in the expert placement used after the\n"
    "                          pass: legacy = two counted blocks, exact = the decay of token steps applied to every prompt token, mix =\n"
    "                          exact blended with the prompt's flat counts by --ingest-heat-alpha X in [0, 1], default 0.75; the\n"
    "                          generated tokens do not depend on it; auto = mix after prompts of at least --ingest-heat-tokens N\n"
    "                          tokens (default 16384; 0 when the RAM arena is below 19 GiB), legacy after shorter ones;\n"
    "                          default auto)  --ingest-refill before|after|spread (when the VRAM slots taken by the pass are filled\n"
    "                          with experts again: before the first token, in one go behind it, or a few per token; default after)\n"
    "                          --ingest-refill-ssd N (at most N of them from the SSD in one go; default -1 = a third of the slots)\n"
    "                          --ingest-vacate ram|drop (the experts of those slots move into the RAM arena before the pass, or are\n"
    "                          left on the SSD; default drop)  --ingest-retain off|N (prompts of at least N tokens: those experts are\n"
    "                          kept in RAM when the pass reads them from the SSD; default 1)  --heat-snapshot FILE (diagnostic: the placement\n"
    "                          and heat before the refill of every pass, overwritten each time)\n"
    "            configuration: --config FILE|off (default nc.toml in the root folder: the folder of nc.exe, or its parent\n"
    "                          when that folder is named build; read when it exists; off = none)  --profile NAME (a [profile.NAME]\n"
    "                          of the file; default: its default-profile, if any). The file sets options by their long names\n"
    "                          without -- (ram-gb = 17), at the top level, in [serve] [run] [bench] or in a profile; the command\n"
    "                          line wins. Unknown keys are errors. See nc config.\n"
    "            --data-dir DIR (the data folder: workspace, sessions, prompt-cache, tools, retrieval, logs, tools.json,\n"
    "                          mcp.json; default data in the root folder; --workspace-dir still sets the workspace)\n"
    "defaults:   --effort high, --max-tokens 512, --temp 1.0, --top-p 1.0, --min-p 0.005, --top-k 0 (off), --tokens 128\n";

// ------------------------------------------------------------------------------------------------ arguments
struct Args {
    std::string cmd;
    bool serving = false;            // open_session for nc serve (cmd is then "run": serve uses the run defaults)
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
    // Every bit of a 64-bit number, with or without a sign, as the API takes a seed (num() is exact up to 2^53 only).
    u64 integer64(const char* k) const {
        const std::string t = str(k);
        const bool minus = !t.empty() && t[0] == '-';
        char* end = nullptr;
        errno = 0;
        const u64 v = minus ? (u64)strtoll(t.c_str(), &end, 10) : strtoull(t.c_str(), &end, 10);
        if (!isdigit((unsigned char)t[minus ? 1 : 0]) || *end || errno == ERANGE) die("option --%s: \"%s\" is not a 64-bit integer", k, t.c_str());
        return v;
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
                                                 "vram-gb", "ram-gb", "usage", "rebalance", "reserve-gb", "route-log", "route-scores", "half-life",
                                                 "kv", "iq", "kv-chunk-mb", "kv-reserve", "headroom-mb", "handover-mb", "slab-chunk",
                                                 "vram-reserve-mb", "vram-floor-mb", "tol-logits", "prompt-file", "ids-file", "from",
                                                 "lookahead", "lookahead-depth", "lookahead-p2", "lookahead-min", "pf-inflight", "pf-queue",
                                                 "pack12", "rebalance-every", "promote-ratio", "promote-margin", "demote", "first-placement",
                                                 "rebalance-starved", "starved-loads", "sched", "fuse", "fuse-db", "gpu-sample",
                                                 "rank-sum", "regrow", "place-by", "refill", "save-every", "kv-reserve-pattern", "rlogs",
                                                 "json", "force-ids", "save-session", "load-session", "save-at", "session-verify",
                                                 "port", "host", "allow-host", "api-key", "queue", "model-name", "full-pos", "topk",
                                                 "expfile", "expfile-vram", "expfile-spot", "miss-split", "miss-split-all", "expfile2", "expfile2-spot",
                                                 "ingest", "ingest-min", "ingest-segment", "ingest-seg-max", "gemm-order", "ingest-sets",
                                                 "ingest-source", "ingest-park", "ingest-long-reserve-mb", "ingest-threads", "ingest-io", "ingest-ahead", "ingest-retain", "ingest-keep-gb",
                                                 "thread-placement", "page", "early-flush", "gap-probe", "head2", "draft-head", "draft-fault", "ffn1", "configs", "order", "convs",
                                                 "bell", "bell-limit-us", "bell-sleep-ns", "bell-fault", "miss-delay-ms", "bell-submit", "bell-blocks",
                                                 "rounds", "warm-tokens", "max-foreign", "lead-tokens", "kernel-cache",
                                                 "early-cpu", "ingest-budget", "ingest-heat", "ingest-heat-alpha", "heat-snapshot", "workspace-dir",
                                                 // 1.2 (every lane; options of features absent from a build are accepted and unused)
                                                 "data-dir", "sessions-gb", "internals-gb", "prompt-cache-gb", "prompt-cache-min", "put-aside", "put-aside-minutes", "restore-points", "request-log",
                                                 "mcp", "tools", "url", "allow-dir", "config", "profile", "game-mode", "game-vram-gb",
                                                 "vram-test", "record", "record-gb",
                                                 // 1.2, speed of the generation
                                                 "ingest-heat-tokens", "ingest-refill", "ingest-refill-ssd", "ingest-vacate", "pf-prio", "lookahead-wrap",
                                                 "lookahead-skip", "lookahead-split", "miss-io", "promote-stream", "promote-tail", "read-back", "ram-classes", "emb-cache", "mix0-cache",
                                                 "evict-by", "host-trim", "pool-tail", "warm", "l2-entry", "gpu-ahead", "gpu-ahead-mix-mb", "gpu-ahead-min-cpu", "inject-gate", "inject-mix", "gpu-reader", "warm-guess", "ffn-cols", "ffn1-w2pre", "expert-geo", "slab-cols", "mix11", "expert-tail", "graphs", "lookup", "lookup-min", "draft-probe",
                                                 "topics", "renew-prior", "after", "route-map", "chain-gates", "late-lookahead",
                                                 // two tokens per step, measurement (docs/DESIGN.md)
                                                 "pair-probe", "pair-wrong", "pair-single",
                                                 // the MTP draft head (docs/DESIGN.md)
                                                 "mtp-spec", "mtp-experts", "mtp-bits", "mtp-window", "mtp-gate", "mtp-sigma", "mtp-policy", "mtp-ahead", "mtp-fault"};
    static const std::set<std::string> flags = {"show-thinking", "head2-verify", "no-follow", "scalar", "quiet", "help", "no-flush", "logits", "replay", "no-lock",
                                                "pf-yield", "pf-no-offload", "pf-no-arm", "no-grow", "time-attn", "explained-ties", "rebalance-sync",
                                                "continue", "allow-remote", "remote-chats", "remote-tools", "remote-mcp", "remote-folders", "remote-jobs", "remote-runs",
                                                "remote-snapshots", "remote-backup", "remote-settings", "quit-on-stdin", "expfile-verify", "ingest-verbose", "expfile2-verify",
                                                "version", "log-content"};
    int argc = 0;
    wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &argc);       // wide argv -> UTF-8
    if (!wargv) die("CommandLineToArgvW failed");
    Args a;
    std::string positional;              // the words after a hook command (hooks::commands(), e.g. nc config show)
    for (int i = 1; i < argc; i++) {
        std::string s = narrow(wargv[i]);
        if (i == 1 && s.rfind("--", 0) != 0) { a.cmd = s; continue; }
        if (s.rfind("--", 0) != 0) {
            if (!a.cmd.empty() && hooks::commands().count(a.cmd)) { positional += (positional.empty() ? "" : "\n") + s; continue; }
            die("unexpected argument \"%s\"\n%s", s.c_str(), USAGE);
        }
        std::string k = s.substr(2);
        if (flags.count(k)) { a.kv[k] = "1"; continue; }
        if (!valued.count(k)) die("unknown option --%s\n%s", k.c_str(), USAGE);
        if (i + 1 >= argc) die("option --%s needs a value", k.c_str());
        a.kv[k] = narrow(wargv[++i]);
    }
    LocalFree(wargv);
    // nc.toml (src/common/config.h): the file's options for the keys the command line did not give. Not read for help,
    // so that a broken file never hides the help text.
    if (!(a.cmd.empty() || a.cmd == "help" || a.has("help") || a.has("version"))) {
        const std::string e = config::apply(a.cmd, a.kv, config::Options{valued, flags});
        if (!e.empty()) die("%s", e.c_str());
    }
    if (!positional.empty()) a.kv["_args"] = positional;
    // --data-dir moves the workspace with it (contract 0.6); --workspace-dir still wins
    if (a.has("data-dir") && !a.has("workspace-dir")) a.kv["workspace-dir"] = a.str("data-dir") + "\\workspace";
    if (a.has("game-mode") && a.str("game-mode") != "off" && a.str("game-mode") != "auto") die("--game-mode must be off or auto");
    if (a.has("game-vram-gb") && !(a.num("game-vram-gb", 0) >= 0)) die("--game-vram-gb must be a number of GB >= 0");
    return a;
}

static FILE* open_path(const std::string& path, const wchar_t* mode) { return _wfopen(widen_path(path).c_str(), mode); }

static std::string ckpt_dir(const Args& a) {
    std::string d = a.str("ckpt");
    if (d.empty()) d = env_utf8("NC_CKPT");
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
// (docs/DESIGN.md Â§2 "Routing lookahead"): P = 4..10 gives +3 % generated tokens/s, P >= 16 gives nothing (the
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
// The least VRAM that --vram-floor-mb may leave physically free: 535 MB of experts beyond the budget of Windows ran beside an
// idle desktop with 0.5 GB physically free; less was not tried.
static const double kVramFloorMinMb = 512.0;
// 12-bit lossless packing of the BF16 matrices for run / bench (every weight verified bit-identical at load, -1.3..-1.4
// ms per token of floor, 1.43 GB of dense VRAM freed = +427 expert slots, +0.7 s start-up: docs/DESIGN.md Â§3 "12-bit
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
static const char* const kDefaultDemote = "ssd";
// initial VRAM / RAM placement by the number of conversations that used an expert (usage file v2) or by raw uses
// (the earlier rule). See docs/DESIGN.md section 2 (placement by conversations) for the paired measurement that chose it.
static const char* const kDefaultPlaceBy = "conv";
// the derived expert-record file data\experts.ncx (docs/EXPFILE.md): "auto" = the project's file found by
// expfile_auto_path() below; "off" = the shards only. See docs/DESIGN.md section 2 (the derived expert file) for the measurements
// that chose these.
static const char* const kDefaultExpfile = "auto";
// Compact records in the RAM arena (data\experts2.ncx, docs/EXPFILE.md section 12; tier.h "COMPACT ARENA"): "auto" = used
// when the file is found and accepted, the CPU runs the fast kernel with at least 3 threads and the rank-order sum is on.
// Same generated tokens as without (exact transformation). Measured: docs/DESIGN.md, "Compact records wired".
static const char* const kDefaultExpfile2 = "auto";
// The start-up fill of the VRAM slab reads the file too: 17 GB arena, 8029 experts, 4.30-4.39 s against 4.31-4.33 s with
// the slab from the shards (equal), 5.43-5.47 s from the shards only.
static const bool kDefaultExpfileVram = true;
// A miss alone on the SSD is read as 12 concurrent pieces: paired series, 1 piece / 4 / 12: 61.22 / 61.79 / 62.14 tokens/s at 17 GB (12 faster than 1 in 8 of 8 pairs, 17.06 -> 16.81 ms per token;
// read of a lone miss 0.83 -> 0.76 ms), 35.18 -> 35.62 tokens/s at 6 GB (6 of 6 pairs). Same tokens (it changes no byte).
// Only reads of the expert FILE are split. Splitting shard reads too was measured slower: a run without the file
// (--expfile off, no file, a refused or dropped file) fell to 44.8 tokens/s against 55.8 without splitting (a lone miss
// in 12 pieces from a shard: 2.2 ms instead of 0.84 ms). docs/DESIGN.md section 2 (the derived expert file).
// 16 pieces, and the misses of the compact file that are not alone split too (--miss-split-all): a lone miss 0.717 -> 0.696 ms (4,400
// lone misses, two runs of each).
static const int kDefaultMissSplit = 16;
// Placement of the CPU expert threads (ek::Pool, "Thread placement" in src/cpu/expert_kernel.h): the engine thread off
// the first physical core (where it measured slower; the likely reason, the GPU driver's interrupt work on logical CPU
// 0, was not measured) onto the last one, the helpers on the
// cores between, one thread per usable physical core minus one. Paired runs on the development machine (8-core Zen 5,
// 17 GiB arena, four reference conversations): about -0.6 ms per generated token (two paired series: -0.62 and -0.59),
// identical generated ids; a probe build before the change gave -0.7 to -1.1 on single conversations with a
// background load, a 6 GiB arena, the default arena and a process restricted to 6 cores (docs/DESIGN.md, "Thread
// placement"). off = fixed logical CPUs: the engine thread on logical CPU 0, one thread per physical core.
static const bool kDefaultThreadPlacement = true;
// Early submission of a MoE block's post-expert kernels (EngineOptions::early_flush; docs/DESIGN.md, "Early flush"). Off:
// paired measurements on the four reference conversations, one engine (nc abbench) and one process per run alike, found
// it slower: +0.36 / +0.37 ms per generated token at a 17 GiB arena, +0.38 / +0.40 ms at the default arena (8 of 8 pairs
// each), with identical generated tokens.
static const bool kDefaultEarlyFlush = false;
// Two-pass certified output head (EngineOptions::head2; docs/DESIGN.md, "Two-pass certified output head"). On: the same
// generated tokens (proven per step by --head2-verify over 7,600 steps), -0.45 ms per generated token at a 17 GiB arena
// and -0.42 ms at --ram-gb 21 --vram-reserve-mb 256 (paired series, 8 of 8 pairs each), no VRAM taken from the slab.
static const bool kDefaultHead2 = true;
// Draft head (EngineOptions::draft_head, docs/HOW-IT-WORKS.md) for run / bench / serve / abbench: identical tokens, 0.71 ms less per token
// than an engine without it (17 GiB of RAM, the experts it displaces from the VRAM counted; every pair negative).
static const bool kDefaultDraftHead = true;
// Single-launch FFN (EngineOptions::ffn1; docs/DESIGN.md, "Single-launch FFN"). Bit-identical either way; on: -0.11 ms per
// generated token at --ram-gb 17 (8 of 8 pairs; a second series -0.12, 8 of 8) and -0.07 (median) at --ram-gb 21
// --vram-reserve-mb 256 (8 of 8 pairs; a second series -0.06, se 0.014, 14 of 16 pairs); +0.25 s of load time.
static const bool kDefaultFfn1 = true;
// Doorbell with queue-ahead (EngineOptions::bell; docs/DESIGN.md, "Doorbell"). Bit-identical either way. On: -0.30 ms per
// generated token at --ram-gb 21 --vram-reserve-mb 256 (one process per run, 8 of 8 pairs; abbench -0.33, 8 of 8) and
// -0.36 ms at --ram-gb 17 (8 of 8; abbench -0.34, 7 of 7), p99 latency not worse.
static const bool kDefaultBell = true;
static const int kDefaultBellLimitUs = 4000;
// Early start of the CPU experts (EngineOptions::early_cpu; docs/DESIGN.md, "Early start of the CPU experts").
// Bit-identical either way. On: paired A/B runs (nc abbench) show a small gain per generated token with the doorbell on
// (the default), at --ram-gb 21 and at --ram-gb 17, and a larger one with the doorbell off; tail latency is unchanged.
static const bool kDefaultEarlyCpu = true;
// Graded SSD reader of the ingestion pass (IngestOptions::io_graded; docs/DESIGN.md, "Graded ingestion reader"): the
// pass runs with a smaller reader instead of falling back to token steps when RAM is short. Identical tokens.
static const bool kDefaultIngestGraded = true;
// Weighting of the prompt's routing in the placement after an ingestion pass (TierProviderOptions::heat_mode;
// docs/DESIGN.md, "Heat weighting after ingestion"). Placement only: the generated tokens do not depend on it. legacy:
// at --ram-gb 21 --vram-reserve-mb 256 neither exact nor mix 0.75 is a gain on every document (256 tokens generated after
// 4K and 16K prompts of three texts, paired: mix 0.75 -0.35 tok/s on one 4K prompt, -0.02 on average at 4K, +0.26 at
// 16K; exact -0.34 at 4K, -0.44 at 16K); mix 0.75 pays at --ram-gb 17 (+0.57 at 4K, +0.62 at 16K).
// auto applies this rule: mix for prompts of at least kDefaultIngestHeatTokens tokens, legacy below; mix after every
// prompt when the RAM arena is smaller than kIngestHeatSmallArenaGib. It is the default: at --ram-gb 17 the VRAM hits of
// the 256 tokens after a prompt went from 60 to 63 % (16K) and from 50 to 58 % (64K, +2.2 tokens/s on average of 2 pairs).
static const char* const kDefaultIngestHeat = "auto";
static const char* const kDefaultIngestRefill = "after";         // before | after | spread
static const char* const kDefaultIngestVacate = "drop";          // ram | drop
static const double kDefaultIngestHeatAlpha = 0.75;
static const int kDefaultIngestHeatTokens = 16384;
// SSD reads and placement: timing only, the tokens never depend on these. Each was measured with paired runs; only the
// promotion stream and its place in the token were a gain.
static const bool kDefaultLookaheadSplit = false;
static const int  kDefaultLookaheadSkip = 0;
static const bool kDefaultMissRing = false;
static const bool kDefaultPromoteStream = true;      // with promote-tail: about -0.14 ms per token at --ram-gb 17 (all 5 undisturbed pairs)
static const bool kDefaultPromoteTail = true;
static const int  kDefaultReadBack = 2;             // against 0: -0.19 ms per token (all 8 pairs), with --mtp-spec on -0.10 (7 of 8)
static const double kDefaultPromoteMargin = 10.0;    // against 3 (the default until 1.1.0): median -0.36 ms per token at --ram-gb 17 (all 9 undisturbed pairs)
static const int  kDefaultRamClasses = 16;           // against 1 at --ram-gb 20: 139 more records, -0.10 ms per token (8 of 8 pairs)
static const int  kDefaultEmbCache = 32768;          // rows of 6 kB: the shards are read unbuffered, and the read of a row waits behind those of the experts (kDefaultReadBack).
                                                     // Against 5120, the arena smaller by the difference: -0.09 ms per token (5 of 5 prompts, first use of a token in the process)
static const int  kFreeEmbCache = 5120;              // rows beside the RAM arena; what a larger table takes comes off the arena
static const char* const kDefaultEvictBy = "use";
static const char* const kDefaultTopics = "auto";    // TierOptions::topics_path
static const bool kDefaultRenewPrior = false;
// time on the processor and the GPU, same values bit for bit
static const bool kDefaultHostTrim = true;
static const char* const kDefaultPoolTail = "auto";         // on where fast and slow cores (P and E) work together: there the last tasks of a call must not wait for a slow core
static const bool kDefaultWarm = true;               // with --mtp-spec on, --ram-gb 17, paired: -0.26, -0.17, -0.23, 0.00 ms per token (code, French, mathematics, story)
static const bool kDefaultL2Entry = false;
// GPU chain (EngineOptions::gpu_ahead, linear_tune.ffn1_w2pre, gpu::experty_tune): time only, docs/HOW-IT-WORKS.md
static const int kDefaultGpuAhead = 21, kDefaultGpuAheadMixMb = 24, kDefaultGpuAheadMinCpu = 6;
static const bool kDefaultFfn1W2pre = false;
static const bool kDefaultFfnCols = true;              // LinearTune::ffn_cols, EarlyTune::pair_pipe: -0.17 ms per token at --ram-gb 20 (8 of 8 pairs)
static const int  kDefaultGpuReader = 24;              // EngineOptions::gpu_reader_mb: against 0, -0.13 ms per token at --ram-gb 20
static const int  kDefaultWarmGuess = 6;               // EngineOptions::warm_guess: against 0, -0.10 ms per token at --ram-gb 20
static const char* const kDefaultRouteMap = "auto";
static const char* const kDefaultExpertGeo = "32,4,4,4,0,0";
static const int kDefaultMix0Cache = 1024;              // EngineOptions::mix0_cache (76 MB)
static const bool kDefaultSlabCols = true;              // EngineOptions::slab_cols
static const bool kDefaultMix11 = true;                 // EngineOptions::mix11
static const char* const kDefaultExpertTail = "on";     // EngineOptions::expert_tail: -0.25 to -0.30 ms per token (docs/PERFORMANCE.md)
static const bool kDefaultGraphs = true;                // EngineOptions::graphs (docs/PERFORMANCE.md)
static const bool kDefaultChainGates = true;            // EngineOptions::chain_gates
static const bool kDefaultLateLookahead = true;         // EngineOptions::late_lookahead
// off | gdp | single (every mixer, steps of one token) | on (steps of two tokens too), then optionally :LIMIT_US[:FAULT] (tests)
static void expert_tail_arg(const std::string& s, int* bits, int* limit_us, int* fault) {
    const size_t c = s.find(':');
    const std::string v = s.substr(0, c);
    *bits = v == "off" ? 0 : v == "gdp" ? 1 : v == "single" ? 3 : v == "on" ? 7 : -1;
    *limit_us = EngineOptions().expert_tail_limit_us;
    *fault = 0;
    if (*bits < 0 || (c != std::string::npos && sscanf(s.c_str() + c, ":%d:%d", limit_us, fault) < 1) || *limit_us < 1 || *limit_us > 100000 || *fault < 0)
        die("--expert-tail: off, gdp, single or on");
}
// "auto" (by the number of experts) or "r1,ru1,r2,ru2,pipe,w2pre" (gpu::ExpertYTune)
static gpu::ExpertYTune expert_geo(const std::string& s) {
    gpu::ExpertYTune t;
    if (s == "auto") { t.r1 = 0; return t; }
    if (sscanf(s.c_str(), "%d,%d,%d,%d,%d,%d", &t.r1, &t.ru1, &t.r2, &t.ru2, &t.pipe, &t.w2pre) != 6) die("--expert-geo: six numbers r1,ru1,r2,ru2,pipe,w2pre");
    return t;
}
static bool on_off(const Args& a, const char* k, bool def) {
    const std::string v = a.str(k, def ? "on" : "off");
    if (v != "on" && v != "off") die("--%s must be on or off", k);
    return v == "on";
}
// --pool-tail: auto = CpuExperts::hybrid()
static bool pool_tail(const std::string& v, const CpuExperts& cpu) {
    if (v != "auto" && v != "on" && v != "off") die("--pool-tail must be auto, on or off");
    return v == "auto" ? cpu.hybrid() : v == "on";
}
static void set_ffn_cols(bool on) { gpu::linear_tune.ffn_cols = gpu::early_tune.pair_pipe = on; }
static const double kIngestHeatSmallArenaGib = 19.0;

// --expfile auto: the environment variable NC_EXPFILE if it is set (a path, or "off"), else the first file that exists
// of <directory of nc.exe>\..\data\experts.ncx (the project layout: build\nc.exe, data\experts.ncx) and
// <directory of nc.exe>\data\experts.ncx. "" = none found (*looked lists the candidates). Whether the file belongs to the
// checkpoint in use is decided by the tier manager (identity, layout probe, spot check), never by its name or place.
static std::string exe_dir();
// --expfile2 auto: the compact-record file data\experts2.ncx found the same way (NC_EXPFILE2, a path or "off", else
// <directory of nc.exe>\..\data\experts2.ncx, then <directory of nc.exe>\data\experts2.ncx). "" = none found.
static std::string expfile2_auto_path(std::string* looked) {
    const std::string env = env_utf8("NC_EXPFILE2");
    if (!env.empty()) { *looked = "NC_EXPFILE2"; return env == "off" ? std::string() : env; }
    const std::string d = exe_dir();
    const size_t cut = d.find_last_of("\\/");
    const std::string parent = cut == std::string::npos ? std::string(".") : d.substr(0, cut);
    const std::string c1 = parent + "\\data\\experts2.ncx", c2 = d + "\\data\\experts2.ncx";
    *looked = c1 + ", " + c2;
    if (file_exists(c1)) return c1;
    if (file_exists(c2)) return c2;
    return std::string();
}
static std::string expfile_auto_path(std::string* looked) {
    const std::string env = env_utf8("NC_EXPFILE");
    if (!env.empty()) { *looked = "NC_EXPFILE"; return env == "off" ? std::string() : env; }
    const std::string d = exe_dir();
    const size_t cut = d.find_last_of("\\/");
    const std::string parent = cut == std::string::npos ? std::string(".") : d.substr(0, cut);     // no "..": a \\?\ path keeps it literally
    const std::string c1 = parent + "\\data\\experts.ncx", c2 = d + "\\data\\experts.ncx";
    *looked = c1 + ", " + c2;
    if (file_exists(c1)) return c1;
    if (file_exists(c2)) return c2;
    return std::string();
}

static std::string route_map_path(const std::string& v) { return program_file(exe_dir(), v, "experts-guess.bin"); }
static std::string topics_path(const std::string& v) { return program_file(exe_dir(), v, "experts-topics.bin"); }

// run / bench sample from candidates selected on the GPU (Engine::step_cands, Sampler::sample_cands):
// the same token and the same random draw as the host path on the whole row (tests/t_gsamp.cpp), a few KB downloaded
// instead of the vocabulary. --gpu-sample off restores the full download.
static bool g_gpu_sample = true;
// --draft-head: generation through DraftGen (src/model/draftgen.h) wherever the sampler works from candidates. abbench
// switches it per configuration; the engine must have been opened with it.
static bool g_draft_head = false;
static DraftFault g_draft_fault;
static DraftFault parse_draft_fault(const std::string& v) {
    DraftFault f;
    if (sscanf(v.c_str(), "%d:%d", &f.mode, &f.every) < 1 || f.mode < 0 || f.mode > 7 || f.every < 1) die("--draft-fault MODE[:N], MODE 0..7");
    return f;
}
// --mtp-spec on: DraftGen also (or only, with --draft-head off) uses the guesses of the MTP head
static MtpSpec g_mtp;
static MtpPolicy g_mtp_policy;                   // what a step costs is known from one answer to the next
static void parse_mtp(const Args& a, MtpSpec& m) {        // all but --mtp-spec
    m.gate = (f32)a.num("mtp-gate", m.gate);
    m.sigma = (f32)a.num("mtp-sigma", m.sigma);
    m.fault = a.integer("mtp-fault", m.fault);
    const std::string ah = a.str("mtp-ahead", m.ahead ? "on" : "off");
    if (ah != "on" && ah != "off") die("--mtp-ahead must be on or off");
    m.ahead = ah == "on";
    const std::string p = a.str("mtp-policy", m.always ? "always" : "auto");
    if (p != "auto" && p != "always") die("--mtp-policy must be auto or always");
    m.always = p == "always";
    if (!(m.gate >= 0) || !(m.sigma >= 0) || m.fault < 0) die("--mtp-gate, --mtp-sigma and --mtp-fault must be >= 0");
}
static std::unique_ptr<DraftGen> draft_gen(Engine& eng, Sampler& smp, f32 delta, int eos) {
    if (eng.options().head2_verify) return nullptr;
    MtpSpec m = g_mtp;
    m.on = m.on && eng.mtp_ready();
    if (!m.on && !(g_draft_head && eng.draft_ready())) return nullptr;
    return std::unique_ptr<DraftGen>(new DraftGen(eng, smp, delta, eos, g_draft_fault, m, &g_mtp_policy, g_draft_head));
}
// Lookup drafts (--lookup N, off by default): the tokens that followed the last occurrence of the recent suffix (at least
// `min_match` tokens) are proposed and computed in the same pass as the current one (Engine::step_rows, EXACT: same tokens).
struct LookupDrafts {
    int n = 0;                                   // proposed tokens per pass, 0 = off
    int min_match = 6;
    int probe = 0;                               // abbench: 1 / 2 = every pass gets the right / a wrong next token (known from an earlier run)
    const std::vector<int>* known = nullptr;     // ... the generated ids of that run
    u64 passes = 0, proposed = 0, accepted = 0;
};
static LookupDrafts g_lookup;
// the tokens that followed the most recent of the longest matches (up to 16 tokens) of h's suffix, searched in its last 32768 tokens
static void lookup_propose(const std::vector<int>& h, int min_match, int n, std::vector<int>& out) {
    out.clear();
    const int N = (int)h.size();
    if (N < min_match + 1) return;
    int best = min_match - 1, at = -1;
    const int last = h[(size_t)N - 1], lo = std::max(0, N - 32768);
    for (int e = N - 2; e >= lo && best < 16; e--) {
        if (h[(size_t)e] != last) continue;
        int l = 1;
        while (l < 16 && e - l >= 0 && h[(size_t)(e - l)] == h[(size_t)(N - 1 - l)]) l++;
        if (l > best) { best = l; at = e; }
    }
    for (int i = 1; at >= 0 && i <= n && at + i < N; i++) out.push_back(h[(size_t)(at + i)]);
}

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
    void reset_provider_stats() { if (prov) prov->reset_stats(); if (tiers) tiers->reset_stats(); }
    std::string provider_stats() const { return replay ? replay->stats_line() : base ? base->stats_line() : std::string(); }
    // the answer is complete and written: a history that cannot be saved is no reason to fail
    void finish() {
        if (tiers && !tiers->save_usage(false))
            fprintf(stderr, "warning: the usage history was not saved in %s (folder not writable, disk full, or another nc at work): the next start may be slower\n", to.usage_path.c_str());
    }
};

static std::string exe_dir() {
    const std::wstring w = program_dir();
    return narrow(w.c_str(), (int)w.size());
}

// Driver kernel cache (gpu::set_kernel_cache, cuda.h): --kernel-cache auto|driver|DIR, else the environment variable
// NC_KERNEL_CACHE (same values), else auto. auto = <directory of nc.exe>\kernel-cache (next to usage.bin, the engine's
// other per-installation state), or ChonkStream\kernel-cache in the user's local application data folder when that one
// cannot be written; driver = the
// driver's account-wide default folder, which every CUDA program shares and evicts from (the engine before this option).
// A CUDA_CACHE_PATH already set in the environment is always left as it is. The engine's modules take about 100 files and
// 7.5 MB for run / bench with the ingestion pass; the limit leaves room for many engine and driver versions.
static const u64 kKernelCacheMaxBytes = 512ull << 20;
static std::string g_kcache_opt = "auto";      // what was asked (run.json)
static void configure_kernel_cache(const Args& a) {
    if (a.cmd == "serve") opsrt::start_serve();                  // GPU status, keep-awake, sleep / resume, device loss
    std::string v = a.str("kernel-cache");
    if (v.empty()) v = env_utf8("NC_KERNEL_CACHE");
    if (v.empty()) v = "auto";
    g_kcache_opt = v;
    if (v == "driver") return;                                    // nothing configured: the driver's default, unchanged
    std::vector<std::string> cand;
    if (v == "auto") {
        cand.push_back(exe_dir() + "\\kernel-cache");
        wchar_t buf[1024];
        const DWORD n = GetEnvironmentVariableW(L"LOCALAPP" L"DATA", buf, 1024);   // the local application data folder
        if (n > 0 && n < 1024) cand.push_back(narrow(buf, (int)n) + "\\ChonkStream\\kernel-cache");
    } else cand.push_back(full_path(v));
    gpu::set_kernel_cache(cand, kKernelCacheMaxBytes);
}

static GpuRule parse_rule(const std::string& s) {
    if (s == "none" || s == "cpu") return GpuRule::NONE;
    if (s == "even" || s == "mixed") return GpuRule::EVEN;
    if (s == "all" || s == "gpu") return GpuRule::ALL;
    die("unknown GPU rule \"%s\" (none|even|all)", s.c_str());
}

// --vram-floor-mb (gpu/vram.h): 0 = off. auto: only for those who asked for a small reserve; the default leaves 1 GB by the
// budget of Windows, for displays, browsers and games whose needs are not known here.
static double vram_floor_mb(const Args& a, double reserve_mb) {
    if (a.str("vram-floor-mb", "auto") == "auto") return a.has("vram-reserve-mb") && reserve_mb < kDefaultVramReserveMb ? std::max(kVramFloorMinMb, reserve_mb) : 0.0;
    const double v = a.num("vram-floor-mb", 0);
    if (v != 0 && !(v >= kVramFloorMinMb && v <= 1e6)) die("--vram-floor-mb must be auto, 0 (off) or at least %.0f", kVramFloorMinMb);
    return v;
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
    eo.vram_floor = (size_t)(vram_floor_mb(a, reserve_mb) * 1048576.0);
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
        eo.early_flush = onoff("early-flush", kDefaultEarlyFlush);
        eo.head2 = onoff("head2", kDefaultHead2);
        eo.head2_verify = a.has("head2-verify");
        eo.draft_head = g_draft_head = onoff("draft-head", (a.cmd == "run" || a.cmd == "bench") && kDefaultDraftHead);
        g_draft_fault = parse_draft_fault(a.str("draft-fault", "0"));
        // --mtp-spec: off | probe (nc run: a draft before every step, compared with the token that comes, nothing is run ahead) |
        // on (DraftGen: a sure enough draft runs as the second token of the step)
        const std::string mt = a.str("mtp-spec", "off");
        if (mt != "off" && mt != "on" && mt != "probe") die("--mtp-spec must be on, off or probe");
        eo.mtp = mt != "off";
        eo.mtp_experts = a.integer("mtp-experts", eo.mtp_experts);
        eo.mtp_bits = a.integer("mtp-bits", eo.mtp_bits);
        if (eo.mtp_bits != 2 && eo.mtp_bits != 4) die("--mtp-bits must be 2 or 4");
        eo.mtp_window = a.integer("mtp-window", eo.mtp_window);
        if (eo.mtp_experts < 0 || eo.mtp_window < 64) die("--mtp-experts must be >= 0 and --mtp-window >= 64");
        eo.two_rows = a.has("pair-probe") || mt == "on";
        g_mtp.on = mt == "on";
        parse_mtp(a, g_mtp);
        eo.ffn1 = onoff("ffn1", kDefaultFfn1);
        eo.slab_cols = onoff("slab-cols", kDefaultSlabCols);
        eo.mix11 = onoff("mix11", kDefaultMix11);
        expert_tail_arg(a.str("expert-tail", kDefaultExpertTail), &eo.expert_tail, &eo.expert_tail_limit_us, &eo.expert_tail_fault);
        eo.graphs = onoff("graphs", kDefaultGraphs);
        eo.chain_gates = onoff("chain-gates", kDefaultChainGates);
        eo.late_lookahead = onoff("late-lookahead", kDefaultLateLookahead);
        eo.gap_probe = onoff("gap-probe", false);
        eo.bell = onoff("bell", kDefaultBell);
        eo.bell_limit_us = a.integer("bell-limit-us", kDefaultBellLimitUs);
        eo.bell_sleep_ns = a.integer("bell-sleep-ns", 0);
        {
            const std::string v = a.str("bell-submit", "one");
            if (v != "one" && v != "two") die("--bell-submit must be one or two");
            eo.bell_one_submit = v == "one";
            const std::string w = a.str("bell-blocks", "all");
            if (w != "all" && w != "nomiss" && w != "miss") die("--bell-blocks must be all, nomiss or miss");
            eo.bell_blocks = w == "all" ? 0 : w == "nomiss" ? 1 : 2;
        }
        if (a.has("bell-fault")) {
            // fault injection (tests of the gate's fail-safe path): MODE[:MS[:EVERY]], EngineOptions::bell_fault
            const std::string v = a.str("bell-fault");
            int mode = 0, every = 1;
            double ms = 0;
            if (sscanf(v.c_str(), "%d:%lf:%d", &mode, &ms, &every) < 1 || mode < 1 || (mode > 5 && mode < 9) || mode > 12 || ms < 0 || every < 1)
                die("--bell-fault MODE[:MS[:EVERY]]: MODE 1..5 or 9..12, MS >= 0, EVERY >= 1");
            eo.bell_fault = mode;
            eo.bell_fault_ms = ms;
            eo.bell_fault_every = every;
        }
        eo.early_cpu = onoff("early-cpu", kDefaultEarlyCpu);
        g_gpu_sample = onoff("gpu-sample", true);
        eo.rank_sum = onoff("rank-sum", true);
        eo.regrow = onoff("regrow", true);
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
        g_ing.io.host_threads = a.integer("ingest-threads", g_ing.io.host_threads);
        if (g_ing.io.host_threads < 1 || g_ing.io.host_threads > 16) die("--ingest-threads must be in [1, 16]");
        g_ing.io.verbose = a.has("ingest-verbose");
        {
            const std::string pk = a.str("ingest-park", "auto");
            if (pk != "auto" && pk != "off" && pk != "all") die("--ingest-park must be auto, off or all");
            g_ing.io.park = pk == "auto" ? -1 : pk == "all" ? 1 << 20 : 0;        // all (tests): clamped to the number of attention blocks
            const int lr = a.integer("ingest-long-reserve-mb", 0);
            if (lr != 0 && lr < 256) die("--ingest-long-reserve-mb must be 0 (off) or at least 256");
            g_ing.io.long_reserve = (size_t)lr << 20;
        }
        // RAM that must stay available while the pass runs (IngestOptions::host_keep_ram_gb, default 1.5)
        g_ing.io.host_keep_ram_gb = a.num("ingest-keep-gb", g_ing.io.host_keep_ram_gb);
        if (!(g_ing.io.host_keep_ram_gb >= 0.5) || !std::isfinite(g_ing.io.host_keep_ram_gb))
            die("--ingest-keep-gb must be a number of GB >= 0.5 (RAM that must stay available while the ingestion pass runs)");
        if (a.has("ingest-io")) {       // measurement: "inflight,buffers,run_records[,host runs in flight]" of the pass's reader
            if (sscanf(a.str("ingest-io").c_str(), "%d,%d,%d,%d", &g_ing.io.io_inflight, &g_ing.io.io_buffers, &g_ing.io.io_run_records, &g_ing.io.host_inflight) < 3 ||
                g_ing.io.io_inflight < 1 || g_ing.io.io_buffers < 1 || g_ing.io.io_run_records < 1 || g_ing.io.host_inflight < 1)
                die("--ingest-io must be INFLIGHT,BUFFERS,RUN_RECORDS[,HOST_RUNS] (positive integers)");
        }
        if (a.has("ingest-ahead")) {    // measurement: IngestOptions::ahead_*
            if (sscanf(a.str("ingest-ahead").c_str(), "%lf,%d,%d,%d,%d", &g_ing.io.ahead_share, &g_ing.io.ahead_first, &g_ing.io.ahead_ram, &g_ing.io.ahead_hot, &g_ing.io.ahead_router) < 1 ||
                g_ing.io.ahead_router < 0 || !(g_ing.io.ahead_share >= 0) || g_ing.io.ahead_first < 1 || g_ing.io.ahead_ram < 0 || g_ing.io.ahead_hot < 0)
                die("--ingest-ahead must be SHARE[,FIRST_TOKENS[,RAM_TOKENS[,SSD_RECORDS[,ROUTER_TOKENS]]]]");
        }
        {
            const std::string rt = a.str("ingest-retain", "");
            if (rt == "off") g_ing.io.retain_tokens = 0;
            else if (!rt.empty()) g_ing.io.retain_tokens = a.integer("ingest-retain", 0);
            if (g_ing.io.retain_tokens < 0) die("--ingest-retain must be off or a number of tokens >= 0");
        }
        {
            // graded reader (IngestOptions::io_graded): only the default reader steps down; --ingest-io fixes the reader
            const std::string ib = a.str("ingest-budget", kDefaultIngestGraded ? "graded" : "fixed");
            if (ib != "graded" && ib != "fixed") die("--ingest-budget must be graded or fixed");
            g_ing.io.io_graded = ib == "graded" && !a.has("ingest-io");
        }
    }
    eo.fault = a.integer("fault", 0);                 // checker self-test (EngineOptions::fault)
    eo.fault_block = a.integer("fault-block", -1);
    // routing lookahead + prefetch (EngineOptions::lookahead): on by default only where something can be prefetched
    eo.lookahead = a.integer("lookahead", tier && (a.cmd == "run" || a.cmd == "bench") ? kDefaultLookahead : 0);
    eo.lookahead_depth = a.integer("lookahead-depth", 1);
    eo.lookahead2 = a.integer("lookahead-p2", -1);
    {
        const std::string lw = a.str("lookahead-wrap", "off");
        if (lw != "on" && lw != "off") die("--lookahead-wrap must be on or off");
        eo.lookahead_wrap = lw == "on";
        eo.lookahead_split = on_off(a, "lookahead-split", kDefaultLookaheadSplit);
        eo.lookahead_skip = a.integer("lookahead-skip", kDefaultLookaheadSkip);
        eo.emb_cache = a.integer("emb-cache", kDefaultEmbCache);
        eo.mix0_cache = a.integer("mix0-cache", kDefaultMix0Cache);
        if (eo.mix0_cache < 0 || eo.mix0_cache > 65536) die("--mix0-cache must be in [0, 65536]");
        g_lookup.n = a.integer("lookup", 0);
        g_lookup.min_match = a.integer("lookup-min", 6);
        if (g_lookup.n < 0 || g_lookup.n > 3) die("--lookup must be in [0, 3]");
        if (g_lookup.min_match < 1 || g_lookup.min_match > 16) die("--lookup-min must be in [1, 16]");
        if (g_lookup.n && a.cmd != "run") die("--lookup works with nc run and nc abbench");
        // each of the two runs guessed tokens beside the next one, and takes the wrong ones back in its own way
        if (g_lookup.n && (eo.mtp || eo.two_rows)) die("--lookup and --mtp-spec (or --pair-probe) exclude each other: both run guessed tokens beside the next one. Give one of them");
        if (g_lookup.n && a.str("provider", "tier") == "tier") eo.max_rows = 1 + g_lookup.n;
        if (g_lookup.n && !a.has("draft-head")) eo.draft_head = g_draft_head = false;      // generate() uses one of the two: no VRAM for the other
        eo.host_trim = on_off(a, "host-trim", kDefaultHostTrim);
        gpu::linear_tune.p12_l2pre = on_off(a, "l2-entry", kDefaultL2Entry);
        eo.gpu_ahead = a.integer("gpu-ahead", kDefaultGpuAhead);
        eo.gpu_ahead_mix_mb = a.integer("gpu-ahead-mix-mb", kDefaultGpuAheadMixMb);
        eo.gpu_ahead_min_cpu = a.integer("gpu-ahead-min-cpu", kDefaultGpuAheadMinCpu);
        eo.gpu_reader_mb = a.integer("gpu-reader", kDefaultGpuReader);
        eo.warm_guess = a.integer("warm-guess", kDefaultWarmGuess);
        set_ffn_cols(on_off(a, "ffn-cols", kDefaultFfnCols));
        eo.inject_gate = a.integer("inject-gate", 0);
        eo.inject_mix = a.integer("inject-mix", 0);
        gpu::linear_tune.ffn1_w2pre = on_off(a, "ffn1-w2pre", kDefaultFfn1W2pre);
        gpu::experty_tune = expert_geo(a.str("expert-geo", kDefaultExpertGeo));
        if (eo.gpu_ahead < 0 || eo.gpu_ahead > 31) die("--gpu-ahead must be in [0, 31]");
        if (eo.gpu_ahead_mix_mb < 0 || eo.gpu_ahead_mix_mb > 40) die("--gpu-ahead-mix-mb must be in [0, 40]");
        if (eo.gpu_reader_mb < 0 || eo.gpu_reader_mb > 40) die("--gpu-reader must be in [0, 40]");
        if (eo.warm_guess < 0 || eo.warm_guess > 10) die("--warm-guess must be in [0, 10]");
        if (eo.inject_gate < 0 || eo.inject_gate > 8 || eo.inject_mix < 0 || eo.inject_mix > 8) die("--inject-gate / --inject-mix must be in [0, 8]");
        if (eo.emb_cache < 0 || eo.emb_cache > 65536) die("--emb-cache must be in [0, 65536]");
        if (eo.lookahead_skip < 0 || eo.lookahead_skip > 1) die("--lookahead-skip must be 0 or 1");
    }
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
    gpu::init();                     // what Engine's constructor does first; here so that the kernel cache is reported before the load
    if (eo.verbose) fprintf(stderr, "kernel cache: %s\n", gpu::kernel_cache_desc().c_str());
    hooks::set_load("checkpoint", -1);    // the dense weights are read and uploaded, the expert slab allocated
    s.eng.reset(new Engine(s.ck, eo));
    if (g_ing.mode != 2) s.eng->load_pass_kernels(g_ing.io.gemm_order);
    eo.vram_slots = s.eng->slab_slots();
    if (tier && eo.warm_guess > 0 && on_off(a, "warm", kDefaultWarm)) {
        const std::string rm = a.str("route-map", kDefaultRouteMap), f = route_map_path(rm);
        std::string why;
        if (!f.empty() && !s.eng->load_route_map(f, &why)) fprintf(stderr, "warning: the map of --warm-guess %s is not used: %s\n", f.c_str(), why.c_str());
        if (eo.verbose) fprintf(stderr, "guess of the next block's experts: %s\n", s.eng->route_map_ready() ? f.c_str() : rm == "off" ? "off (--route-map off)" : f.empty() ? "off (no map: experts-guess.bin is missing beside nc.exe)" : "off (the map is not used)");
    }
    if (a.has("route-log")) {       // binary trace of the routing: per MoE block evaluation, int32 block then top_k int32 expert ids
        if (a.has("route-scores")) die("--route-log and --route-scores exclude each other");
        FILE* rl = open_path(a.str("route-log"), L"wb");
        if (!rl) die("cannot write %s", a.str("route-log").c_str());
        const int k = c.top_k;
        s.eng->set_route_hook([rl, k](int block, const f32*, int* ids, f32*) {
            fwrite(&block, 4, 1, rl);
            fwrite(ids, 4, (size_t)k, rl);
        });
    }
    if (a.has("route-scores")) {    // for tools/route_map/route_map.py: per MoE block of a one-token step int32 block, int32 token, top_k int32 ids, the router outputs (f32)
        FILE* rl = open_path(a.str("route-scores"), L"wb");
        if (!rl) die("cannot write %s", a.str("route-scores").c_str());
        const int k = c.top_k, ne = c.n_experts;
        const Engine* const e = s.eng.get();
        s.eng->set_route_hook([rl, k, ne, e](int block, const f32* logits, int* ids, f32*) {
            if (!logits) return;    // (a prompt pass keeps no router outputs)
            const int h[2] = {block, e->step_token()};
            if (fwrite(h, 4, 2, rl) != 2 || fwrite(ids, 4, (size_t)k, rl) != (size_t)k || fwrite(logits, 4, (size_t)ne, rl) != (size_t)ne) die("--route-scores: write error (disk full?)");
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
            s.cpu->set_pool_tuning(eo.host_trim, pool_tail(a.str("pool-tail", kDefaultPoolTail), *s.cpu));
            if (eo.verbose && s.cpu->fast())
                fprintf(stderr, "cpu experts (%s): %s\n", s.cpu->kernel_name(), s.cpu->placement().c_str());
        }
        TierOptions to;
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof ms;
        GlobalMemoryStatusEx(&ms);
        const double gib = 1024.0 * 1024.0 * 1024.0;
        const double rest = (double)(n_exp - (size_t)eo.vram_slots) * (double)rec;      // everything that is not in VRAM
        double ram = a.has("ram-gb") ? a.num("ram-gb", 0) * gib : (double)ms.ullAvailPhys - a.num("reserve-gb", 3.0) * gib;
        ram -= (double)std::max(0, std::min(eo.emb_cache, c.vocab) - kFreeEmbCache) * (double)c.dim * 2.0;      // BF16
        ram = std::max(ram, 64.0 * (double)rec);
        to.ram_bytes = (size_t)std::min(rest, ram);
        to.vram_slots = eo.vram_slots;
        to.usage_path = a.str("usage", exe_dir() + "\\usage.bin");
        s.usage_present = file_exists(to.usage_path);
        to.n_moe = 0;                       // trunk experts only (the MTP head is not used)
        to.lock_memory = !a.has("no-lock");
        to.half_life_tokens = a.num("half-life", 50.0);     // measured on real routing traces: 50 tokens halves the misses of 2000
        to.prefetch_inflight = a.integer("pf-inflight", to.prefetch_inflight);
        to.prefetch_queue = a.integer("pf-queue", to.prefetch_queue);
        to.prefetch_yield = a.has("pf-yield");
        to.prefetch_offload = !a.has("pf-no-offload");
        to.prefetch_arm = !a.has("pf-no-arm");
        {
            const std::string pp = a.str("pf-prio", "normal");
            if (pp != "normal" && pp != "low") die("--pf-prio must be normal or low");
            to.prefetch_low_prio = pp == "low";
            const std::string mi = a.str("miss-io", kDefaultMissRing ? "ring" : "port");
            if (mi != "ring" && mi != "port") die("--miss-io must be ring or port");
            to.miss_ring = mi == "ring";
            to.warm = on_off(a, "warm", kDefaultWarm);
            to.promote_stream = on_off(a, "promote-stream", kDefaultPromoteStream);
            to.ram_classes = a.integer("ram-classes", kDefaultRamClasses);
            if (to.ram_classes < 1 || to.ram_classes > 16) die("--ram-classes must be in [1, 16]");
        }
        to.promote_ratio = (f32)a.num("promote-ratio", to.promote_ratio);
        to.promote_margin = (f32)a.num("promote-margin", kDefaultPromoteMargin);
        {
            const std::string dm = a.str("demote", kDefaultDemote);
            if (dm != "ram" && dm != "ssd") die("--demote must be ram or ssd");
            to.demote_keep = dm == "ram";
        }
        {
            // initial placement statistic: conversations that routed the expert (usage file v2), or raw uses
            const std::string pb = a.str("place-by", kDefaultPlaceBy);
            if (pb != "conv" && pb != "uses") die("--place-by must be conv or uses");
            to.place_by_conv = pb == "conv";
            const std::string eb = a.str("evict-by", kDefaultEvictBy);
            if (eb != "heat" && eb != "use") die("--evict-by must be heat or use");
            to.evict_by_use = eb == "use";
            to.topics_path = topics_path(a.str("topics", kDefaultTopics));
            to.renew_prior = on_off(a, "renew-prior", kDefaultRenewPrior);
        }
        {
            const std::string fp = a.str("first-placement", "id");
            if (fp != "id" && fp != "interleave") die("--first-placement must be id or interleave");
            to.interleave = fp == "interleave";
        }
        to.verbose = eo.verbose;
        {
            // the expert-record file: auto (default) | v1 | off | PATH; refusals are reported by the tier manager in one line.
            // v1 = auto for the version-1 file, without compact records (the engine before them, exactly)
            const std::string xs = a.str("expfile", kDefaultExpfile);
            if (xs == "off") to.expfile_path.clear();
            else if (xs == "auto" || xs == "v1") {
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
            to.miss_split_all = on_off(a, "miss-split-all", true);
            to.max_rows = s.eng->options().step_rows();
            to.debug_miss_delay_ms = a.integer("miss-delay-ms", 0);       // fault injection: slower demand reads (tests)
            if (to.miss_split < 1 || to.miss_split > 16) die("--miss-split must be in [1, 16]");
            if (to.expfile_spot < 0 || to.expfile_spot > 1000) die("--expfile-spot must be in [0, 1000]");
            // compact records in the RAM arena (the version-2 file, tier.h "COMPACT ARENA"): --expfile2 auto | off | PATH;
            // default auto with --expfile auto, off with --expfile v1 / off / PATH (their earlier meaning, exactly).
            // auto uses the file only where it was measured to pay (kDefaultExpfile2): the fast CPU kernel, in its AVX-512
            // form with at least 3 expert threads (the compact one is ~10 % slower on one thread; the AVX2 one is ~10 % faster
            // than the raw one on any number, t_compact --bench on a Ryzen 5 5600X) and the rank-order sum (the weighted path
            // evaluates compact records as rows); PATH uses it whenever the tier manager accepts it.
            const std::string x2 = a.str("expfile2", xs == "auto" ? kDefaultExpfile2 : "off");
            std::string why_not;
            if (x2 == "off") to.expfile2_path.clear();
            else if (x2 == "auto") {
                std::string looked;
                to.expfile2_path = expfile2_auto_path(&looked);
                if (to.expfile2_path.empty()) why_not = "none found (" + looked + ")";
                else if (!s.cpu->fast()) why_not = "the CPU experts do not run the fast kernel";
                else if (cpu_use_avx512() && s.cpu->threads() < 3) why_not = strf("%d CPU expert thread(s): the compact kernel is slower than the raw one below 3", s.cpu->threads());
                else if (!eo.rank_sum) why_not = "--rank-sum off";
                if (!why_not.empty()) to.expfile2_path.clear();
            } else to.expfile2_path = x2;
            if (!why_not.empty() && eo.verbose) fprintf(stderr, "tiers: compact records: not used (%s); the RAM arena holds raw records\n", why_not.c_str());
            to.expfile2_verify = a.has("expfile2-verify");
            to.expfile2_spot = a.integer("expfile2-spot", to.expfile2_spot);
            if (to.expfile2_spot < 0 || to.expfile2_spot > 1000) die("--expfile2-spot must be in [0, 1000]");
        }
        if (eo.verbose)
            fprintf(stderr, "tiers: %zu experts of %.2f MB: %d in VRAM (%.2f GB), RAM arena %.2f GB (%zu experts, %.1f GB available), %zu on SSD\n",
                    n_exp, (double)rec / 1e6, eo.vram_slots, (double)eo.vram_slots * (double)rec / 1e9, (double)to.ram_bytes / gib,
                    to.ram_bytes / rec, (double)ms.ullAvailPhys / gib,
                    n_exp - (size_t)eo.vram_slots - std::min(n_exp - (size_t)eo.vram_slots, to.ram_bytes / rec));
        hooks::set_load("experts", -1);   // the VRAM slab and the RAM arena are filled
        s.tiers.reset(new Tiers(s.ck, s.eng->slab(), *s.cpu, to));
        if (eo.verbose && to.topics_path.empty()) fprintf(stderr, "library of routings: off (%s)\n", a.str("topics", kDefaultTopics) == "off" ? "--topics off" : "no file: experts-topics.bin is missing beside nc.exe");
        s.tiers->load_initial();
        hooks::set_load("tiers", -1);
        if (eo.lookahead > 0 && !a.has("lookahead") && (size_t)s.tiers->n_vram_slots() + (size_t)s.tiers->n_ram_slots() >= n_exp) {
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
        tpo.promote_tail = on_off(a, "promote-tail", kDefaultPromoteTail);
        tpo.read_back = a.integer("read-back", kDefaultReadBack);
        if (tpo.read_back < 0 || tpo.read_back > 4) die("--read-back must be in [0, 4]");
        tpo.lookahead_off_loads = la_min;
        tpo.lookahead_on_loads = la_min > 0 ? la_min + 2.0 : 0.0;
        tpo.refill_per_token = a.integer("refill", tpo.refill_per_token);
        tpo.save_every = a.integer("save-every", tpo.save_every);
        tpo.verbose = eo.verbose;
        if (tpo.refill_per_token < 0 || tpo.save_every < 0) die("--refill and --save-every must be >= 0");
        {
            // weighting of the prompt's routing after an ingestion pass (tprov.h TierProviderOptions::heat_mode)
            const std::string hm = a.str("ingest-heat", kDefaultIngestHeat);
            if (hm == "legacy") tpo.heat_mode = IngestHeat::legacy;
            else if (hm == "exact") tpo.heat_mode = IngestHeat::exact;
            else if (hm == "mix") tpo.heat_mode = IngestHeat::mix;
            else if (hm == "auto") tpo.heat_mode = IngestHeat::automatic;
            else die("--ingest-heat must be legacy, exact, mix or auto");
            if (a.has("ingest-heat-alpha") && tpo.heat_mode != IngestHeat::mix && tpo.heat_mode != IngestHeat::automatic)
                die("--ingest-heat-alpha applies to --ingest-heat mix or auto only");
            // auto: mix after prompts of at least N tokens (default 16384), and after every prompt when the RAM arena is
            // below kIngestHeatSmallArenaGib (mix measured positive there at 4K and 16K)
            tpo.heat_auto_tokens = a.integer("ingest-heat-tokens", (double)to.ram_bytes < kIngestHeatSmallArenaGib * gib ? 0 : kDefaultIngestHeatTokens);
            if (tpo.heat_auto_tokens < 0) die("--ingest-heat-tokens must be >= 0");
            tpo.heat_alpha = a.num("ingest-heat-alpha", kDefaultIngestHeatAlpha);
            if (!(tpo.heat_alpha >= 0.0 && tpo.heat_alpha <= 1.0)) die("--ingest-heat-alpha must be in [0, 1]");
            tpo.heat_snapshot = a.str("heat-snapshot", "");
            const std::string rf = a.str("ingest-refill", kDefaultIngestRefill), vc = a.str("ingest-vacate", kDefaultIngestVacate);
            if (rf != "before" && rf != "after" && rf != "spread") die("--ingest-refill must be before, after or spread");
            if (vc != "ram" && vc != "drop") die("--ingest-vacate must be ram or drop");
            tpo.ingest_refill = rf == "before" ? IngestRefill::before : rf == "after" ? IngestRefill::after : IngestRefill::spread;
            tpo.ingest_vacate_drop = vc == "drop";
            tpo.ingest_refill_ssd = a.integer("ingest-refill-ssd", tpo.ingest_refill_ssd);
        }
        s.tprov.reset(new TierProvider(*s.tiers, tpo));
        s.base = s.tprov.get();
        s.eng->set_provider(s.base);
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
        // game mode (src/tier/vmode.h): the server's engine thread calls the slot between jobs
        if (a.serving && s.eng->slab()) {
            hooks::vram_ctl() = [sp](const std::string& mode, double gb) { return vmode::set_vram_mode(*sp->eng, sp->tiers.get(), mode, gb); };
            vmode::attach(*s.eng, s.tiers.get(), a.str("game-mode", "off") == "auto", a.num("game-vram-gb", 2.0));
        } else if (a.serving) {
            hooks::vram_ctl() = [](const std::string&, double) {
                return std::string("there is nothing to give back: this server holds no experts in graphics memory (--vram-gb 0, --gpu-experts 0, or too little was free at its start)");
            };
            if (a.str("game-mode", "off") == "auto") fprintf(stderr, "warning: --game-mode auto has no effect: no experts are held in graphics memory\n");
        }
        hooks::set_load("kernels", -1);
        return;
    }
    if (a.serving && a.str("game-mode", "off") == "auto")
        fprintf(stderr, "warning: --game-mode auto needs the tier provider (--provider tier); game mode is off\n");
    hooks::set_load("kernels", -1);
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
    if (cands && g_draft_head) s.eng->draft_warm();
    s.eng->pair_warm();
    s.eng->mtp_warm();
    if (g_mtp.on) {
        std::string why = s.eng->mtp_status();
        if (!s.eng->mtp_ready() || !s.eng->pair_ready(&why)) { fprintf(stderr, "warning: --mtp-spec on: generation without it: %s\n", why.c_str()); g_mtp.on = false; }
    }
    // the warm-up token is not a conversation of the user's: without this every start of run / bench counted
    // one more "conversation" of the 280 experts the BOS token routes in the usage file (--place-by conv, conv_min)
    if (s.tiers) s.tiers->conversation_abort();
    s.eng->reset();
    s.eng->ensure_free();          // the compiled kernels took some VRAM too
    s.eng->reset_stats();
    s.reset_provider_stats();
    s.slab_start = s.eng->slab_slots();
    s.eng->finish_pass_kernels();
    if (s.eng->options().verbose) fprintf(stderr, "warm-up token (kernel compilation): %.2f s; %.2f GB VRAM free\n", t.sec(), (double)gpu::mem_free() / 1e9);
}

// ------------------------------------------------------------------------------------------------ generation
struct GenStats {
    int n_prompt = 0, n_gen = 0;
    double t_prefill = 0, t_gen = 0;
    bool eos = false, ctx_full = false;
    std::string no_vram;             // not empty: it ended because the context found no VRAM (why)
    // the layer-major pass over the prompt (all tokens but the last), when the policy chose it
    bool ing_tried = false;
    IngestStats ing;
};

// Per generated token (means hide the bursts): wall time between two consecutive sampled tokens (one engine
// step + one sample) and the SSD misses / loads of that engine step (Tiers::Stats::misses; loads = misses + speculative
// reads the step took over while in flight).
struct TokLog {
    std::vector<double> ms;
    std::vector<double> misses, loads;
    // per token as well (p99 attribution, abbench): promotions issued, VRAM fills uploaded, ms waited for reads, ms in
    // promote_async, speculative reads completed
    std::vector<double> promos, fills, wait, promo_ms, pf;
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

// --pair-probe (measurement, docs/DESIGN.md): the second token of every two-token step is read from a file of token ids (the
// output of an earlier run: always right), except every `wrong`-th one, which is another id. Every `single`-th step takes one
// token, for comparison in the same run. The tokens handed out are the sampler's, as without it.
// With --mtp-spec probe there is one token per step: the MTP head's guess is only compared with the token that comes.
struct PairProbe {
    std::vector<int> ids;
    bool mtp = false;
    f32 gate = 0.5f, sigma = 2.0f;
    struct Guess { int tok, best; f32 conf; int next; };       // best: the head's most likely token; next: what came
    std::vector<Guess> guess;
    int wrong = 0, single = 0;
    // kind 0: one token, 1: two, kept, 2: two, taken back. sure: --mtp-spec probe: bit 0: the guess of the next token reaches
    // the gate, bit 1: this token was itself such a guess, and right
    struct Rec { int kind; double ms, keep_ms, misses; int sure = 0; };
    std::vector<Rec> rec;
    u64 n = 0, n_wrong = 0;
    int tok = -1;                                                // the undecided second token
    bool guess_open = false;                                     // the last guess waits for its token
};
static void print_pair_probe(const PairProbe& p) {
    const char* const names[3] = {"one token", "two tokens, second kept", "two tokens, second taken back"};
    for (int k = 0; k < 3; k++) {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, keep = 0;
        std::vector<double> z;                                    // steps without a miss
        for (const PairProbe::Rec& r : p.rec) {
            if (r.kind != k) continue;
            n++; sx += r.misses; sy += r.ms; sxx += r.misses * r.misses; sxy += r.misses * r.ms; keep += r.keep_ms;
            if (r.misses == 0) z.push_back(r.ms);
        }
        if (n < 2) continue;
        const double d = n * sxx - sx * sx, b = d > 0 ? (n * sxy - sx * sy) / d : 0.0, a0 = (sy - b * sx) / n;
        std::sort(z.begin(), z.end());
        printf("pair probe: %-30s %4.0f steps, %7.3f ms (head of the second token: %.3f ms more), %.2f misses; line fit %.3f ms + %.3f ms per miss; "
               "%zu steps without a miss, median %.3f ms\n", names[k], n, sy / n, keep / n, sx / n, a0, b, z.size(), z.empty() ? 0.0 : z[z.size() / 2]);
    }
}

static void print_mtp(const PairProbe& p, const EngineStats& s) {
    // what the steps cost that a two-token step replaces: those whose next token is a sure guess, and those of such a token
    for (int k = 0; k < 4; k++) {
        double n = 0, ms = 0, mi = 0;
        for (const PairProbe::Rec& r : p.rec) if (r.sure == k) { n++; ms += r.ms; mi += r.misses; }
        if (n > 0) printf("mtp: steps %s, %s: %.0f, %.2f ms, %.2f misses\n", k & 2 ? "of a token guessed right" : "of another token        ", k & 1 ? "next guess sure  " : "next guess unsure", n, ms / n, mi / n);
    }
    // at every token the head's proposal against the token that came
    double n = 0, best = 0, same = 0, bn[6] = {}, ba[6] = {}, dn = 0, da = 0;
    for (const PairProbe::Guess& g : p.guess) {
        if (g.next < 0) continue;
        n++;
        best += g.best == g.next;
        same += g.tok == g.next;
        const int b = std::min(5, (int)(g.conf * 5.0f));
        bn[b]++;
        ba[b] += g.tok == g.next;
        if (g.conf >= p.gate) { dn++; da += g.tok == g.next; }
    }
    if (n < 1) { printf("mtp: no draft\n"); return; }
    printf("mtp: %.0f positions: most likely token right %.3f, proposal right %.3f; confidence >= %.2f: %.3f of them, right %.3f; %.0f us per draft; %llu without a draft\n", n, best / n,
           same / n, (double)p.gate, dn / n, dn > 0 ? da / dn : 0.0, 1e6 * s.mtp.sec / std::max<u64>(1, s.mtp.drafts), (unsigned long long)s.mtp.none);
    printf("mtp: by confidence (share of the positions / right):");
    for (int b = 0; b < 6; b++) printf(" %s %.2f/%.2f", b == 5 ? "all" : strf("%.1f+", b / 5.0).c_str(), bn[b] / n, bn[b] > 0 ? ba[b] / bn[b] : 0.0);
    printf("\n");
}

// Has the next step, with what is drafted ahead of it, room in the attention caches? false = other programs hold the VRAM: the
// answer ends here. `close` ends passes that are still open: no expert can move out of the VRAM before (never the tokens).
template <class F>
static bool room_ahead(Engine& eng, DraftGen* dg, std::string* why, F&& close) {
    const int n = dg ? 10 : 4;                   // two windows of four and a pair; the rows of a lookup pass
    if (eng.can_hold(eng.pos() + n, why)) return true;
    if (dg) dg->settle();
    close();
    if (!eng.can_hold(eng.pos() + n, why)) return false;
    why->clear();
    return true;
}

// optional controls and probes of generate()
struct GenCtl {
    PairProbe* pair = nullptr;                   // --pair-probe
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
    std::function<void()> settle;                // set by generate(): call it in after_token before reading the engine's state
    double ttft = -1;                            // seconds from c0 to the first sampled token
};

// Feeds `feed` (not empty), then samples up to max_new tokens. on_token is called for every sampled token; the last
// sampled token is NOT fed to the engine (the caller keeps it in `unfed` to continue the conversation).
// max_new <= 0 (prefill only): the last prompt position's logits are computed and downloaded, then generate returns.
template <class F>
static GenStats generate(Engine& eng, Sampler& smp, const std::vector<int>& feed, int max_new, int eos, int* unfed, F&& on_token,
                         bool all_logits = false, TokLog* tl = nullptr, GenCtl* ctl = nullptr) {
    GenStats g;
    GenCtl ctl_local;
    GenCtl& C = ctl ? *ctl : ctl_local;
    const int vocab = eng.cfg().vocab;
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
    // lookup drafts (or abbench's forced ones): `dr` = the proposed tokens of the open pass, `di` of them confirmed
    LookupDrafts& LK = g_lookup;
    bool rows = gs && (LK.n > 0 || LK.probe) && eng.options().max_rows > 1 && !C.force && !C.after_token && !eng.options().head2_verify;
    if (std::string why; rows && !eng.rows_ready(&why)) {
        fprintf(stderr, "warning: --lookup: %s: no passes of several tokens\n", why.c_str());
        rows = false;
    }
    std::vector<int> hist, dr;
    size_t di = 0;
    bool open = false;
    if (rows) hist = feed;
    auto next_logits = [&](int tk, int room) {      // step_logits, or a pass of several rows / its next row; room: tokens that may still be fed
        if (!rows) { step_logits(tk); return; }
        hist.push_back(tk);
        if (open && di < dr.size() && dr[di] == tk) {
            di++;
            LK.accepted++;
            cd = eng.row_next(delta);
            logits = cd ? nullptr : eng.fetch_logits();
            return;
        }
        if (open) { eng.rows_end(); open = false; }
        dr.clear();
        if (LK.probe && LK.known) {
            const std::vector<int>& kn = *LK.known;
            const size_t i = (size_t)g.n_gen;            // the token sampled next has this index
            if (i < kn.size()) {
                int w = kn[i];
                for (size_t j = 1; LK.probe == 2 && w == kn[i] && j < kn.size(); j++) w = kn[(i + 37 * j) % kn.size()];
                dr.push_back(w);
            }
        } else if (LK.n > 0) lookup_propose(hist, LK.min_match, std::min(LK.n, eng.options().max_rows - 1), dr);
        const int fit = std::min(room, eng.options().max_ctx - eng.pos()) - 1;
        if ((int)dr.size() > fit) dr.resize((size_t)std::max(fit, 0));
        if (dr.empty()) { step_logits(tk); return; }
        std::vector<int> batch(1, tk);
        batch.insert(batch.end(), dr.begin(), dr.end());
        LK.passes++;
        LK.proposed += dr.size();
        di = 0;
        open = true;
        cd = eng.step_rows(batch.data(), (int)batch.size(), delta);
        logits = cd ? nullptr : eng.fetch_logits();
    };
    size_t first = 0;
    // everything but the last prompt token through the layer-major pass when the policy says so (the last token is a
    // token step: its logits, the sampler and the provider are the token path's own); when the pass is not run (plan does
    // not fit, host memory) the tokens go through step() below
    {
        const int n_pass = (int)feed.size() - 1;
        if (g_ing.pass_for(n_pass)) {
            g.ing_tried = true;
            const int got = eng.ingest(feed.data(), n_pass, g_ing.io, &g.ing);
            if (got < 0) die("the prompt could not be read: %s", g.ing.note.c_str());
            if (got == n_pass) {
                first = (size_t)n_pass;
                if (C.fed) C.fed->insert(C.fed->end(), feed.begin(), feed.begin() + n_pass);
            } else warn_ingest_refused(g.ing);
        }
    }
    if (!eng.can_hold(eng.pos() + (int)(feed.size() - first), &g.no_vram)) return g;
    for (size_t i = first; i < feed.size(); i++) {
        if (i + 1 == feed.size()) {
            if (max_new > 0) step_logits(feed[i]);
            else logits = eng.step(feed[i], true);      // prefill only: up to the last position's logits
        } else logits = eng.step(feed[i], all_logits);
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
    if (tl) { tl->ms.clear(); tl->misses.clear(); tl->loads.clear(); tl->promos.clear(); tl->fills.clear(); tl->wait.clear(); tl->promo_ms.clear(); tl->pf.clear(); }
    Tiers::Stats tp0;
    if (tl && tl->tiers) tp0 = tl->tiers->stats();
    double t_prev = 0;
    u64 m0 = 0, l0 = 0;
    auto counters = [&](u64* m, u64* l) {
        if (!tl || !tl->tiers) { *m = *l = 0; return; }
        const Tiers::Stats s = tl->tiers->stats();
        *m = s.misses;
        *l = s.misses + s.pf_used_inflight;
    };
    // --draft-head: the tokens after the first come certified out of DraftGen, the same ones as from the loop below. Not with
    // lookup drafts: both propose the next tokens, each in its own way
    std::unique_ptr<DraftGen> dg;
    if (gs && !rows && !C.force && max_new > 1) dg = draft_gen(eng, smp, delta, eos);
    struct Unset { std::function<void()>& f; ~Unset() { f = nullptr; } } unset{C.settle};
    if (dg) C.settle = [&] { dg->settle(); };
    int dtok = -1;
    std::unique_ptr<MtpPicker> picker;
    if (C.pair && C.pair->mtp) picker.reset(new MtpPicker(smp));
    // --pair-probe: feeds tk, the token generated last, possibly together with a guess of the next one
    auto pair_step = [&](int tk) {
        PairProbe& P = *C.pair;
        auto ms_since = [](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() * 1e3; };
        const auto t0 = std::chrono::steady_clock::now();
        logits = nullptr;
        if (eng.pair_open()) {
            if (tk == P.tok) {
                cd = eng.pair_keep(delta);
                if (!cd) logits = eng.fetch_logits();
                P.rec.back().keep_ms = ms_since(t0);
                return;
            }
            eng.pair_drop();
            P.rec.back().kind = 2;
        }
        const u64 mi = C.tiers ? C.tiers->stats().misses : 0;
        bool two;
        if (P.mtp) {
            // the token after tk: the head's candidates and the random number the sampler will use for it
            const LogitCands* q = eng.mtp_draft(tk, MtpPicker::window(delta));
            const MtpPick pk = picker->pick(q, smp, P.sigma);
            int best = -1;
            if (q) for (int i = 0; i < q->n; i++) if (q->val[i] == q->max) { best = q->id[i]; break; }
            const int sure = (pk.tok >= 0 && pk.conf >= P.gate) + 2 * (!P.guess.empty() && P.guess.back().next == tk && P.guess.back().tok == tk && P.guess.back().conf >= P.gate);
            if (pk.tok >= 0) P.guess.push_back({pk.tok, best, pk.conf, -1});
            const auto t1 = std::chrono::steady_clock::now();
            step_logits(tk);
            P.guess_open = pk.tok >= 0;
            P.rec.push_back({0, ms_since(t1), 0.0, (double)((C.tiers ? C.tiers->stats().misses : 0) - mi), sure});
            return;
        }
        two = g.n_gen < (int)P.ids.size() && !(P.single > 0 && ++P.n % (u64)P.single == 0) && eng.pair_ready();
        if (two) {
            P.tok = P.ids[(size_t)g.n_gen];
            if (P.wrong > 0 && ++P.n_wrong % (u64)P.wrong == 0) {
                const int w = P.ids[((size_t)g.n_gen + 97) % P.ids.size()];
                P.tok = w != P.tok ? w : (w + 1) % vocab;
            }
            cd = eng.step_pair(tk, P.tok, delta);
            if (!cd) logits = eng.fetch_logits();
        } else step_logits(tk);
        P.rec.push_back({two ? 1 : 0, ms_since(t0), 0.0, (double)((C.tiers ? C.tiers->stats().misses : 0) - mi)});
    };
    if (C.pair) { dg.reset(); C.settle = [&] { if (eng.pair_open()) eng.pair_drop(); }; }
    while (g.n_gen < max_new) {
        int tok_ref = -1;
        if (cd && eng.options().head2_verify && eng.head2_active()) {   // the full row's token, from a copy of the sampler
            Sampler ref = smp;
            tok_ref = ref.sample(eng.fetch_logits(), vocab);
        }
        int tok = dtok >= 0 ? dtok : cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
        if (tok < 0) {                          // no candidates, or they cannot decide (non-finite maximum): the whole row
            if (!logits) logits = eng.fetch_logits();
            tok = smp.sample(logits, vocab);
        }
        if (tok_ref >= 0 && tok_ref != tok) die("head2 verify: generated token %d sampled %d from the candidates, %d from the full row", g.n_gen, tok, tok_ref);
        if (C.force) {                          // replay: the sampler has drawn as usual (same random stream); feed the forced id
            if (g.n_gen >= (int)C.force->size()) break;
            const int f = (*C.force)[(size_t)g.n_gen];
            C.forced++;
            C.forced_match += f == tok;
            tok = f;
        }
        if (C.pair && C.pair->guess_open) { C.pair->guess.back().next = tok; C.pair->guess_open = false; }
        g.n_gen++;
        g.t_gen = t.sec();
        if (g.n_gen == 1) C.ttft = wall_now() - C.c0.wall;      // wall clock: includes the snapshots between the two timers
        if (tl && g.n_gen > 1) {
            tl->ms.push_back((g.t_gen - t_prev) * 1e3);
            u64 m1, l1;
            counters(&m1, &l1);
            tl->misses.push_back((double)(m1 >= m0 ? m1 - m0 : m1));      // the counters may have been reset in between
            tl->loads.push_back((double)(l1 >= l0 ? l1 - l0 : l1));
            if (tl->tiers) {
                const Tiers::Stats s1 = tl->tiers->stats();
                auto du = [](u64 b, u64 a) { return (double)(b >= a ? b - a : b); };
                auto dd = [](double b, double a) { return b >= a ? b - a : b; };
                tl->promos.push_back(du(s1.promotions, tp0.promotions));
                tl->fills.push_back(du(s1.fills, tp0.fills));
                tl->wait.push_back(dd(s1.ms_wait, tp0.ms_wait));
                tl->promo_ms.push_back(dd(s1.ms_promo, tp0.ms_promo));
                tl->pf.push_back(du(s1.pf_reads, tp0.pf_reads));
                tp0 = s1;
            }
        } else if (tl && tl->tiers) tp0 = tl->tiers->stats();
        t_prev = g.t_gen;
        *unfed = tok;
        on_token(tok);
        if (C.after_token) C.after_token(g.n_gen);
        if (tok == eos) { g.eos = true; break; }
        if (g.n_gen == max_new) break;
        if (C.force && g.n_gen >= (int)C.force->size()) break;
        if ((dg ? dg->pos() : eng.pos()) >= eng.options().max_ctx) { g.ctx_full = true; break; }
        if (!room_ahead(eng, dg.get(), &g.no_vram, [&] { if (open) { eng.rows_end(); open = false; } if (eng.pair_open()) eng.pair_drop(); })) break;
        counters(&m0, &l0);
        if (dg) { cd = nullptr; logits = nullptr; dtok = dg->next(tok, max_new - g.n_gen); }
        else if (C.pair && gs) pair_step(tok);
        else next_logits(tok, max_new - g.n_gen);
        if (C.fed) C.fed->push_back(tok);
        *unfed = -1;
    }
    if (dg) dg->settle();
    if (open) eng.rows_end();
    if (C.pair && eng.pair_open()) eng.pair_drop();
    if (g.n_gen > 0) C.c2 = cpu_snap();         // end of the generation window (the last sample + its on_token)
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
// The tokens of a certified group are handed out within microseconds: the times between groups are what a reader sees.
struct Arrivals { size_t groups = 0; double p50 = 0, p99 = 0, max = 0, per_group = 0; };
static Arrivals arrivals(const std::vector<double>& ms) {
    Arrivals r;
    std::vector<double> v;
    for (double x : ms) if (x > 0.2) v.push_back(x);
    if (v.empty()) return r;
    std::sort(v.begin(), v.end());
    r.groups = v.size();
    r.p50 = v[v.size() / 2];
    r.p99 = v[std::min(v.size() - 1, (size_t)((double)v.size() * 0.99))];
    r.max = v.back();
    r.per_group = (double)ms.size() / (double)v.size();
    return r;
}
static void print_tok_log(const TokLog& tl) {
    if (tl.ms.empty()) return;
    const Arrivals ar = arrivals(tl.ms);
    printf("arrival of the text: %zu groups of %.2f tokens on average; between groups median %.1f ms, p99 %.1f ms, max %.1f ms\n", ar.groups, ar.per_group, ar.p50, ar.p99, ar.max);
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
    return strf("ingestion: %d tokens by the layer-major pass in %.3f s (%.1f tokens/s; prepare %.3f s, pass %.3f s, after %.3f s), %d segment(s) of %d, %d bank set(s), "
                "SSD reader %d reads in flight x %d buffers x %d records%s; "
                "experts: %llu read in VRAM, %llu from RAM, %llu from the SSD (%.2f GB, %.2f s waiting for reads); slab %d -> %d -> %d slots; "
                "VRAM free >= %.2f GB; host: %.2f GB planned, process commit %.2f (before the slab shrink) / %.2f -> %.2f GB peak -> %.2f GB after, RAM available %.2f GB before, %.2f GB at least",
                i.tokens, i.sec, i.sec > 0 ? i.tokens / i.sec : 0.0, i.sec_prepare, i.sec_pass, i.sec_after, i.segments, i.segment, i.bank_sets,
                i.io_inflight, i.io_buffers, i.io_records, i.io_level > 0 ? strf(" (graded: level %d, RAM short for the larger ones)", i.io_level).c_str() : "",
                (unsigned long long)i.rec_vram, (unsigned long long)i.rec_ram, (unsigned long long)i.rec_ssd, i.bytes_read / 1e9, i.sec_wait_reads,
                i.slab_before, i.slab_during, i.slab_after, i.vram_min_free / 1e9, i.host_planned / 1e9, i.commit_start / 1e9, i.commit_before / 1e9, i.commit_peak / 1e9,
                i.commit_after / 1e9, i.ram_avail_gb, i.ram_avail_min_gb);
}

static void print_gen_stats(const GenStats& g, Session& s, const TokLog* tl = nullptr) {
    printf("prompt tokens: %d, generated tokens: %d%s%s\n", g.n_prompt, g.n_gen, g.eos ? " (stopped at </s>)" : " (token limit)",
           g.ctx_full ? " [context full]" : "");
    if (!g.no_vram.empty()) printf("the generation ended early: %s\n", g.no_vram.c_str());
    // the logits of the first generated token come from the last prefill step: n_gen tokens cost n_gen - 1 engine steps
    printf("prefill: %.2f tokens/s (%d tokens in %.3f s); generation: %.2f tokens/s (%d engine steps + %d samples in %.3f s)\n",
           g.t_prefill > 0 ? g.n_prompt / g.t_prefill : 0.0, g.n_prompt, g.t_prefill, g.t_gen > 0 && g.n_gen > 1 ? (g.n_gen - 1) / g.t_gen : 0.0,
           g.n_gen > 0 ? g.n_gen - 1 : 0, g.n_gen, g.t_gen);
    if (g.ing_tried) printf("%s\n", ingest_line(g.ing).c_str());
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
    FILE* f = open_path(a.str("prompt-file"), L"rb");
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
    FILE* f = open_path(a.str("ids-file"), L"rb");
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
    o.num("mix0_hit_share", b.mix0_hits + b.mix0_miss > a.mix0_hits + a.mix0_miss
          ? (double)(b.mix0_hits - a.mix0_hits) / (double)(b.mix0_hits + b.mix0_miss - a.mix0_hits - a.mix0_miss) : NAN);     // EngineOptions::mix0_cache
    o.num("early_cpu_blocks_per_token", n > 0 ? (double)(b.early_cpu - a.early_cpu) / n : NAN);     // EngineOptions::early_cpu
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

static std::string build_json_of(const Args& a, Session& s);      // the "build" object (A1), defined below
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
    cf.str("kernel_cache", g_kcache_opt);
    cf.integer("lookahead", eo.lookahead);
    cf.integer("lookahead_depth", eo.lookahead_depth);
    if (tier) {
        cf.num("lookahead_min", s.la_min);
        cf.str("rebalance", a.has("rebalance") ? a.str("rebalance") : "adaptive");
        cf.boolean("rebalance_sync", !s.tpo.rebalance_async);
        cf.str("demote", s.to.demote_keep ? "ram" : "ssd");
        cf.str("place_by", s.to.place_by_conv ? "conv" : "uses");
        cf.boolean("topics", s.tiers && s.tiers->topics_active());
        cf.boolean("renew_prior", s.to.renew_prior);
        cf.num("half_life", s.to.half_life_tokens);
        cf.str("first_placement", s.to.interleave ? "interleave" : "id");
        cf.integer("refill", s.tpo.refill_per_token);
        cf.boolean("lock_memory", s.to.lock_memory);
        cf.str("expfile", opt_or("expfile", kDefaultExpfile));
        cf.boolean("expfile_verify", s.to.expfile_verify);
        cf.boolean("expfile_vram", s.to.expfile_vram);
        cf.integer("miss_split", s.to.miss_split);
        cf.boolean("miss_split_all", s.to.miss_split_all);
        cf.str("expfile2", opt_or("expfile2", opt_or("expfile", kDefaultExpfile) == "auto" ? kDefaultExpfile2 : "off"));
        cf.boolean("expfile2_verify", s.to.expfile2_verify);
    }
    cf.str("threads", opt_or("threads", "auto"));
    if (tier) cf.str("thread_placement", s.thread_placement ? "on" : "off");
    cf.str("ram_gb", opt_or("ram-gb", "auto"));
    cf.str("gpu_experts", opt_or("gpu-experts", "auto"));
    cf.str("vram_gb", opt_or("vram-gb", "none"));
    cf.num("vram_reserve_mb", a.num("vram-reserve-mb", kDefaultVramReserveMb));
    cf.num("vram_floor_mb", (double)eo.vram_floor / 1048576.0);
    cf.boolean("rank_sum", eo.rank_sum);
    cf.str("sched", eo.sched ? "d" : "old");
    cf.boolean("fuse", eo.fuse);
    cf.boolean("fuse_db", eo.fuse_db);
    cf.boolean("early_flush", eo.early_flush);
    cf.boolean("bell", eo.bell);
    cf.num("bell_limit_us", eo.bell_limit_us);
    cf.boolean("early_cpu", eo.early_cpu);
    cf.boolean("head2", eo.head2);
    cf.boolean("head2_verify", eo.head2_verify);
    cf.boolean("draft_head", eo.draft_head);
    cf.str("mtp_spec", !eo.mtp ? "off" : g_mtp.on ? (g_mtp.always ? "always" : "on") : "probe");
    cf.boolean("ffn1", eo.ffn1);
    cf.boolean("slab_cols", eo.slab_cols);
    cf.integer("expert_tail", eo.expert_tail);
    cf.boolean("graphs", eo.graphs);
    cf.boolean("chain_gates", eo.chain_gates);
    cf.boolean("late_lookahead", eo.late_lookahead);
    cf.integer("gpu_reader", eo.graphs ? eo.gpu_reader_mb : 0);
    cf.integer("warm_guess", s.eng->route_map_ready() ? eo.warm_guess : 0);
    cf.integer("mix0_cache", eo.mix0_cache);
    cf.boolean("mix11", eo.mix11);
    cf.boolean("gpu_sample", g_gpu_sample);
    cf.boolean("regrow", eo.regrow);
    cf.str("ingest", g_ing.mode == 0 ? "auto" : g_ing.mode == 1 ? "pass" : "steps");
    cf.integer("ingest_min", g_ing.min_tokens);
    cf.integer("ingest_segment", g_ing.io.segment);
    cf.integer("ingest_seg_max", g_ing.io.seg_max);
    cf.str("gemm_order", g_ing.io.gemm_order ? "mv" : "seq");
    cf.integer("ingest_sets", g_ing.io.bank_sets);
    cf.str("ingest_park", g_ing.io.park < 0 ? "auto" : g_ing.io.park > 0 ? "all" : "off");
    cf.integer("ingest_long_reserve_mb", (long long)(g_ing.io.long_reserve >> 20));
    cf.str("ingest_source", !g_ing.io.src_vram ? "ssd" : g_ing.io.src_ram ? "tiers" : "vram");
    cf.num("ingest_keep_gb", g_ing.io.host_keep_ram_gb);
    cf.str("ingest_budget", g_ing.io.io_graded ? "graded" : "fixed");
    cf.str("ingest_io", strf("%d,%d,%d", g_ing.io.io_inflight, g_ing.io.io_buffers, g_ing.io.io_run_records));
    if (tier) {
        cf.str("ingest_heat", s.tpo.heat_mode == IngestHeat::legacy ? "legacy" : s.tpo.heat_mode == IngestHeat::exact ? "exact"
                              : s.tpo.heat_mode == IngestHeat::mix ? "mix" : "auto");
        cf.num("ingest_heat_alpha", s.tpo.heat_alpha);
        cf.str("ingest_refill", s.tpo.ingest_refill == IngestRefill::before ? "before" : s.tpo.ingest_refill == IngestRefill::after ? "after" : "spread");
        cf.str("ingest_vacate", s.tpo.ingest_vacate_drop ? "drop" : "ram");
        cf.integer("ingest_retain", g_ing.io.retain_tokens);
        cf.integer("ingest_refill_ssd", s.tpo.ingest_refill_ssd);
    }
    cf.str("effort", r.effort);
    cf.num("temperature", (double)r.sp.temperature);
    cf.num("min_p", (double)r.sp.min_p);
    cf.num("top_p", (double)r.sp.top_p);
    cf.integer("top_k", r.sp.top_k);

    JObj o;
    o.str("schema", "nc-run/1");
    o.str("command", r.command);
    o.raw("build", build_json_of(a, s));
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
    {   // two-pass output head over the generation window
        JObj h(4);
        h.str("status", s.eng->head2_status());
        h.u64v("steps", e2.h2_steps - C.e1.h2_steps);
        h.u64v("rows_rescored", e2.h2_rows - C.e1.h2_rows);
        h.u64v("full_pass_cap", e2.h2_full_cap - C.e1.h2_full_cap);
        h.u64v("full_pass_void", e2.h2_full_flag - C.e1.h2_full_flag);
        h.u64v("verified", e2.h2_verified - C.e1.h2_verified);
        h.u64v("skipped", e2.h2_skipped - C.e1.h2_skipped);
        std::string hist = "[";
        for (int k = 0; k < EngineStats::H2H; k++) hist += strf("%s%llu", k ? "," : "", (unsigned long long)(e2.h2_hist[k] - C.e1.h2_hist[k]));
        h.raw("rows_hist_log2", hist + "]");
        o.raw("head2", h.done());
    }
    if (g_mtp.on) {   // MTP speculation over the generation window
        JObj h(4);
        const EngineStats::SpecStats &x = e2.spec, &y = C.e1.spec;
        h.u64v("guesses", e2.mtp.drafts - C.e1.mtp.drafts);
        h.u64v("no_guess", e2.mtp.none - C.e1.mtp.none);
        h.num("guess_ms", (e2.mtp.sec - C.e1.mtp.sec) * 1e3 / (double)std::max<u64>(1, e2.mtp.drafts + e2.mtp.none - C.e1.mtp.drafts - C.e1.mtp.none));
        h.u64v("guesses_right", x.right - y.right);
        h.u64v("steps_one", x.single - y.single);
        h.u64v("steps_two_kept", x.n_kept() - y.n_kept());
        h.u64v("steps_two_dropped", x.n_dropped() - y.n_dropped());
        h.num("ms_one", (x.ms_single - y.ms_single) / (double)std::max<u64>(1, x.single - y.single));
        h.num("ms_two_kept", (x.ms_kept - y.ms_kept) / (double)std::max<u64>(1, x.n_kept() - y.n_kept()));
        h.num("ms_two_dropped", (x.ms_dropped - y.ms_dropped) / (double)std::max<u64>(1, x.n_dropped() - y.n_dropped()));
        h.u64v("pauses", x.pauses - y.pauses);
        h.u64v("tokens_in_pauses", x.paused - y.paused);
        o.raw("mtp", h.done());
    }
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
        ig.num("gpu_idle_reads_s", i.sec_gpu_idle_reads);
        ig.num("host_convert_s", i.sec_host);
        ig.integer("segments", i.segments);
        ig.integer("segment", i.segment);
        ig.integer("bank_sets", i.bank_sets);
        ig.integer("parked_caches", i.parked);
        ig.num("park_copy_s", i.sec_park_copy);
        ig.u64v("park_bytes", i.park_bytes);
        ig.num("park_s", i.sec_park_in + i.sec_park_out);
        ig.num("vram_reserve_mb", (double)i.vram_reserve / 1048576.0);
        ig.integer("io_inflight", i.io_inflight);
        ig.integer("io_buffers", i.io_buffers);
        ig.integer("io_records", i.io_records);
        ig.integer("io_level", i.io_level);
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
        if (gpu::vram_phys_on()) ef.num("vram_physical_free_gb_end", (double)gpu::vram_phys_free() / 1e9);
        if (gpu::vram_phys_on()) ef.integer("vram_floor_gives", s.eng->kv_stats().floor_gives);
        const KvStats& kv = s.eng->kv_stats();
        ef.integer("kv_handovers", kv.handovers);
        ef.integer("kv_handover_slots", kv.slots);
        ef.integer("slab_regrows", kv.regrows);
        ef.str("kernel_cache_dir", gpu::kernel_cache_dir());             // "" = the driver's default folder
        ef.str("kernel_cache", gpu::kernel_cache_desc());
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
            ef.str("expfile2_path", s.to.expfile2_path);                // "" = none (or not wanted)
            ef.boolean("compact_arena", s.tiers->compact_arena());
            ef.boolean("expfile2_in_use", s.tiers->expfile2_active());
            if (!s.to.expfile2_path.empty() && !s.tiers->expfile2_active()) bad.push_back("compact file present but not in use");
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
    if (!g.no_vram.empty()) return "vram";
    return "length";
}

static SamplerParams sampler_params(const Args& a) {
    SamplerParams sp;
    sp.temperature = (f32)a.num("temp", 1.0);
    sp.min_p = (f32)a.num("min-p", 0.005);
    sp.top_p = (f32)a.num("top-p", 1.0);
    sp.top_k = a.integer("top-k", 0);
    sp.seed = a.has("seed") ? a.integer64("seed") : (u64)std::chrono::steady_clock::now().time_since_epoch().count();
    return sp;
}

// ------------------------------------------------------------------------------------------------ sessions
// What the command line keeps to save a conversation (the engine keeps no ids): src/model/session.h.
struct ConvState {
    std::vector<int> fed;              // every id fed since the last reset (exactly eng.pos() ids)
    int pending = -1;                  // the next id to feed: the last sampled token (never fed), or a prompt id held back
    bool pending_prompt = false;       // pending is a prompt id (a prefill-only save holds the last prompt id back, so
                                       // that the continuation computes its logits), not a sampled token
};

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

// The kernel-source hash of the GPU layer (16 hex), when the build has one.
static std::string kernel_hash_text() {
#ifdef NC_HAVE_KERNEL_HASH
    return strf("%016llx", (unsigned long long)gpu::kernel_source_hash());
#else
    return "unknown";
#endif
}
static BuildIdentity build_identity_of(Session& s) {
    BuildIdentity b;
    b.kv = s.eng && !s.eng->options().kv_fp8 ? "fp32" : "fp8";
    b.checkpoint_id = strf("%016llx", (unsigned long long)checkpoint_identity(s.ck));
    b.kernel_hash = kernel_hash_text();
    return b;
}
static std::string build_json_of(const Args&, Session& s) { return build_json(build_identity_of(s)); }
// FILE.json next to a saved session: {"build":{...}} (A1). A failure is reported, never fatal: the session is saved.
static void write_session_sidecar(const std::string& path, const std::string& build) {
    const std::string side = path + ".json", text = "{\"build\":" + build + "}\n";
    FILE* f = _wfopen(widen_path(side).c_str(), L"wb");
    bool ok = f && fwrite(text.data(), 1, text.size(), f) == text.size();
    if (f && fclose(f) != 0) ok = false;
    if (!ok) fprintf(stderr, "warning: cannot write the session sidecar %s\n", side.c_str());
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
    return o.done();
}
struct SavedExtra {
    bool ok = false, pending_prompt = false;
    std::string effort, system, temp, min_p, top_p;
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
    if (const Json* s = j.find("seed"); s && s->is_int()) e.seed = (u64)s->as_i64();
    else if (s && s->is_number()) e.seed = (u64)s->as_double();
    return e;
}

// session_save with the engine's cores; the MTP head's cache goes along when the engine has one
static bool session_save_engine(Session& s, const std::string& path, const SessionMeta& m, SessionStats* st, std::string* err) {
    std::vector<gpu::AttCore*> att = s.eng->attn_cores();
    SessionSaveOpts so;
    if (gpu::AttCore* a = s.eng->mtp_core_for_save()) { att.push_back(a); so.aux_att = 1; }
    return session_save(path, checkpoint_identity(s.ck), m, s.eng->gdp_cores(), att, err, so, st);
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
    const bool ok = session_save_engine(s, path, m, st, err);
    if (ok) write_session_sidecar(path, build_json(build_identity_of(s)));
    return ok;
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
    lo.vocab = s.ck.cfg.vocab;
    if (kept) *kept = false;
    // a file written with the MTP head holds its cache behind the trunk's: loaded when this engine has the head and room for it
    std::vector<gpu::AttCore*> cores = s.eng->attn_cores();
    bool with_mtp = false;
    SessionInfo info;
    const bool peeked = session_peek(path, &info, nullptr);
    if (std::string why; peeked && info.n_ctx < s.eng->options().max_ctx && !s.eng->can_hold(info.n_ctx, &why)) {     // before anything is touched
        if (err) *err = why;
        if (kept) *kept = pos0 > 0;
        return false;
    }
    if (peeked && info.n_att == (int)cores.size() + 1) {
        MtpDraft* mt = s.eng->mtp();
        with_mtp = mt && info.att_rows.back() <= gpu::attn_max_ctx(mt->core());
        if (with_mtp) cores.push_back(mt->core());
        else lo.skip_att = 1;
    }
    if (!session_load(path, id, s.eng->gdp_cores(), cores, &m, err, lo, st)) {
        // untouched attention cores still hold pos0 rows each; a failed filling pass leaves them empty (session.h)
        const std::vector<gpu::AttCore*> att = s.eng->attn_cores();
        bool intact = pos0 > 0 && !att.empty();
        for (gpu::AttCore* c : att) intact = intact && gpu::attn_len(c) == pos0;
        if (intact) {
            if (kept) *kept = true;
            return false;
        }
        s.eng->reset();
        cs = ConvState();
        return false;
    }
    s.eng->restore_pos(m.pos, with_mtp);        // also tells the provider that another sequence starts (as reset() does)
    // the session replaced a longer conversation: the VRAM its caches released goes back to the expert slab, as after
    // a reset(); not when the load itself took VRAM from the slab (the hand-over's margin would be undone at once)
    if (s.eng->kv_stats().handovers == handovers0) s.eng->regrow_slab();
    cs.fed.assign(m.tokens.begin(), m.tokens.end());
    cs.pending = m.pending;
    cs.pending_prompt = parse_extra(m.extra).pending_prompt;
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
    if (a.has("prompt-file")) (void)prompt_text(a);          // a wrong name is reported before the model is loaded
    if (a.has("ids-file")) (void)read_ids_file(a);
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
        PairProbe pair;
        if (a.has("pair-probe")) {
            Args pa;
            pa.kv["ids-file"] = a.str("pair-probe");
            pair.ids = parse_ids(read_ids_file(pa), s.ck.cfg.vocab);
            pair.wrong = a.integer("pair-wrong", 0);
            pair.single = a.integer("pair-single", 0);
            std::string why;
            if (!s.eng->pair_ready(&why)) die("--pair-probe: %s", why.c_str());
            ctl.pair = &pair;
        }
        if (s.eng->options().mtp && !ctl.pair && !g_mtp.on) {
            if (!g_gpu_sample) die("--mtp-spec needs --gpu-sample on");
            pair.mtp = true;
            pair.gate = g_mtp.gate;
            pair.sigma = g_mtp.sigma;
            if (s.eng->mtp_ready()) ctl.pair = &pair;
        }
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
                if (ctl.settle) ctl.settle();
                cs.pending = unfed;
                cs.pending_prompt = false;
                save_now(strf("at generated token %d", n).c_str());
                sj.integer("saved_at_token", n);
                cs.pending = -1;
            };
        // game mode test (ops lane, src/tier/vmode.h): switch the VRAM mode between generated tokens
        if (a.has("vram-test")) ctl.after_token = vmode::test_plan(a.str("vram-test"), *s.eng, s.tiers.get(), ctl.after_token);
        GenStats g;
        if (!ids.empty()) {
            g = generate(*s.eng, smp, ids, max_new, tok.eos, &unfed, [&](int t) {
                for (int i = 0; i < 4; i++) id_hash = (id_hash ^ (u64)((t >> (8 * i)) & 0xFF)) * 0x100000001B3ull;
                ri.gen_ids.push_back(t);
                st.token(t);
                if (ri.first_content_s < 0 && st.content_seen)       // the wall clock of CpuSnap alone (a full snapshot costs ~0.7 ms)
                    ri.first_content_s = wall_now() - ctl.c0.wall;
            }, false, &tl, &ctl);
        } else {
            ctl.c0 = ctl.c1 = ctl.c2 = cpu_snap();
            ctl.e1 = s.eng->stats();
            if (s.tiers) ctl.t1 = s.tiers->stats();
        }
        st.finish();
        if (g.ctx_full && g.n_gen == 0) die("the prompt (%zu tokens) does not fit in the context (--ctx %d)", ids.size(), s.eng->options().max_ctx);
        if (!g.no_vram.empty() && g.n_gen == 0) die("%s", g.no_vram.c_str());
        if (st.hidden_tokens) printf("(%d reasoning tokens hidden; --show-thinking prints them)\n", st.hidden_tokens);
        printf("\n");
        print_gen_stats(g, s, &tl);
        printf("sampler: temperature %g, min_p %g, top_p %g, top_k %d, seed %llu%s\n", (double)sp.temperature, (double)sp.min_p, (double)sp.top_p, sp.top_k,
               (unsigned long long)sp.seed, loading && meta.has_rng && !a_in.has("seed") ? " (random state restored from the session)" : "");
        printf("generated ids hash: %016llx (%d tokens)\n", (unsigned long long)id_hash, g.n_gen);
        if (ctl.pair) print_pair_probe(pair);
        if (pair.mtp) print_mtp(pair, s.eng->stats());
        if (g_mtp.on) printf("mtp policy: %s\n", g_mtp_policy.line().c_str());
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
            if (!force.empty() && !g.eos && !g.ctx_full && g.no_vram.empty() && g.n_gen == (int)force.size()) ri.stop_reason = "forced_end";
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
        if (line == "/reset") { s.eng->reset(); fresh = true; carry.clear(); cs = ConvState(); printf("(new conversation)\n"); continue; }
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
        const int at0 = s.eng->pos();
        s.eng->reset_stats();
        GenCtl ctl;
        ctl.fed = &cs.fed;
        GenStats g = generate(*s.eng, smp, ids, max_new, tok.eos, &unfed, [&](int t) { st.token(t); }, false, nullptr, &ctl);
        st.finish();
        if (g.ctx_full) { printf("(context full: %d of %d tokens used; /reset to start over)\n", s.eng->pos(), s.eng->options().max_ctx); if (g.n_gen == 0) continue; }
        if (!g.no_vram.empty()) {
            printf("(%s)\n", g.no_vram.c_str());
            if (g.n_gen == 0 && s.eng->pos() == at0) continue;
            if (g.n_gen == 0) { s.eng->reset(); fresh = true; carry.clear(); cs = ConvState(); printf("(new conversation)\n"); continue; }
        }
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

static int cmd_bench(Args a) {
    if (a.has("replay")) {        // a promotion between two passes changes which experts are on the card: the recording would no longer fit
        if (a.has("rebalance") && a.num("rebalance", 0) != 0) die("nc bench --replay needs --rebalance 0 (it sets that by itself)");
        a.kv["rebalance"] = "0";
    }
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
        GenStats g = generate(*s.eng, smp, ids, n_new, eos, &unfed, [&](int t) { gen.push_back(t); }, all_logits, &tl, &ctl);
        if (g.ctx_full) die("bench: the sequence does not fit in the context (--ctx %d)", s.eng->options().max_ctx);
        if (!g.no_vram.empty()) die("bench: %s", g.no_vram.c_str());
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

// ------------------------------------------------------------------------------------------------ abbench
// Paired timing of option sets on ONE loaded engine (docs/DESIGN.md, "Persistent A/B measurement"). The model is loaded
// once; after the warm-up the tier state is snapshotted (Tiers::snapshot: placement, slot owners and contents, usage
// statistics, heat; the provider's counters and lookahead gate), and before every run the engine is reset, the slab is
// brought back to its size and the snapshot is restored (Tiers::restore re-reads the slots whose expert changed), so
// that every run replays the same conversation (prompt, seed, sampler) from the same state. Only options that can
// change on a loaded engine are allowed in a configuration.
namespace {
struct AbConv { std::string name, file, effort; u64 seed = 0; std::vector<int> ids; std::vector<int> gen; };   // gen: ids of the first full run (--draft-probe)
struct AbCfg { std::string name; Args a; };
struct AbRun {
    int conv = 0, cfg = 0, round = 0, pos = 0;
    int n_prompt = 0, n_gen = 0;
    double tps = 0, ms_tok = 0, step_ms = 0, prefill_s = 0, gen_s = 0;
    u64 misses = 0, misses_all = 0, evictions = 0, promotions = 0, pf_reads = 0, hash = 0;
    double miss_tok = 0, read_ms = 0, wait_ms_tok = 0;
    double foreign = 0, foreign_other = 0, dpc = 0, sysproc = 0;
    double restore_ms = 0;
    double lat_p50 = 0, lat_p99 = 0, lat_max = 0;     // latency per generated token, ms
    u64 la_on = 0;                                    // steps the lookahead gate let the prediction run (TierProvider)
    int restore_ram = 0, restore_vram = 0;
    bool disturbed = false;
    EngineStats::GapStats gap;
    EngineStats::BellStats bell;
    EngineStats::TailStats tail;
    u64 early = 0;                                    // EngineStats::early_cpu
    double mix0 = 0;                                  // share of EngineStats::mix0_hits
    EngineStats::DraftStats dh;
    EngineStats::MtpStats mtp;
    EngineStats::SpecStats spec;
    Arrivals arr;
    double ph[PH_COUNT] = {};                         // seconds per phase (EngineStats::sec), all steps of the run
    u64 launches = 0;
    u64 steps = 0;
};
const char* const kAbOptions[] = {"sched", "fuse", "flush", "early-flush", "gap-probe", "bell", "bell-limit-us", "bell-submit", "bell-blocks", "draft-head", "draft-fault", "mtp-spec", "mtp-gate", "mtp-policy", "mtp-ahead", "mtp-fault", "early-cpu", "gpu-sample", "lookahead", "lookahead-min", "rebalance",
                                  "rebalance-starved", "starved-loads", "rebalance-every", "refill", "promote-ratio", "promote-margin", "demote",
                                  "threads", "thread-placement", "lookahead-wrap", "pf-prio", "lookahead-skip", "lookahead-split",
                                  "lookahead-depth", "miss-io", "promote-stream", "promote-tail", "read-back", "pf-inflight", "pf-queue", "emb-cache", "mix0-cache",
                                  "evict-by", "host-trim", "pool-tail", "warm", "l2-entry", "gpu-ahead", "gpu-ahead-mix-mb", "gpu-ahead-min-cpu", "inject-gate", "inject-mix", "gpu-reader", "warm-guess", "ffn-cols", "ffn1-w2pre", "expert-geo", "slab-cols", "mix11", "expert-tail", "graphs", "lookup", "lookup-min", "draft-probe",
                                  "topics", "renew-prior", "chain-gates", "late-lookahead"};
std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}
std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> v;
    size_t p = 0;
    for (;;) {
        const size_t q = s.find(sep, p);
        v.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return v;
}
double median_of(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
} // namespace

static int cmd_abbench(const Args& a_in) {
    Args a = a_in;
    a.cmd = "run";                       // the defaults of nc run: packing, lookahead, caches, ingestion policy
    // options of nc run that abbench does not implement: refused rather than silently ignored (no session file is read or
    // written here, every run starts a new conversation from the reference state)
    for (const char* k : {"load-session", "save-session", "save-at", "continue", "json", "force-ids", "ids-file"})
        if (a.has(k)) die("nc abbench does not take --%s (it replays whole conversations from --convs / --prompt-file on one engine)", k);
    // ---- configurations: "NAME: --opt v --opt v; NAME: ..."
    if (!a.has("configs")) die("nc abbench needs --configs \"A: OPTIONS; B: OPTIONS\"\n%s", USAGE);
    std::vector<AbCfg> cfgs;
    for (const std::string& part : split(a.str("configs"), ';')) {
        const std::string t = trim(part);
        if (t.empty()) continue;
        const size_t colon = t.find(':');
        if (colon == std::string::npos) die("--configs: \"%s\" has no NAME: before its options", t.c_str());
        AbCfg c;
        c.name = trim(t.substr(0, colon));
        if (c.name.empty()) die("--configs: a configuration without a name");
        std::vector<std::string> tok;
        for (const std::string& w : split(t.substr(colon + 1), ' ')) if (!trim(w).empty()) tok.push_back(trim(w));
        for (size_t i = 0; i < tok.size(); i++) {
            if (tok[i].rfind("--", 0) != 0) die("--configs %s: unexpected \"%s\"", c.name.c_str(), tok[i].c_str());
            const std::string k = tok[i].substr(2);
            bool ok = false;
            for (const char* o : kAbOptions) ok |= k == o;
            if (!ok)
                die("--configs %s: --%s cannot change on a loaded engine (arena, expert files, packing, caches, fuse-db, rank-sum, usage file: "
                    "compare those with one process per run)", c.name.c_str(), k.c_str());
            if (i + 1 >= tok.size()) die("--configs %s: --%s needs a value", c.name.c_str(), k.c_str());
            c.a.kv[k] = tok[++i];
        }
        cfgs.push_back(c);
    }
    if (cfgs.empty() || cfgs.size() > 26) die("--configs: 1 to 26 configurations");
    const std::string order = a.str("order", cfgs.size() == 1 ? "A" : "ABBA");
    for (char ch : order)
        if (ch < 'A' || ch >= 'A' + (int)cfgs.size()) die("--order %s: letters A..%c (one per configuration)", order.c_str(), 'A' + (int)cfgs.size() - 1);
    const int rounds = a.integer("rounds", 1), warm = a.integer("warm-tokens", 64), max_new = a.integer("max-tokens", 500);
    // the lead-in run: one discarded run of the first measured run's conversation and configuration, as long as a measured
    // run. Without it the first measured run of a process is slower than the later runs of the same configuration (17 GiB
    // and default arena, ABBA, first minus fourth run: positive in 22 processes of 22, +0.015 to +0.10 ms per generated
    // token and once +0.48, median +0.043; with the lead-in -0.03 to +0.05 in 4 processes, mean +0.004), which biases
    // the paired difference against the first configuration by half of that (docs/DESIGN.md, "Persistent A/B
    // measurement").
    const int lead = a.integer("lead-tokens", max_new);
    const double max_foreign = a.num("max-foreign", 3.0);
    if (rounds < 1 || warm < 0 || max_new < 2 || lead < 0) die("--rounds >= 1, --warm-tokens >= 0, --max-tokens >= 2, --lead-tokens >= 0");

    Session s;
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    Tekken tok = Tekken::load(s.ck.dir() + "/tekken.json");
    tok.check_model_vocab(s.ck.cfg.vocab);
    // ---- conversations: --convs "NAME|PROMPT_FILE|SEED|EFFORT;..." or one from --prompt / --prompt-file --seed --effort
    std::vector<AbConv> convs;
    if (a.has("convs")) {
        for (const std::string& part : split(a.str("convs"), ';')) {
            const std::string t = trim(part);
            if (t.empty()) continue;
            const std::vector<std::string> f = split(t, '|');
            if (f.size() != 4) die("--convs: \"%s\" is not NAME|PROMPT_FILE|SEED|EFFORT", t.c_str());
            AbConv c;
            c.name = trim(f[0]);
            c.file = trim(f[1]);
            c.seed = (u64)strtoull(trim(f[2]).c_str(), nullptr, 10);
            c.effort = trim(f[3]);
            convs.push_back(c);
        }
    } else {
        if (!has_prompt(a)) die("nc abbench needs --convs or --prompt / --prompt-file");
        if (!a.has("seed")) die("nc abbench needs --seed (every run replays the same sampling)");
        AbConv c;
        c.name = "conv";
        c.file = a.str("prompt-file");
        c.seed = a.integer64("seed");
        c.effort = a.str("effort", "high");
        convs.push_back(c);
    }
    if (convs.empty()) die("--convs: no conversation");
    for (AbConv& c : convs) {
        if (c.file.size() > 4 && c.file.compare(c.file.size() - 4, 4, ".ids") == 0) {      // token ids, given as they are
            Args pa;
            pa.kv["ids-file"] = c.file;
            c.ids = parse_ids(read_ids_file(pa), s.ck.cfg.vocab);
            continue;
        }
        std::string text;
        if (c.file.empty()) text = prompt_text(a);
        else {
            Args pa;
            pa.kv["prompt-file"] = c.file;
            text = prompt_text(pa);
        }
        std::vector<ChatMessage> msgs;
        if (a.has("system")) msgs.push_back({"system", a.str("system"), "", {}});
        msgs.push_back({"user", text, "", {}});
        c.ids = build_prompt(tok, msgs, c.effort);
    }

    open_session(a, s, false, -1, "tier");
    if (!s.tiers || !s.tprov) die("nc abbench needs the tier provider (--provider tier, a model with MoE blocks)");
    warm_up(s, tok.bos, g_gpu_sample);

    // ---- the reference state
    Engine& E = *s.eng;
    Tiers& T = *s.tiers;
    std::string topics_now = s.to.topics_path;
    const bool after = a.has("after");           // every run is the second conversation of the process, after this one
    if (after) {
        const std::vector<std::string> f = split(a.str("after"), '|');
        if (f.size() != 3) die("--after PROMPT_FILE|SEED|EFFORT");
        Args pa;
        pa.kv["prompt-file"] = trim(f[0]);
        SamplerParams sp = sampler_params(a);
        sp.seed = (u64)strtoull(trim(f[1]).c_str(), nullptr, 10);
        Sampler smp(sp);
        int unfed = -1;
        generate(E, smp, build_prompt(tok, {{"user", prompt_text(pa), "", {}}}, trim(f[2])), max_new, tok.eos, &unfed, [](int) {}, false);
    }
    s.tprov->set_options([&] { TierProviderOptions o = s.tprov->options(); o.save_every = 0; return o; }());    // abbench never writes the usage file
    T.promote_drain();
    T.prefetch_wait();
    const int slab_n = E.slab_slots();
    const std::shared_ptr<const Tiers::State> snap = T.snapshot();
    const TierProvider::State pstate = s.tprov->state();
    const TierProviderOptions tpo0 = s.tprov->options();
    const EngineOptions eo0 = E.options();
    const bool la_on0 = E.lookahead_active();
    const int la_p0 = eo0.lookahead;
    const bool gs0 = g_gpu_sample, dh0 = g_draft_head;
    const DraftFault df0 = g_draft_fault;
    const MtpSpec mt0 = g_mtp;
    const f32 pr0 = T.promote_ratio(), pm0 = T.promote_margin();
    const bool dk0 = T.demote_keep();
    const bool lp0 = a.str("pf-prio", "normal") == "low";
    const int thr_req0 = a.integer("threads", 0);
    const bool tp0 = s.thread_placement;
    int thr_req_now = thr_req0;
    bool tp_now = tp0;
    const std::string xs0 = a.str("expfile", kDefaultExpfile);
    std::string x2_looked;
    const bool cx_auto = s.cpu->fast() && eo0.rank_sum && a.str("expfile2", xs0 == "auto" ? kDefaultExpfile2 : "off") == "auto" &&
                         !expfile2_auto_path(&x2_looked).empty();
    const bool cx_threads0 = s.cpu->threads() >= 3;
    fprintf(stderr, "abbench: reference state: %d VRAM slots, %d RAM records, lookahead %s; %zu configuration(s), order %s x %d round(s), "
                    "%zu conversation(s), %d tokens\n", slab_n, T.n_ram_slots(), la_on0 ? "running" : "off", cfgs.size(), order.c_str(), rounds, convs.size(), max_new);

    // applies configuration ci (unset options = the command line's)
    auto apply = [&](int ci) {
        const Args& c = cfgs[(size_t)ci].a;
        auto onoff = [&](const char* k, bool def) {
            if (!c.has(k)) return def;
            const std::string v = c.str(k);
            if (v != "on" && v != "off") die("--configs %s: --%s must be on or off", cfgs[(size_t)ci].name.c_str(), k);
            return v == "on";
        };
        if (c.has("sched")) {
            const std::string v = c.str("sched");
            if (v != "old" && v != "d") die("--configs: --sched must be old or d");
            E.set_sched(v == "d" ? 1 : 0);
        } else E.set_sched(eo0.sched);
        E.set_fuse(onoff("fuse", eo0.fuse));
        E.set_flush(onoff("flush", eo0.flush));
        E.set_early_flush(onoff("early-flush", eo0.early_flush));
        E.set_gap_probe(onoff("gap-probe", eo0.gap_probe));
        E.set_bell(onoff("bell", eo0.bell));
        E.set_bell_limit_us(c.integer("bell-limit-us", eo0.bell_limit_us));
        if (c.has("bell-submit")) {
            const std::string v = c.str("bell-submit");
            if (v != "one" && v != "two") die("--configs: --bell-submit must be one or two");
            E.set_bell_one_submit(v == "one");
        } else E.set_bell_one_submit(eo0.bell_one_submit);
        if (c.has("bell-blocks")) {
            const std::string v = c.str("bell-blocks");
            if (v != "all" && v != "nomiss" && v != "miss") die("--configs: --bell-blocks must be all, nomiss or miss");
            E.set_bell_blocks(v == "all" ? 0 : v == "nomiss" ? 1 : 2);
        } else E.set_bell_blocks(eo0.bell_blocks);
        g_draft_head = onoff("draft-head", dh0);
        if (g_draft_head && !E.draft_ready()) die("--configs: --draft-head on needs abbench started with --draft-head on (%s)", E.draft_status().c_str());
        g_draft_fault = c.has("draft-fault") ? parse_draft_fault(c.str("draft-fault")) : df0;
        // off: the engine does not keep the MTP head up to date either (it still holds its VRAM, as every configuration here)
        g_mtp = mt0;
        g_mtp.on = onoff("mtp-spec", mt0.on);
        if (g_mtp.on && !(E.mtp_built() && eo0.two_rows)) die("--configs: --mtp-spec on needs abbench started with --mtp-spec on (%s)", E.mtp_status().c_str());
        parse_mtp(c, g_mtp);
        g_mtp_policy = MtpPolicy();                  // every run starts from the same expectations
        E.set_mtp(g_mtp.on);
        E.set_early_cpu(onoff("early-cpu", eo0.early_cpu));
        g_gpu_sample = onoff("gpu-sample", gs0);
        if (c.has("lookahead")) {
            const int p = c.integer("lookahead", 0);
            if (p == 0) E.set_lookahead(false);
            else {
                if (la_p0 <= 0) die("--configs: --lookahead %d needs the engine built with the lookahead (it was started with --lookahead 0)", p);
                E.set_lookahead(true);
                E.set_lookahead_p(p);
            }
        } else {
            E.set_lookahead(la_on0);
            if (la_p0 > 0) E.set_lookahead_p(la_p0);
        }
        E.set_lookahead_wrap(onoff("lookahead-wrap", eo0.lookahead_wrap));
        E.set_lookahead_split(onoff("lookahead-split", eo0.lookahead_split));
        E.set_lookahead_skip(c.integer("lookahead-skip", eo0.lookahead_skip));
        E.set_emb_cache(c.integer("emb-cache", eo0.emb_cache));
        E.set_mix0_cache(c.integer("mix0-cache", eo0.mix0_cache));
        g_lookup.n = c.integer("lookup", 0);                 // (a configuration without it runs without drafts)
        g_lookup.min_match = c.integer("lookup-min", 6);
        if (g_lookup.n < 0 || g_lookup.n >= eo0.max_rows + (eo0.max_rows == 1)) die("--configs: --lookup %d: start abbench with at least that --lookup", g_lookup.n);
        {
            const std::string v = c.str("draft-probe", "off");
            if (v != "off" && v != "right" && v != "wrong") die("--configs: --draft-probe must be off, right or wrong");
            if (v != "off" && eo0.max_rows < 2) die("--configs: --draft-probe needs abbench started with --lookup 1 or more");
            g_lookup.probe = v == "right" ? 1 : v == "wrong" ? 2 : 0;
        }
        E.set_host_trim(onoff("host-trim", eo0.host_trim));
        s.cpu->set_pool_tuning(onoff("host-trim", eo0.host_trim), pool_tail(c.str("pool-tail", a.str("pool-tail", kDefaultPoolTail)), *s.cpu));
        gpu::linear_tune.p12_l2pre = onoff("l2-entry", on_off(a, "l2-entry", kDefaultL2Entry));
        E.set_gpu_ahead(c.integer("gpu-ahead", eo0.gpu_ahead), c.integer("gpu-ahead-mix-mb", eo0.gpu_ahead_mix_mb), c.integer("gpu-ahead-min-cpu", eo0.gpu_ahead_min_cpu));
        E.set_gpu_reader(c.integer("gpu-reader", eo0.gpu_reader_mb));
        E.set_warm_guess(c.integer("warm-guess", eo0.warm_guess));
        if (E.options().gpu_reader_mb < 0 || E.options().gpu_reader_mb > 40 || E.options().warm_guess < 0 || E.options().warm_guess > 10)
            die("--configs: --gpu-reader must be in [0, 40] and --warm-guess in [0, 10]");
        if (c.has("warm-guess") && E.options().warm_guess > 0 && !E.route_map_ready()) die("--configs: --warm-guess needs abbench started with --warm-guess N and a map (--route-map)");
        set_ffn_cols(onoff("ffn-cols", on_off(a, "ffn-cols", kDefaultFfnCols)));
        E.set_mix11(onoff("mix11", eo0.mix11));
        E.set_inject(c.integer("inject-gate", eo0.inject_gate), c.integer("inject-mix", eo0.inject_mix));
        gpu::linear_tune.ffn1_w2pre = onoff("ffn1-w2pre", on_off(a, "ffn1-w2pre", kDefaultFfn1W2pre));
        gpu::experty_tune = expert_geo(c.str("expert-geo", a.str("expert-geo", kDefaultExpertGeo)));
        {
            int bits = eo0.expert_tail, us = eo0.expert_tail_limit_us, fault = eo0.expert_tail_fault;
            if (c.has("expert-tail")) expert_tail_arg(c.str("expert-tail"), &bits, &us, &fault);
            E.set_expert_tail(bits, us, fault);
            E.set_graphs(onoff("graphs", eo0.graphs));
            E.set_chain_gates(onoff("chain-gates", eo0.chain_gates));
            E.set_late_lookahead(onoff("late-lookahead", eo0.late_lookahead));
        }
        if (E.slab()) { const bool on = onoff("slab-cols", eo0.slab_cols); gpu::slab_set_cols(E.slab(), on); gpu::slab_turn(E.slab()); }
        {
            const std::string v = c.str("evict-by", s.to.evict_by_use ? "use" : "heat");
            if (v != "heat" && v != "use") die("--configs: --evict-by must be heat or use");
            T.set_evict_by_use(v == "use");
        }
        {
            const std::string v = topics_path(c.str("topics", a.str("topics", kDefaultTopics)));
            if (v != topics_now) fprintf(stderr, "abbench: %s\n", T.open_topics(v).c_str());
            if (!v.empty() && !T.topics_active() && (c.has("topics") || a.has("topics"))) die("--configs: --topics %s was refused", v.c_str());
            topics_now = v;
            T.set_renew_prior(onoff("renew-prior", s.to.renew_prior));
        }
        E.set_lookahead_depth(c.integer("lookahead-depth", eo0.lookahead_depth));
        {
            const std::string v = c.str("miss-io", s.to.miss_ring ? "ring" : "port");
            if (v != "ring" && v != "port") die("--configs: --miss-io must be ring or port");
            T.set_miss_ring(v == "ring");
            T.set_warm(onoff("warm", s.to.warm));
            T.set_prefetch_limits(c.integer("pf-inflight", s.to.prefetch_inflight), c.integer("pf-queue", s.to.prefetch_queue));
        }
        T.set_promote_stream(onoff("promote-stream", s.to.promote_stream));
        {
            bool lp = lp0;
            if (c.has("pf-prio")) {
                const std::string v = c.str("pf-prio");
                if (v != "normal" && v != "low") die("--configs: --pf-prio must be normal or low");
                lp = v == "low";
            }
            T.set_prefetch_low_prio(lp);
        }
        TierProviderOptions o = tpo0;
        if (c.has("lookahead-min")) {
            const double x = c.num("lookahead-min", 0);
            if (x < 0) die("--configs: --lookahead-min must be >= 0");
            o.lookahead_off_loads = x;
            o.lookahead_on_loads = x > 0 ? x + 2.0 : 0.0;
        }
        o.promote_tail = onoff("promote-tail", tpo0.promote_tail);
        o.read_back = c.integer("read-back", tpo0.read_back);
        if (c.has("rebalance")) { o.rebalance_moves = c.integer("rebalance", 0); o.rebalance_moves_starved = 0; }
        if (c.has("rebalance-starved")) o.rebalance_moves_starved = c.integer("rebalance-starved", 0);
        if (c.has("starved-loads")) o.rebalance_starved_loads = c.num("starved-loads", 20);
        if (c.has("rebalance-every")) o.rebalance_every = c.integer("rebalance-every", 1);
        if (c.has("refill")) o.refill_per_token = c.integer("refill", 12);
        s.tprov->set_options(o);
        bool dk = dk0;
        if (c.has("demote")) {
            const std::string v = c.str("demote");
            if (v != "ram" && v != "ssd") die("--configs: --demote must be ram or ssd");
            dk = v == "ram";
        }
        T.set_promotion_policy((f32)c.num("promote-ratio", pr0), (f32)c.num("promote-margin", pm0), dk);
        const int tr = c.integer("threads", thr_req0);
        bool tp = tp0;
        if (c.has("thread-placement")) tp = onoff("thread-placement", tp0);
        if (tr != thr_req_now || tp != tp_now) {
            s.cpu->reset_pool(tr, tp);
            // --expfile2 auto chose the arena's record format from the thread count at the start (compact records with at
            // least 3 expert threads): a configuration on the other side of that limit would not run what nc run runs
            if (cx_auto && (s.cpu->threads() >= 3) != cx_threads0)
                die("--configs %s: --threads %d gives %d CPU expert thread(s); with --expfile2 auto nc run would then use %s records in the RAM "
                    "arena, this process holds %s ones: compare it with one process per run, or start abbench with --expfile2 off",
                    cfgs[(size_t)ci].name.c_str(), tr, s.cpu->threads(), cx_threads0 ? "raw" : "compact", cx_threads0 ? "compact" : "raw");
            thr_req_now = tr;
            tp_now = tp;
        }
    };
    // one run of conversation vi with configuration ci from the reference state
    auto run_one = [&](int vi, int ci, int n_new, AbRun* out) {
        E.reset();                                   // new sequence: caches emptied, the slab grows back
        T.promote_drain();
        T.prefetch_wait();
        if (E.slab_to(slab_n) != slab_n)
            die("abbench: the expert slab could not be brought back to %d slots (%d now, %.2f GB of VRAM free): another program holds VRAM", slab_n,
                E.slab_slots(), (double)gpu::mem_free() / 1e9);
        apply(ci);
        const Tiers::RestoreInfo ri = T.restore(*snap);
        // the provider's state. The lookahead gate's load average starts at twice the resume threshold (TierProvider's
        // constructor) and every token since moved it by 1/16 towards that token's loads (TierProvider::end_token): a
        // configuration with another --lookahead-min starts where a process started with it stands after the same
        // warm-up token(s), not where this process stands
        TierProvider::State ps = pstate;
        ps.ema += 2.0 * (s.tprov->options().lookahead_on_loads - tpo0.lookahead_on_loads) * std::pow(15.0 / 16.0, (double)pstate.tokens);
        s.tprov->set_state(ps);
        std::string why;
        if (!T.state_equal(*snap, &why)) die("abbench: the tier state differs from the reference after the restore (%s)", why.c_str());
        if (after) T.conversation_end();
        gpu::sync();
        E.reset_stats();
        s.reset_provider_stats();
        const AbConv& cv = convs[(size_t)vi];
        SamplerParams sp = sampler_params(a);
        sp.seed = cv.seed;
        Sampler smp(sp);
        TokLog tl;
        tl.tiers = &T;
        GenCtl ctl;
        ctl.tiers = &T;
        u64 h = 0xCBF29CE484222325ull;
        int unfed = -1;
        std::vector<int> got;
        g_lookup.known = &cv.gen;
        g_lookup.passes = g_lookup.proposed = g_lookup.accepted = 0;
        GenStats g = generate(E, smp, cv.ids, n_new, tok.eos, &unfed, [&](int t) {
            for (int i = 0; i < 4; i++) h = (h ^ (u64)((t >> (8 * i)) & 0xFF)) * 0x100000001B3ull;
            got.push_back(t);
        }, false, &tl, &ctl);
        g_lookup.known = nullptr;
        if (got.size() > convs[(size_t)vi].gen.size()) convs[(size_t)vi].gen = got;
        if (g_lookup.passes)
            fprintf(stderr, "abbench drafts: %s/%s passes of several rows %llu, proposed %llu, accepted %llu, generated %d, misses %llu, wall %.4f s\n",
                    cfgs[(size_t)ci].name.c_str(), cv.name.c_str(), (unsigned long long)g_lookup.passes, (unsigned long long)g_lookup.proposed,
                    (unsigned long long)g_lookup.accepted, g.n_gen, (unsigned long long)(T.stats().misses - ctl.t1.misses), g.t_gen);
        if (!out) return;
        const Tiers::Stats t2 = T.stats();
        const EngineStats& es = E.stats();
        AbRun& r = *out;
        r.conv = vi;
        r.cfg = ci;
        r.n_prompt = g.n_prompt;
        r.n_gen = g.n_gen;
        r.gen_s = g.t_gen;
        r.prefill_s = g.t_prefill;
        r.tps = g.n_gen > 1 && g.t_gen > 0 ? (g.n_gen - 1) / g.t_gen : 0.0;
        r.ms_tok = r.tps > 0 ? 1000.0 / r.tps : 0.0;
        r.steps = es.tokens;
        r.step_ms = es.tokens ? es.total() * 1e3 / (double)es.tokens : 0.0;
        r.misses = t2.misses - ctl.t1.misses;
        r.misses_all = t2.misses;
        r.evictions = t2.evictions;
        r.promotions = t2.promotions;
        r.pf_reads = t2.pf_reads;
        r.miss_tok = g.n_gen > 1 ? (double)r.misses / (double)(g.n_gen - 1) : 0.0;
        r.read_ms = r.misses ? (t2.ms_io - ctl.t1.ms_io) / (double)r.misses : 0.0;
        r.wait_ms_tok = g.n_gen > 1 ? (t2.ms_wait - ctl.t1.ms_wait) / (double)(g.n_gen - 1) : 0.0;
        r.hash = h;
        r.foreign = foreign_of(ctl.c1, ctl.c2);
        r.foreign_other = foreign_other_of(ctl.c1, ctl.c2);
        r.dpc = ctl.c1.dpc >= 0 && ctl.c2.dpc >= 0 ? ctl.c2.dpc - ctl.c1.dpc : NAN;
        r.sysproc = ctl.c1.sysproc >= 0 && ctl.c2.sysproc >= 0 ? ctl.c2.sysproc - ctl.c1.sysproc : NAN;
        r.restore_ms = ri.ms;
        r.restore_ram = ri.ram_reads;
        r.restore_vram = ri.vram_reads;
        r.disturbed = r.foreign_other > max_foreign;
        r.gap = es.gap;
        r.bell = es.bell;
        r.tail = es.tail;
        r.early = es.early_cpu;
        r.mix0 = es.mix0_hits + es.mix0_miss ? (double)es.mix0_hits / (double)(es.mix0_hits + es.mix0_miss) : 0;
        r.dh = es.dh;
        r.mtp = es.mtp;
        r.spec = es.spec;
        r.arr = arrivals(tl.ms);
        for (int ph = 0; ph < PH_COUNT; ph++) r.ph[ph] = es.sec[ph];
        r.launches = es.launches;
        r.la_on = s.tprov->state().tokens_on - pstate.tokens_on;
        if (!tl.ms.empty()) {
            std::vector<double> v = tl.ms;
            std::sort(v.begin(), v.end());
            r.lat_p50 = v[v.size() / 2];
            r.lat_p99 = v[std::min(v.size() - 1, (size_t)((double)v.size() * 0.99))];
            r.lat_max = v.back();
            // p99 attribution: the slowest 1 % of the tokens (at least 3) against all tokens of the run
            if (tl.promos.size() == tl.ms.size() && tl.ms.size() >= 50) {
                std::vector<size_t> ix(tl.ms.size());
                for (size_t i = 0; i < ix.size(); i++) ix[i] = i;
                std::sort(ix.begin(), ix.end(), [&](size_t x, size_t y) { return tl.ms[x] > tl.ms[y]; });
                const size_t ns = std::max<size_t>(3, ix.size() / 100);
                auto mean = [&](const std::vector<double>& f, bool slow) {
                    double sum = 0;
                    const size_t n = slow ? ns : f.size();
                    for (size_t i = 0; i < n; i++) sum += f[slow ? ix[i] : i];
                    return n ? sum / (double)n : 0.0;
                };
                fprintf(stderr, "abbench p99: %s/%s slowest %zu tokens vs all %zu: ms %.2f/%.2f, misses %.2f/%.2f, loads %.2f/%.2f, promotions %.2f/%.2f, "
                                "fills %.2f/%.2f, read wait ms %.2f/%.2f, promote_async ms %.2f/%.2f, speculative reads %.2f/%.2f; slow token indices",
                        cfgs[(size_t)ci].name.c_str(), cv.name.c_str(), ns, tl.ms.size(), mean(tl.ms, true), mean(tl.ms, false), mean(tl.misses, true),
                        mean(tl.misses, false), mean(tl.loads, true), mean(tl.loads, false), mean(tl.promos, true), mean(tl.promos, false),
                        mean(tl.fills, true), mean(tl.fills, false), mean(tl.wait, true), mean(tl.wait, false), mean(tl.promo_ms, true),
                        mean(tl.promo_ms, false), mean(tl.pf, true), mean(tl.pf, false));
                for (size_t i = 0; i < ns; i++) fprintf(stderr, " %zu", ix[i]);
                fprintf(stderr, "\n");
            }
        }
    };

    // ---- warm runs (discarded): every configuration's kernels compiled and its pool placed once
    if (warm > 0)
        for (int ci = 0; ci < (int)cfgs.size(); ci++) {
            Timer wt;
            run_one(0, ci, warm, nullptr);
            fprintf(stderr, "abbench: warm run of %s (%s, %d tokens): %.2f s\n", cfgs[(size_t)ci].name.c_str(), convs[0].name.c_str(), warm, wt.sec());
        }
    if (lead > 0) {
        Timer wt;
        run_one(0, order[0] - 'A', lead, nullptr);
        fprintf(stderr, "abbench: lead-in run of %s (%s, %d tokens): %.2f s\n", cfgs[(size_t)(order[0] - 'A')].name.c_str(), convs[0].name.c_str(), lead, wt.sec());
    }
    // ---- the measured runs
    std::vector<AbRun> runs;
    printf("abbench: %zu configuration(s):", cfgs.size());
    for (size_t ci = 0; ci < cfgs.size(); ci++) {
        printf(" %c = %s {", (char)('A' + ci), cfgs[ci].name.c_str());
        bool first = true;
        for (auto& kv : cfgs[ci].a.kv) { printf("%s--%s %s", first ? "" : " ", kv.first.c_str(), kv.second.c_str()); first = false; }
        printf("}");
    }
    printf("; order %s x %d round(s); %d tokens; reference state: %d VRAM slots, %d RAM records\n", order.c_str(), rounds, max_new, slab_n, T.n_ram_slots());
    fflush(stdout);
    for (int vi = 0; vi < (int)convs.size(); vi++)
        for (int rd = 0; rd < rounds; rd++)
            for (int p = 0; p < (int)order.size(); p++) {
                AbRun r;
                run_one(vi, order[(size_t)p] - 'A', max_new, &r);
                r.round = rd;
                r.pos = p;
                runs.push_back(r);
                printf("abbench run: conv %s cfg %s round %d pos %d | prompt %d gen %d | %.3f tok/s %.4f ms/tok step %.4f ms prefill %.3f s | misses %llu "
                       "(%.3f per gen token, all steps %llu) read %.4f ms wait %.3f ms/tok evictions %llu promotions %llu pf_reads %llu | ids %016llx | "
                       "foreign %.2f s other %.2f s dpc %.2f s System %.2f s%s | restore %.0f ms (%d RAM, %d VRAM slots) | latency ms p50 %.3f p99 %.3f max %.3f | lookahead on %llu of %llu steps",
                       convs[(size_t)vi].name.c_str(), cfgs[(size_t)r.cfg].name.c_str(), rd + 1, p + 1, r.n_prompt, r.n_gen, r.tps, r.ms_tok, r.step_ms, r.prefill_s,
                       (unsigned long long)r.misses, r.miss_tok, (unsigned long long)r.misses_all, r.read_ms, r.wait_ms_tok, (unsigned long long)r.evictions,
                       (unsigned long long)r.promotions, (unsigned long long)r.pf_reads, (unsigned long long)r.hash, r.foreign, r.foreign_other, r.dpc, r.sysproc,
                       r.disturbed ? " DISTURBED" : "", r.restore_ms, r.restore_ram, r.restore_vram, r.lat_p50, r.lat_p99, r.lat_max, (unsigned long long)r.la_on, (unsigned long long)r.steps);
                {
                    const double n = (double)std::max<u64>(1, r.steps);
                    printf(" | ms/step: queue %.4f syncA %.4f route %.4f finish %.4f logits %.4f end %.4f launches %.1f", 1e3 * r.ph[PH_QUEUE] / n,
                           1e3 * r.ph[PH_SYNC_A] / n, 1e3 * r.ph[PH_ROUTE] / n, 1e3 * r.ph[PH_FINISH] / n, 1e3 * r.ph[PH_LOGITS] / n, 1e3 * r.ph[PH_END] / n,
                           (double)r.launches / n);
                    if (r.dh.steps || r.dh.passes)
                        printf(" | draft: %llu steps %llu wide %llu skipped %llu narrower %.0f rows, %llu passes (%llu pieces at gates, %llu at ends, %llu rows), "
                               "%llu wrong (%llu %llu %llu %llu by place) %llu returns %llu repeated", (unsigned long long)r.dh.steps, (unsigned long long)r.dh.wide, (unsigned long long)r.dh.skipped,
                               (unsigned long long)r.dh.retries, (double)r.dh.rows / (double)std::max<u64>(1, r.dh.steps), (unsigned long long)r.dh.passes,
                               (unsigned long long)r.dh.at_gate, (unsigned long long)r.dh.at_end, (unsigned long long)r.dh.full, (unsigned long long)r.dh.wrong,
                               (unsigned long long)r.dh.slot[0], (unsigned long long)r.dh.slot[1], (unsigned long long)r.dh.slot[2], (unsigned long long)r.dh.slot[3],
                               (unsigned long long)r.dh.restores, (unsigned long long)r.dh.replayed);
                    if (r.spec.seen) printf(" | mtp: %s | %s", spec_line(r.mtp, r.spec).c_str(), spec_phases(r.spec).c_str());
                    printf(" | arrivals: %zu groups of %.2f, ms between them p50 %.1f p99 %.1f max %.1f", r.arr.groups, r.arr.per_group, r.arr.p50, r.arr.p99, r.arr.max);
                    if (r.early) printf(" | early_cpu %.2f/step", (double)r.early / n);
                    if (r.tail.blocks) printf(" | tail: blocks %.2f/step experts %.2f late %.2f (%.2f blocks) too late %llu wait %.1f us", (double)r.tail.blocks / n, (double)r.tail.pairs / n,
                                              (double)r.tail.late_pairs / n, (double)r.tail.late_blocks / n, (unsigned long long)r.tail.given_up, r.tail.wait_us / n);
                    {
                        const gpu::GraphStats g = gpu::graph_stats();        // of the process
                        if (g.launched) printf(" | graphs %llu built, %llu dropped, launched %llu times, %llu kernels alone", (unsigned long long)g.built, (unsigned long long)g.dropped, (unsigned long long)g.launched, (unsigned long long)g.single);
                    }
                    if (r.mix0 > 0) printf(" | block 0 from the table %.1f %%", 100 * r.mix0);
                    if (r.bell.gates) {
                        const EngineStats::BellStats& bs = r.bell;
                        printf(" | bell: gates %.2f/step given_up %llu wait %.1f us/step (<2/<5/<20/<50/<200/<1000/>=1000 us: %llu %llu %llu %llu %llu %llu %llu) "
                               "queue %.1f release %.2f us/gate faults %llu",
                               (double)bs.gates / n, (unsigned long long)bs.given_up, bs.spin_us / n, (unsigned long long)bs.hist[0], (unsigned long long)bs.hist[1],
                               (unsigned long long)bs.hist[2], (unsigned long long)bs.hist[3], (unsigned long long)bs.hist[4], (unsigned long long)bs.hist[5],
                               (unsigned long long)bs.hist[6], bs.queue_us / (double)bs.gates, bs.release_us / (double)bs.gates, (unsigned long long)bs.faults);
                    }
                }
                if (r.gap.blocks) {
                    const double n = (double)std::max<u64>(1, r.steps);
                    auto av = [](double s, u64 k) { return k ? s / (double)k : 0.0; };
                    printf(" | gap: blocks %.2f late %.2f idle_before %.1f (late %.1f) post %.1f idle_after %.1f delay %.1f us/step; flush us: wait %.1f "
                           "experts %.1f early %.1f",
                           (double)r.gap.blocks / n, (double)r.gap.late / n, r.gap.idle_before_us / n, r.gap.idle_before_late_us / n, r.gap.post_us / n,
                           r.gap.idle_after_us / n, r.gap.host_delay_us / n, av(r.gap.flush_wait_us, r.gap.n_flush_wait),
                           av(r.gap.flush_experts_us, r.gap.n_flush_experts), av(r.gap.flush_early_us, r.gap.n_flush_early));
                }
                printf("\n");
                fflush(stdout);
            }

    // ---- summary
    printf("\nabbench summary (runs with more than %.2f CPU-seconds of other processes left out: DISTURBED)\n", max_foreign);
    for (int vi = 0; vi < (int)convs.size(); vi++) {
        std::set<u64> hs;
        for (const AbRun& r : runs) if (r.conv == vi) hs.insert(r.hash);
        printf("  %s: %zu distinct generated-ids hash(es):", convs[(size_t)vi].name.c_str(), hs.size());
        for (u64 x : hs) printf(" %016llx", (unsigned long long)x);
        printf("\n");
    }
    for (int ci = 0; ci < (int)cfgs.size(); ci++) {
        std::vector<double> ms, tps, mt;
        int dist = 0;
        for (const AbRun& r : runs) {
            if (r.cfg != ci) continue;
            if (r.disturbed) { dist++; continue; }
            ms.push_back(r.ms_tok);
            tps.push_back(r.tps);
            mt.push_back(r.miss_tok);
        }
        if (ms.empty()) { printf("  %c %s: no undisturbed run (%d disturbed)\n", 'A' + ci, cfgs[(size_t)ci].name.c_str(), dist); continue; }
        printf("  %c %s: %zu runs (%d disturbed): ms per generated token median %.4f (min %.4f, max %.4f); tokens/s median %.3f; misses per generated "
               "token median %.3f (min %.3f, max %.3f)\n", 'A' + ci, cfgs[(size_t)ci].name.c_str(), ms.size(), dist, median_of(ms),
               *std::min_element(ms.begin(), ms.end()), *std::max_element(ms.begin(), ms.end()), median_of(tps), median_of(mt),
               *std::min_element(mt.begin(), mt.end()), *std::max_element(mt.begin(), mt.end()));
        for (int vi = 0; vi < (int)convs.size(); vi++) {
            std::vector<double> m2;
            std::set<u64> mis;
            for (const AbRun& r : runs) if (r.cfg == ci && r.conv == vi && !r.disturbed) { m2.push_back(r.ms_tok); mis.insert(r.misses_all); }
            if (m2.empty()) continue;
            printf("      %s: ms per token median %.4f (min %.4f, max %.4f), misses over all steps:", convs[(size_t)vi].name.c_str(), median_of(m2),
                   *std::min_element(m2.begin(), m2.end()), *std::max_element(m2.begin(), m2.end()));
            for (u64 x : mis) printf(" %llu", (unsigned long long)x);
            printf("\n");
        }
    }
    // paired differences against A: inside every block (conversation, round), each run of another configuration is paired
    // with the nearest run of A (the earlier one on a tie), each A run used at most once per configuration
    for (int ci = 1; ci < (int)cfgs.size(); ci++) {
        std::vector<double> d;
        for (int vi = 0; vi < (int)convs.size(); vi++)
            for (int rd = 0; rd < rounds; rd++) {
                std::vector<const AbRun*> blk;
                for (const AbRun& r : runs) if (r.conv == vi && r.round == rd) blk.push_back(&r);
                std::vector<char> used(blk.size(), 0);
                for (size_t i = 0; i < blk.size(); i++) {
                    if (blk[i]->cfg != ci) continue;
                    int best = -1;
                    for (size_t j = 0; j < blk.size(); j++) {
                        if (blk[j]->cfg != 0 || used[j]) continue;
                        const long dj = std::labs((long)j - (long)i);
                        if (best < 0 || dj < std::labs((long)best - (long)i)) best = (int)j;
                    }
                    if (best < 0) continue;
                    used[(size_t)best] = 1;
                    const AbRun* pa = blk[(size_t)best];
                    if (pa->disturbed || blk[i]->disturbed) continue;
                    d.push_back(blk[i]->ms_tok - pa->ms_tok);
                }
            }
        if (d.empty()) { printf("  %c - A: no undisturbed pair\n", 'A' + ci); continue; }
        double mean = 0;
        int neg = 0;
        for (double x : d) { mean += x; neg += x < 0; }
        mean /= (double)d.size();
        printf("  %c - A (%s - %s): paired difference, ms per generated token: median %+.4f (min %+.4f, max %+.4f), mean %+.4f; %zu pairs, %d negative\n",
               'A' + ci, cfgs[(size_t)ci].name.c_str(), cfgs[0].name.c_str(), median_of(d), *std::min_element(d.begin(), d.end()),
               *std::max_element(d.begin(), d.end()), mean, d.size(), neg);
    }
    fflush(stdout);
    // leave the tiers as they were at the start (abbench never writes the usage file)
    E.reset();
    T.promote_drain();
    T.prefetch_wait();
    return 0;
}

// one stderr line: how many MoE blocks went through the doorbell since the statistics were reset (commands that print no
// time breakdown)
static void bell_note(const Engine& e, const EngineStats& st, const char* what) {
    if (!e.options().bell) { fprintf(stderr, "doorbell (%s): off\n", what); return; }
    fprintf(stderr, "doorbell (%s): %llu gated MoE blocks, %llu gave up, %llu injected faults\n", what, (unsigned long long)st.bell.gates,
            (unsigned long long)st.bell.given_up, (unsigned long long)st.bell.faults);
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
        bell_note(*s.eng, s.eng->stats(), "check");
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
            bell_note(*s.eng, s.eng->stats(), "check, untraced passes");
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
    FILE* f = open_path(a.str("out"), L"wb");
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
    bell_note(*s.eng, s.eng->stats(), "logits");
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
        FILE* f = open_path(path, L"rb");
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
    if (T.usage_path().empty()) die("nc usage: %s could not be read, so nothing was added to it: try again", to.usage_path.c_str());
    T.save_usage();
    printf("usage: %zu conversation(s), %llu tokens added; %s now holds %llu conversations (%llu before)\n", files,
           (unsigned long long)(evals / (u64)c.n_moe), to.usage_path.c_str(), (unsigned long long)T.conversations(), (unsigned long long)conv0);
    return 0;
}

// nc topics --rlogs a.rlog,... --out FILE : a library of routings (src/tier/topics.h)
static int cmd_topics(const Args& a) {
    if (!a.has("rlogs") || !a.has("out")) die("nc topics needs --rlogs FILE[,FILE...] and --out FILE");
    Checkpoint ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    if (ck.cfg.n_moe <= 0) die("nc topics: the model has no MoE block");
    CpuExperts cpu(ck.cfg, 1);
    TierOptions to;
    to.ram_bytes = (size_t)ck.cfg.top_k * ((expert_bytes(ck.cfg) + 63) & ~(size_t)63);
    to.lock_memory = false;
    to.verbose = !a.has("quiet");
    Tiers T(ck, nullptr, cpu, to);
    return topics::make_library(ck.cfg, T.identity(), split(a.str("rlogs"), ','), a.str("out"));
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
        const u64 f = (u64)(gpu::vram_phys_on() ? gpu::vram_phys_free() : gpu::mem_free());      // (cuMemGetInfo reads 0 when the slab is past the budget)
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
    // any thread: one consistent publication; false before the first one
    bool read(u64 val[N], bool& vk) const {
        for (int tries = 0;; tries++) {
            const u64 q1 = seq.load(std::memory_order_acquire);
            if (q1 == 0) return false;
            if (q1 & 1) { if (tries > 1000) return false; std::this_thread::yield(); continue; }
            for (int i = 0; i < N; i++) val[i] = v[i].load(std::memory_order_relaxed);
            vk = vram_pub.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq.load(std::memory_order_relaxed) == q1) return true;
            if (tries > 1000) return false;
        }
    }
    // any thread: the tier counters of /metrics ("" without tiers or before the first publication)
    std::string metrics() const {
        u64 val[N];
        bool vk = false;
        if (!tiers || !read(val, vk)) return std::string();
        std::string o;
        auto one = [&](const char* name, const char* help, u64 n) {
            o += strf("# HELP %s %s\n# TYPE %s counter\n%s %llu\n", name, help, name, name, (unsigned long long)n);
        };
        one("nc_expert_lookups_total", "Expert lookups", val[LOOKUPS]);
        one("nc_vram_hits_total", "Expert lookups served from VRAM", val[VRAM_HITS]);
        one("nc_ram_hits_total", "Expert lookups served from RAM", val[RAM_HITS]);
        one("nc_ssd_loads_total", "Expert lookups that waited for the SSD", val[SSD_LOADS]);
        one("nc_ssd_bytes_read_total", "Expert bytes read from the SSD", val[SSD_BYTES]);
        return o;
    }
    // any thread: the JSON object of /health "engine" ("" until the first publication)
    std::string json() const {
        u64 val[N];
        bool vk = false;
        if (!read(val, vk)) return std::string();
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
    struct CachedImage {
        u64 hash = 0;
        vision::EncodedImage enc;
        u64 last_used = 0;
    };
    Session& s;
    LiveStats* live = nullptr;    // /health statistics (may be null)
    const Tekken& tok;
    std::string id;
    std::unique_ptr<vision::VisionEncoder> vision;
    std::vector<CachedImage> img_cache;   // LRU cache of encoded images (up to 16, and at most kImgCacheBytes)
    u64 img_clock = 0;
    u64 img_pin = 0;                      // entries used after this clock value belong to the current request
    static constexpr size_t kImgCacheBytes = (size_t)256 << 20;
    std::vector<int> held;        // exactly the ids the engine has consumed since its last reset
    std::vector<u64> held_sig;    // parallel to held: 0 for text tokens, image-patch signature for [IMG] tokens
    std::vector<FeedSeg> held_feed;      // how they were fed (token steps or passes): an exact replay repeats it
    // the conversation the state belongs to: the messages of the last request and the answer after them (calls: raw name
    // and arguments; hidden: include_reasoning:false, its reasoning was not sent). eos = the answer is complete.
    SavedConv last;
    // A13 / A14: the files. build = the running build (version.h build_json; "" while loading), under pub_mu.
    SnapshotStore snaps;
    PromptCache cache;
    std::string build;
    internals::Store recordings;  // <data>\internals: "internals" with output "file"
    long long saved_len = 0;      // tokens of the state that a file already holds (autosave: growth since then)
    bool incog = false;           // the state holds an incognito request: it is never written to the disk
    // A11: the answer that the last request cut by length, as the engine still holds it (held = everything but the
    // pending token). Immutable once made; the next chat request takes it (whatever that request is).
    struct Cut {
        std::vector<ChatMessage> msgs;    // the conversation before the answer (image bytes stripped)
        std::string effort, tools_json, content, reasoning;   // content / reasoning: the whole answer so far, as sent
        bool hidden = false;              // its reasoning was not sent (include_reasoning:false)
        int pending = -1;                 // the last sampled token, not fed
        Sampler smp{SamplerParams{}};     // its random state
        OutputParser parser;
        std::vector<int> gen_ids;         // every generated id of the answer (pending included)
        int reasoning_tokens = 0;
        u64 seed = 0;
        bool seeded = false;              // the first request had a seed
        bool reproducible = false;
        explicit Cut(const Tekken& t) : parser(t) {}
    };
    std::shared_ptr<const Cut> cut;
    // The state before the last token of the last prompt, in RAM. After Stop, a stop string or for a new try, the engine goes back to
    // it instead of reading the conversation again: what it was fed since then is text the client may never have received, and the
    // recurrent state cannot be rolled back. Good while the engine's sequence begins with it; drop_state() forgets it.
    struct Mark {
        std::vector<ChatMessage> msgs;    // the conversation the prompt was made of (image bytes stripped)
        std::string effort, tools_json;
        int n = 0, next = -1;             // held[0 .. n) is the state; next = the prompt's last token
        std::vector<FeedSeg> feed;
    };
    static constexpr size_t kMarkMin = 256;       // a shorter prompt is read again as quickly
    std::shared_ptr<const Mark> mark;
    std::vector<f32> mark_state;                  // Engine::state_save (engine thread)
    // The marks of earlier turns, by rising position, all below `mark` (--restore-points): a request that changes or drops the last
    // turns (an agent that rewrites its history, an edited question, a branch) goes back to the latest one it still contains. They
    // stay good as long as the engine's sequence begins with them: a way back drops the later ones, drop_state() all of them.
    struct Point { std::shared_ptr<const Mark> mark; std::vector<f32> state; };
    std::vector<Point> points;
    int max_points = 4;
    // before a mark at `n` replaces the one in use
    void keep_mark(int n) {
        if (max_points > 0 && mark && mark->n < n) {
            points.push_back({std::move(mark), std::move(mark_state)});
            mark_state.clear();
            if (points.size() > (size_t)max_points) {
                std::vector<int> at;
                for (const Point& p : points) at.push_back(p.mark->n);
                const size_t k = restore_point_to_drop(at, n);
                mark_state.swap(points[k].state);          // its memory is used again
                points.erase(points.begin() + (ptrdiff_t)k);
            }
        }
        mark.reset();
    }
    // the marked conversation again, alone (another try) or followed by its answer and any further messages
    static bool mark_matches(const ChatRequest& r, const Mark& m) { return asks_again(r, m.msgs, m.effort, m.tools_json); }
    static bool asks_again(const ChatRequest& r, const std::vector<ChatMessage>& msgs, const std::string& effort, const std::string& tools_json) {
        const size_t n = msgs.size();
        if (r.forced || r.reasoning_effort != effort || r.tools_json != tools_json || r.messages.size() < n) return false;
        if (r.messages.size() > n && r.messages[n].role != "assistant") return false;
        return std::equal(msgs.begin(), msgs.end(), r.messages.begin(), same);
    }
    // max_tokens of a request that gives none (--max-tokens; 0 = by itself): room for a long thought and the answer after it,
    // at most half of the context, so that the conversation can go on
    int default_max = 0;
    static int auto_max(int ctx) { return std::min(32768, std::max(2048, ctx / 2)); }
    EngineGenerator(Session& s_, const Tekken& t, std::string i) : s(s_), tok(t), id(std::move(i)) {}
    GeneratorInfo info() const override {           // also before the model is loaded (nc serve answers while it loads)
        GeneratorInfo g;
        g.model_id = id;
        g.context_length = s.eng ? s.eng->options().max_ctx : 0;
        g.default_max_tokens = default_max > 0 ? default_max : auto_max(g.context_length);
        g.default_min_p = 0.005f;
        g.vision = vision != nullptr;
        return g;
    }
    std::string check(const ChatRequest& r) const override {
        if (r.cont && !r.messages.empty()) {
            // A11: the partial answer may be empty (include_reasoning:false and cut while still thinking)
            const ChatMessage& a = r.messages.back();
            if (a.role == "assistant" && a.content.empty() && a.reasoning.empty() && a.tool_calls.empty()) {
                std::vector<ChatMessage> msgs = strip_images(r.messages);
                msgs.back().content = "-";
                return chat_error(msgs, r.reasoning_effort);
            }
        }
        return chat_error(r.messages, r.reasoning_effort);
    }
    static bool same_parts(const std::vector<ContentPart>& a, const std::vector<ContentPart>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i].kind != b[i].kind) return false;
            if (a[i].kind == ContentPart::TEXT) { if (a[i].text != b[i].text) return false; }
            else {
                const size_t sa = a[i].image.empty() ? (size_t)strtoull(a[i].text.c_str(), nullptr, 10) : a[i].image.size();
                const size_t sb = b[i].image.empty() ? (size_t)strtoull(b[i].text.c_str(), nullptr, 10) : b[i].image.size();
                if (a[i].hash != b[i].hash || a[i].mime != b[i].mime || sa != sb) return false;
            }
        }
        return true;
    }
    static bool same(const ChatMessage& a, const ChatMessage& b) {
        return a.role == b.role && a.content == b.content && a.reasoning == b.reasoning && same_parts(a.parts, b.parts) &&
               same_calls(a.tool_calls, b.tool_calls);
    }
    // The message-level continuation (1.1.0, extended by A6): the request is the previous conversation + the answer we
    // produced (same content, reasoning and tool calls; call ids are not compared; with calls, the content is compared
    // stripped, since the server sends null for white space) + EITHER one user message OR one or more tool messages.
    // A10: after include_reasoning:false, the assistant message may come without its reasoning (hidden).
    static bool extends_last(const ChatRequest& r, const SavedConv& c, bool have_state) {
        const size_t n = c.msgs.size();
        if (r.cont || !have_state || !extends_saved(r, c)) return false;
        if (r.messages[n + 1].role == "user") return r.messages.size() == n + 2;
        for (size_t i = n + 1; i < r.messages.size(); i++) if (r.messages[i].role != "tool") return false;
        return true;
    }
    // A13 / A14: the request is the saved conversation + its answer + ANY further messages (an older saved state of the
    // same conversation): the state goes on with EOS and the messages after that answer. Effort and tools must be equal.
    static bool extends_saved(const ChatRequest& r, const SavedConv& c) {
        const size_t n = c.msgs.size();
        if (!c.eos || r.reasoning_effort != c.effort || r.tools_json != c.tools_json || r.messages.size() < n + 2) return false;
        const ChatMessage& a = r.messages[n];
        if (a.role != "assistant" || !(a.reasoning == c.reasoning || (c.hidden && a.reasoning.empty())) || !same_calls(a.tool_calls, c.calls)) return false;
        // white space at the ends is not compared: null comes back for white space, and some programs trim the answers they keep
        if (strip_space(a.content) != strip_space(c.content)) return false;
        const std::string& next = r.messages[n + 1].role;
        if (next != "user" && !(next == "tool" && !c.calls.empty())) return false;
        return std::equal(c.msgs.begin(), c.msgs.end(), r.messages.begin(), same);
    }
    // A11 state path: "continue" of exactly the cut answer (same conversation, effort, tools; the partial answer as sent)
    // (an answer cut inside a character ends with U+FFFD, as in 1.1.0; the client may drop it, since the continuation
    // starts with the whole character)
    static bool same_cut_text(const std::string& got, const std::string& sent) { return got == sent || got + "\xEF\xBF\xBD" == sent; }
    static bool cut_matches(const ChatRequest& r, const Cut& c) {
        if (!r.cont || r.messages.size() != c.msgs.size() + 1 || r.reasoning_effort != c.effort || r.tools_json != c.tools_json) return false;
        const ChatMessage& a = r.messages.back();
        if (a.role != "assistant" || !a.parts.empty() || !a.tool_calls.empty() || !same_cut_text(a.content, c.content)) return false;
        if (!(same_cut_text(a.reasoning, c.reasoning) || (c.hidden && a.reasoning.empty()))) return false;
        return std::equal(c.msgs.begin(), c.msgs.end(), r.messages.begin(), same);
    }
    static std::vector<ChatMessage> strip_images(std::vector<ChatMessage> msgs) {     // keep hash + size, not the bytes
        for (ChatMessage& lm : msgs)
            for (ContentPart& lp : lm.parts)
                if (lp.kind == ContentPart::IMAGE) {
                    const size_t sz = lp.image.size();
                    lp.image.clear();
                    lp.image.shrink_to_fit();
                    lp.text = std::to_string(sz);
                }
        return msgs;
    }
    static u64 ids_hash(const int* p, size_t n, u64 h = 0xCBF29CE484222325ull) {     // FNV-1a 64 over 4 LE bytes per id
        for (size_t i = 0; i < n; i++)
            for (int b = 0; b < 4; b++) { h ^= (u64)(((u32)p[i] >> (8 * b)) & 0xFF); h *= 0x100000001B3ull; }
        return h;
    }
    // ---- A13 / A14: saved states. state_key: the key of the first n ids (sessions.h): their hash, continued over the
    // (index, signature) pairs of image tokens.
    static u64 state_key(const std::vector<int>& ids, const std::vector<u64>& sig, size_t n) {
        u64 h = ids_hash(ids.data(), n);
        for (size_t i = 0; i < n && i < sig.size(); i++)
            if (sig[i]) { const u64 p[2] = {(u64)i, sig[i]}; h = fnv64(p, 16, h); }
        return h;
    }
    static std::string hex16(u64 v) { return strf("%016llx", (unsigned long long)v); }
    std::string build_now() const { std::lock_guard<std::mutex> g(pub_mu); return build; }
    void rewind_to_point(size_t k) {              // points[k] is the mark then; the later ones are gone
        mark = std::move(points[k].mark);
        mark_state.swap(points[k].state);
        points.resize(k);
        rewind_to_mark();
    }
    // After a rewind to the mark: what is known of the state ends there too.
    void rewind_to_mark() {
        const size_t n = (size_t)mark->n;
        s.eng->rewind(mark_state, mark->n);
        held.resize(n);
        held_sig.resize(n);
        held_feed = mark->feed;
        saved_len = std::min(saved_len, (long long)n);
    }
    // The longest cache entry of more than `more_than` tokens that the request extends: by its ids (by_msgs false), or as
    // an earlier turn of the same conversation (by_msgs true, conv = that turn). Any thread: files and const data only.
    struct CacheHit { bool ok = false, by_msgs = false; CacheEntry e; SavedConv conv; };
    CacheHit find_cached(const ChatRequest& r, const std::vector<int>& ids, const std::vector<u64>& sig, size_t more_than) const {
        CacheHit h;
        if (!cache.enabled()) return h;
        std::vector<CacheEntry> es = cache.entries();
        const std::string bk = build_key(build_now());
        std::sort(es.begin(), es.end(), [](const CacheEntry& a, const CacheEntry& b) { return a.tokens > b.tokens; });
        std::map<long long, std::string> keys;       // prefix keys of the request, one pass over its ids
        const bool img = std::any_of(sig.begin(), sig.end(), [](u64 v) { return v != 0; });
        for (const CacheEntry& e : es) if (e.tokens < (long long)ids.size()) keys[e.tokens];
        {
            u64 hh = FNV64_INIT;
            size_t at = 0;
            for (auto& k : keys) {
                if (img) { k.second = hex16(state_key(ids, sig, (size_t)k.first)); continue; }
                hh = ids_hash(ids.data() + at, (size_t)k.first - at, hh);
                at = (size_t)k.first;
                k.second = hex16(hh);
            }
        }
        std::vector<u64> ch;
        for (const CacheEntry& e : es) {
            if (e.tokens <= (long long)more_than) break;
            if (e.build != bk || bk.empty()) continue;
            if (auto k = keys.find(e.tokens); k != keys.end() && k->second == e.key) { h.ok = true; h.e = e; return h; }
            if (e.conv.empty() || e.n_msgs < 0 || (size_t)e.n_msgs + 2 > r.messages.size()) continue;
            if (ch.empty()) ch = conv_hashes(r.reasoning_effort, r.tools_json, r.messages);
            SideInfo si;
            if (hex16(ch[(size_t)e.n_msgs]) != e.conv || !side_read(cache.path(e.key) + ".json", si, true) || !extends_saved(r, si.conv)) continue;
            h.ok = h.by_msgs = true;
            h.e = e;
            h.conv = std::move(si.conv);
            return h;
        }
        return h;
    }
    void drop_state() { held.clear(); held_sig.clear(); held_feed.clear(); last = SavedConv(); cut.reset(); mark.reset(); points.clear(); saved_len = 0; incog = false; }
    // Saves the state the engine holds as path + path.json (engine thread) and fills in si. "" or an error.
    std::string save_state(const std::string& path, SideInfo& si) {
        Timer t;
        SamplerParams sp;
        sp.min_p = 0.005f;
        ConvState cs;
        cs.pending_prompt = !si.conv.eos;         // nc run --load-session: no EOS before the next turn of an open state
        SessionMeta m;
        m.pos = s.eng->pos();
        if ((int)held.size() != m.pos) die("session save: %zu ids recorded for position %d (internal error)", held.size(), m.pos);
        m.tokens.assign(held.begin(), held.end());
        std::string sg;
        for (size_t i = 0; i < held_sig.size(); i++) if (held_sig[i]) sg += strf("%zu,%llx;", i, (unsigned long long)held_sig[i]);
        std::string x = session_extra(si.conv.effort, !si.conv.msgs.empty() && si.conv.msgs[0].role == "system" ? si.conv.msgs[0].content : "", sp, cs);
        x.resize(x.find_last_of('}'));
        x += ",\"sig\":\"" + sg + "\",\"feed\":\"" + feed_text(held_feed) + "\"}";
        m.extra.assign(x.begin(), x.end());
        std::string err;
        SessionStats st;
        if (!session_save_engine(s, path, m, &st, &err)) return err;
        si.created = (long long)std::time(nullptr);
        si.tokens = (long long)held.size();
        si.bytes = st.file_bytes;
        si.effort = si.conv.effort;
        si.build = build;
        si.ids_hash = hex16(ids_hash(held.data(), held.size()));
        si.key = hex16(state_key(held, held_sig, held.size()));
        if (!write_file_atomic(path + ".json", side_json(si, true))) return "cannot write the sidecar " + path + ".json";
        if (s.eng->options().verbose)
            fprintf(stderr, "serve: saved %lld tokens, %.1f MB in %.0f ms: %s\n", si.tokens, si.bytes / 1048576.0, t.ms(), path.c_str());
        return "";
    }
    // Replaces the state by a saved one; the loaded ids must have the key the sidecar gives. "" or an error (the state is
    // then the previous one, when the file was refused before it was touched, or empty).
    std::string load_state(const std::string& path, bool verify, const std::string& key, const SavedConv& conv) {
        Timer t;
        ConvState cs;
        SessionMeta m;
        SessionStats st;
        std::string err;
        bool kept = false;
        if (!session_load_conv(s, path, verify, cs, m, &st, &err, &kept)) {
            if (!kept) drop_state();
            return err;
        }
        drop_state();
        held = std::move(cs.fed);
        held_sig.assign(held.size(), 0);
        const std::string_view x((const char*)m.extra.data(), m.extra.size());
        long long fed_n = 0;
        if (!x.empty() && json_validate(x).empty()) {
            const Json j = Json::parse(x.data(), x.size());
            if (j.is_object() && feed_parse(j.string_or("feed", ""), held_feed)) for (const FeedSeg& f : held_feed) fed_n += f.n;
            const std::string sg = j.is_object() ? j.string_or("sig", "") : "";
            for (const char* p = sg.c_str(); *p;) {
                char* e = nullptr;
                const size_t i = (size_t)strtoull(p, &e, 10);
                if (*e != ',') break;
                const u64 v = strtoull(e + 1, &e, 16);
                if (*e != ';' || i >= held_sig.size()) break;
                held_sig[i] = v;
                p = e + 1;
            }
        }
        if (fed_n != (long long)held.size()) { held_feed.clear(); feed_add(held_feed, '?', (int)held.size()); }
        if (!key.empty() && hex16(state_key(held, held_sig, held.size())) != key) {
            s.eng->reset();
            drop_state();
            return "the state does not match its sidecar";
        }
        last = conv;
        saved_len = (long long)held.size();
        if (s.eng->options().verbose)
            fprintf(stderr, "serve: loaded %zu tokens, %.1f MB in %.0f ms: %s\n", held.size(), st.file_bytes / 1048576.0, t.ms(), path.c_str());
        return "";
    }
    u64 state_bytes(size_t tokens) const {        // the file size of a state of that many tokens (+ room for its sidecar)
        std::vector<gpu::AttCore*> att = s.eng->attn_cores();
        if (MtpDraft* mt = s.eng->mtp()) att.push_back(mt->core());
        return session_file_bytes(s.eng->gdp_cores(), att, (int)tokens, tokens, 4096) + ((u64)1 << 20);
    }
    // A14: the held state becomes an entry. "saved" | "exists" | "too_short" | "failed"
    const char* cache_state(const SavedConv& conv) {
        if ((long long)held.size() < (long long)cache.min_tokens()) return "too_short";
        const std::string key = hex16(state_key(held, held_sig, held.size()));
        saved_len = (long long)held.size();        // also after a failure: not tried again at every answer
        for (const CacheEntry& x : cache.entries())
            if (x.key == key && x.build == build_key(build) && (!conv.eos || !x.conv.empty())) { cache.touch(key); return "exists"; }
        std::string err = cache.make_room(state_bytes(held.size()));
        SideInfo si;
        si.conv = conv;
        if (err.empty()) err = save_state(cache.path(key), si);
        if (!err.empty()) { fprintf(stderr, "warning: prompt cache: state not saved: %s\n", err.c_str()); return "failed"; }
        CacheEntry e;
        e.key = key;
        e.tokens = si.tokens;
        e.bytes = si.bytes + side_json(si, true).size();
        e.build = build_key(build);
        if (conv.eos) {
            e.conv = hex16(conv_hashes(conv.effort, conv.tools_json, conv.msgs).back());
            e.n_msgs = (int)conv.msgs.size();
        }
        cache.add(e);
        return "saved";
    }
    void idle() override {        // A14 autosave: the client has its answer and nobody waits
        const long long n = (long long)held.size(), mn = cache.min_tokens();
        if (incog || !held_by_client || !cache.enabled() || n < mn || n - saved_len < mn || !(last.eos || cut)) return;
        cache_state(last);
    }
    // ---- /api/sessions, /api/prompt-cache
    bool can_sessions() const override { return snaps.enabled(); }
    bool can_prompt_cache() const override { return cache.enabled(); }
    bool session_name_ok(const std::string& n) const override { return snaps.enabled() && SnapshotStore::valid_name(n); }
    void sessions_list(ApiReply& a) override {
        if (!snaps.enabled()) return a.fail(501, "snapshots are off on this server (--sessions-gb 0)", "not_implemented");
        a.body = snaps.list_json(build_now());
    }
    void session_read(const std::string& name, ApiReply& a) override {
        SideInfo si;
        if (!snaps.exists(name)) return a.fail(404, "no snapshot has this name", "not_found", "name");
        if (!side_read(snaps.path(name) + ".json", si, true)) return a.fail(500, "the sidecar of this snapshot is missing or unreadable");
        si.name = name;
        a.body = side_json(si, true);
    }
    void session_delete(const std::string& name, ApiReply& a) override {
        bool existed = false;
        const bool ok = snaps.remove(name, existed);
        if (!existed) return a.fail(404, "no snapshot has this name", "not_found", "name");
        if (!ok) return a.fail(409, "the snapshot is in use; retry in a moment", "session_busy", "name");
        a.body = "{\"deleted\":true,\"name\":\"" + name + "\"}";
    }
    void prompt_cache(bool wipe, ApiReply& a) override {
        a.body = wipe ? strf("{\"deleted\":%d}", cache.clear()) : cache.json();
    }
    void session_save(const SessionSave& q, TokenSink& sink, ApiReply& a) override {
        struct Publish { EngineGenerator& g; ~Publish() { g.publish_state(); } } publish{*this};
        if (snaps.exists(q.name) && !q.overwrite) return a.fail(409, "a snapshot with this name exists (send \"overwrite\": true to replace it)", "name_taken", "name");
        std::vector<int> ids;
        if (q.from_messages) {
            SoftErrors soft;
            ids = build_prompt(tok, q.prompt.messages, q.prompt.reasoning_effort, q.prompt.tools_json);
            if ((int)ids.size() >= s.eng->options().max_ctx)
                return a.fail(400, strf("the messages have %zu tokens, the context %d", ids.size(), s.eng->options().max_ctx), "context_length_exceeded", "messages");
        } else if (held.empty()) return a.fail(409, "the engine holds no conversation to save", "no_state");
        else if (incog) return a.fail(409, "the engine holds an incognito conversation: it is not saved", "incognito");
        const u64 need = state_bytes(q.from_messages ? ids.size() : held.size()), used = snaps.used(q.name);
        if (used + need > snaps.quota())
            return a.fail(507, strf("%.2f GB more would exceed the quota of the snapshots (%.2f of %.2f GB used; --sessions-gb)", need / 1e9, used / 1e9, snaps.quota() / 1e9),
                          "storage_quota");
        if (!snaps.make_dir()) return a.fail(500, "cannot create the folder of the snapshots");
        const u64 fr = disk_free_bytes(snaps.dir());
        if (fr && fr < need + ((u64)1 << 30)) return a.fail(507, "not enough free space on the disk", "storage_quota");
        SideInfo si;
        si.name = q.name;
        si.title = q.title;
        si.sources_json = q.sources_json;
        if (q.from_messages && !feed_prefix(q.prompt, ids, sink)) return;        // cancelled
        si.conv = last;
        if (const std::string e = save_state(snaps.path(q.name), si); !e.empty()) return a.fail(500, "the snapshot could not be saved: " + e);
        a.status = 201;
        a.body = side_json(si, false);
    }
    // Another program holds the VRAM that the context needs: a clear refusal, and the server goes on.
    static void no_room(TokenSink& sink, const std::string& why) {
        fprintf(stderr, "serve: request refused: %s\n", why.c_str());
        sink.error(503, why + ". Close the program that uses the graphics card, or start a new conversation, then try again.", "context_vram_unavailable");
    }
    // Feeds every id of a rendered prompt prefix (A13 "messages"): what the engine or the prompt cache holds of it is reused.
    bool feed_prefix(const ChatRequest& r, const std::vector<int>& ids, TokenSink& sink) {
        Engine& eng = *s.eng;
        const std::vector<u64> sig(ids.size(), 0);
        auto held_len = [&]() -> size_t {
            return !held.empty() && held.size() <= ids.size() && held_sig.size() == held.size() && std::equal(held.begin(), held.end(), ids.begin()) &&
                   std::equal(held_sig.begin(), held_sig.end(), sig.begin()) ? held.size() : 0;
        };
        size_t from = held_len();
        if (from == 0) {                             // the document takes the place of the conversation in the engine
            park_client(false);
            from = held_len();
        }
        if (from < ids.size())
            if (const CacheHit h = find_cached(r, ids, sig, from); h.ok && !h.by_msgs && eng.can_hold((int)h.e.tokens)) {
                if (load_state(cache.path(h.e.key), false, h.e.key, SavedConv()).empty()) cache.touch(h.e.key);
                else cache.drop(h.e.key);
                from = held_len();
            }
        cut.reset();
        last = SavedConv();
        if (from == 0) { eng.reset(); drop_state(); }
        const int total = (int)ids.size(), cached = (int)from, n = total - cached;
        sink.counts(total, cached, 0, 0, 0);
        if (g_ing.pass_for(n)) {
            IngestOptions io = g_ing.io;
            io.cancel = [&sink] { return sink.cancelled(); };
            io.progress = [&](int b, int nb) { sink.counts(total, cached, (int)((long long)(n - 1) * b / nb), 0, 0); };
            IngestStats ist;
            const int got = eng.ingest(ids.data() + from, n, io, &ist);
            if (got < 0) { drop_state(); if (!sink.cancelled()) no_room(sink, ist.note); return false; }
            if (got == n) {
                feed_add(held_feed, 'p', n);
                held.insert(held.end(), ids.begin() + (long long)from, ids.end());
                from += (size_t)n;
            } else warn_ingest_refused(ist);
        }
        if (std::string why; !eng.can_hold(total, &why)) { held_sig.assign(held.size(), 0); no_room(sink, why); return false; }
        for (; from < ids.size(); from++) {
            if (sink.cancelled()) { held_sig.assign(held.size(), 0); return false; }
            eng.step(ids[from], false);
            feed_add(held_feed, 's', 1);
            held.push_back(ids[from]);
            sink.counts(total, cached, (int)from + 1 - cached, 0, 0);
        }
        held_sig.assign(held.size(), 0);
        incog = false;
        last.msgs = r.messages;
        last.effort = r.reasoning_effort;
        last.tools_json = r.tools_json;
        return true;
    }
    void session_load(const std::string& name, TokenSink&, ApiReply& a) override {
        struct Publish { EngineGenerator& g; ~Publish() { g.publish_state(); } } publish{*this};
        Timer t;
        SideInfo si;
        if (!snaps.exists(name)) return a.fail(404, "no snapshot has this name", "not_found", "name");
        if (!side_read(snaps.path(name) + ".json", si, true) || !same_build(si.build, build))
            return a.fail(409, "the snapshot was made by another build, checkpoint or --kv mode", "session_incompatible", "name");
        if (si.tokens >= s.eng->options().max_ctx)
            return a.fail(400, strf("the snapshot has %lld tokens, the context %d", si.tokens, s.eng->options().max_ctx), "context_length_exceeded", "name");
        park_client(false);
        if (const std::string e = load_state(snaps.path(name), true, si.key, si.conv); !e.empty()) return a.fail(500, "the snapshot could not be loaded: " + e);
        held_by_client = true;
        a.body = "{\"name\":\"" + name + strf("\",\"tokens\":%zu,\"load_ms\":%.0f}", held.size(), t.ms());
    }
    // ---- one conversation put aside (--put-aside): before a job, a replay (src/runs) or an unrelated request of a client (a
    // title, tags, another chat) takes the engine, the conversation of the user is written to one file (its text is in it:
    // AsideFile in sessions.h deletes it, after --put-aside-minutes at the latest). The next request that continues it reads
    // the file instead of the whole conversation again.
    AsideFile park;
    struct ParkDrop { AsideFile& f; bool on = true; ~ParkDrop() { if (on) f.drop(); } };      // also when an exception leaves the scope
    bool held_by_client = false;
    // job: background work follows; otherwise an unrelated request of a client. true: written
    bool park_client(bool job) {
        if (job && incog) img_cache.clear();         // an incognito conversation is never put aside: it is read again
        if (!held_by_client || !park.on()) return false;
        held_by_client = false;
        if (incog) return false;
        // An answer that was stopped or cut: the client may not have all of it, or its text gives other tokens. What is certain to be
        // asked for again is the conversation up to its question, so that is what waits.
        const bool to_mark = !last.eos && mark && (size_t)mark->n <= held.size();
        const size_t n = to_mark ? (size_t)mark->n : held.size();
        if (n < (job ? 256 : (size_t)kParkMin) || !(last.eos || !last.msgs.empty())) return false;      // read again as quickly
        if (park.look([&](const SideInfo& p) { return !may_replace_parked(last, (long long)n, &p.conv, p.tokens); })) return false;
        if (to_mark) {
            rewind_to_mark();
            cut.reset();                             // it went on from the end of the answer
            const std::string conv_id = last.conv_id;
            last = SavedConv();
            last.msgs = mark->msgs;
            last.effort = mark->effort;
            last.tools_json = mark->tools_json;
            last.conv_id = conv_id;
        }
        if (cache.enabled()) {                       // the prompt cache has just saved it: one file is enough
            const std::string key = hex16(state_key(held, held_sig, held.size())), bk = build_key(build);
            for (const CacheEntry& x : cache.entries()) if (x.key == key && x.build == bk && (!last.eos || !x.conv.empty())) return false;
        }
        const u64 need = state_bytes(held.size()), fr = disk_free_bytes(park.path());
        const size_t cut_at = park.path().find_last_of("\\/");
        if ((fr && fr < need + ((u64)2 << 30)) || !make_dirs(park.path().substr(0, cut_at))) return false;
        SideInfo si;
        si.conv = last;
        if (to_mark) si.next = mark->next;
        park.begin();
        ParkDrop failed{park};                       // what a failed attempt leaves behind
        if (const std::string e = save_state(park.path(), si); !e.empty()) {
            fprintf(stderr, "warning: the conversation was not put aside: %s\n", e.c_str());
            return false;
        }
        failed.on = false;
        park.written(std::move(si));
        return true;
    }
    static bool parked_by_msgs(const ChatRequest& r, const SideInfo& p) {
        return p.next >= 0 ? asks_again(r, p.conv.msgs, p.conv.effort, p.conv.tools_json) : !r.cont && extends_saved(r, p.conv);
    }
    static bool parked_by_ids(const std::vector<int>& ids, const std::vector<u64>& sig, const SideInfo& p) {
        return p.tokens > 0 && (size_t)p.tokens < ids.size() && hex16(state_key(ids, sig, (size_t)p.tokens)) == p.key;
    }
    const vision::EncodedImage* find_cached_image(u64 hash) {
        for (auto& c : img_cache) {
            if (c.hash == hash) { c.last_used = ++img_clock; return &c.enc; }
        }
        return nullptr;
    }
    const vision::EncodedImage* put_cached_image(u64 hash, vision::EncodedImage&& enc) {
        for (auto& c : img_cache) {
            if (c.hash == hash) { c.enc = std::move(enc); c.last_used = ++img_clock; return &c.enc; }
        }
        // byte cap: drop the least recently used entries that the current request does not use
        const size_t need = enc.embeds.size() * sizeof(f32);
        for (;;) {
            size_t total = need;
            for (const auto& c : img_cache) total += c.enc.embeds.size() * sizeof(f32);
            if (total <= kImgCacheBytes) break;
            auto it = img_cache.end();
            for (auto k = img_cache.begin(); k != img_cache.end(); ++k)
                if (k->last_used <= img_pin && (it == img_cache.end() || k->last_used < it->last_used)) it = k;
            if (it == img_cache.end()) break;
            img_cache.erase(it);
        }
        if (img_cache.size() >= 16) {
            auto it = std::min_element(img_cache.begin(), img_cache.end(),
                                       [](const CachedImage& a, const CachedImage& b) { return a.last_used < b.last_used; });
            *it = CachedImage{hash, std::move(enc), ++img_clock};
            return &it->enc;
        }
        img_cache.push_back(CachedImage{hash, std::move(enc), ++img_clock});
        return &img_cache.back().enc;
    }
    static u64 patch_sig(u64 img_hash, int patch_idx) {
        u64 v = img_hash ^ ((u64)(patch_idx + 1) * 0x9E3779B97F4A7C15ull);
        return v ? v : 1ull;
    }
    // ---- /v1/tokenize, /v1/detokenize: I/O threads, concurrently with chat(). They read only the const tokenizer, the
    // const vision configuration and the copy of the state that the engine thread publishes after every job (pub_*).
    mutable std::mutex pub_mu;
    std::vector<int> pub_held;
    std::vector<u64> pub_sig;
    SavedConv pub_last;
    std::shared_ptr<const Cut> pub_cut;
    std::shared_ptr<const Mark> pub_mark;
    std::vector<std::shared_ptr<const Mark>> pub_points;
    bool pub_incog = false;
    void publish_state() {
        std::lock_guard<std::mutex> g(pub_mu);
        pub_held = held;
        pub_sig = held_sig;
        pub_last = last;
        pub_cut = cut;
        pub_mark = mark;
        pub_points.clear();
        for (const Point& p : points) pub_points.push_back(p.mark);
        pub_incog = incog;
    }
    bool state_matches(const StateMatch& match) const override {
        {
            std::lock_guard<std::mutex> g(pub_mu);
            if (!pub_held.empty() && match(pub_last, pub_incog)) return true;
        }
        return park.look([&](const SideInfo& p) { return match(p.conv, false); });
    }
    void drop_waiting(const StateMatch& match) override { park.drop_waiting([&](const SideInfo& p) { return match(p.conv, false); }); }
    bool drop_state_if(const StateMatch& match) override {
        const bool parked = park.look([&](const SideInfo& p) { return match(p.conv, false); });
        if (parked) park.drop();
        if (held.empty() || !match(last, incog)) return parked;
        s.eng->reset();
        drop_state();
        img_cache.clear();
        publish_state();
        return true;
    }
    int context_tokens() const override { std::lock_guard<std::mutex> g(pub_mu); return (int)pub_held.size(); }
    bool can_tokenize() const override { return true; }
    void count_text(std::string_view t, std::vector<int>& ids) const override { ids.clear(); tok.encode(t, ids); }
    int vocab_size() const override { return tok.vocab_size; }
    std::string detokenize(const std::vector<int>& ids, bool keep_special) const override { return tok.decode(ids, keep_special); }
    std::string count_chat(const ChatRequest& r, TokenCount& out) const override {
        std::vector<ImageLayout> layouts;
        std::vector<u64> img_hash;
        for (const ChatMessage& m : r.messages)
            for (const ContentPart& p : m.parts) {
                if (p.kind != ContentPart::IMAGE) continue;
                if (!vision) return "this model does not have a vision encoder";
                vision::RgbImage rgb;
                std::string derr;
                if (!vision::decode_image_bytes(p.image.data(), p.image.size(), rgb, &derr)) return strf("image %zu: %s", layouts.size(), derr.c_str());
                const VisionConfig& vc = vision->config();
                int w = 0, h = 0;
                vision::pixtral_target_size(rgb.width, rgb.height, vc.patch_size, vc.spatial_merge_size, vc.max_image_size, w, h);
                layouts.push_back({h / vc.patch_size / vc.spatial_merge_size, w / vc.patch_size / vc.spatial_merge_size});
                img_hash.push_back(p.hash);
            }
        const int img_id = vision ? (tok.find_special("[IMG]") >= 0 ? tok.find_special("[IMG]") : vision->config().image_token_id) : 10;
        const int img_brk = vision ? (tok.find_special("[IMG_BREAK]") >= 0 ? tok.find_special("[IMG_BREAK]") : vision->config().image_break_token_id) : 12;
        const int img_end = vision ? (tok.find_special("[IMG_END]") >= 0 ? tok.find_special("[IMG_END]") : vision->config().image_end_token_id) : 13;
        std::vector<PromptEmbedRef> refs;
        if (!r.cont) out.ids = build_prompt_counted(tok, r.messages, r.reasoning_effort, img_id, img_brk, img_end, layouts, refs, out.parts, r.tools_json);
        else {      // A11: the last assistant message rendered open
            const std::vector<ChatMessage> prefix(r.messages.begin(), r.messages.end() - 1);
            out.ids = build_prompt_counted(tok, prefix, r.reasoning_effort, img_id, img_brk, img_end, layouts, refs, out.parts, r.tools_json);
            PromptCounts::Msg e;
            e.index = r.messages.back().index >= 0 ? r.messages.back().index : (int)r.messages.size() - 1;
            e.role = "assistant";
            const size_t a0 = out.ids.size();
            chat_assistant_open(tok, r.messages.back(), out.ids);
            e.tokens = (int)(out.ids.size() - a0);
            if (!r.messages.back().reasoning.empty()) e.reasoning_tokens = 1 + (int)tok.encode(r.messages.back().reasoning).size() + (r.messages.back().content.empty() ? 0 : 1);
            out.parts.messages.push_back(std::move(e));
        }
        std::vector<u64> sig(out.ids.size(), 0);
        for (const PromptEmbedRef& rf : refs) sig[rf.token_index] = patch_sig(img_hash[(size_t)rf.image_ordinal], rf.patch_index);
        // what chat() would reuse: the message-level continuation, else the held ids as a proper prefix
        if (const CacheHit h = find_cached(r, out.ids, sig, 0); h.ok) out.cache_hit_tokens = (int)h.e.tokens;
        park.look([&](const SideInfo& p) {
            if (parked_by_msgs(r, p) || parked_by_ids(out.ids, sig, p)) out.cache_hit_tokens = std::max(out.cache_hit_tokens, (int)p.tokens);
            return true;
        });
        std::lock_guard<std::mutex> g(pub_mu);
        const bool extends = extends_last(r, pub_last, !pub_held.empty());
        if (extends || (pub_cut && !pub_held.empty() && cut_matches(r, *pub_cut))) out.reusable_tokens = (int)pub_held.size();
        else if (!pub_held.empty() && pub_held.size() < out.ids.size() && pub_sig.size() == pub_held.size() &&
                 std::equal(pub_held.begin(), pub_held.end(), out.ids.begin()) && std::equal(pub_sig.begin(), pub_sig.end(), sig.begin()))
            out.reusable_tokens = (int)pub_held.size();
        else if (pub_mark && !pub_held.empty() && mark_matches(r, *pub_mark)) out.reusable_tokens = pub_mark->n;
        else if (!pub_held.empty())
            for (size_t k = pub_points.size(); k-- > 0;) if (mark_matches(r, *pub_points[k])) { out.reusable_tokens = pub_points[k]->n; break; }
        return "";
    }
    // A8: log-softmax of the raw row (temperature 1, no filter, no penalty) in double, for token t and the `top` most
    // likely ids (ties: lower id first). NaN logits count as -inf.
    TokenLogprob token_logprob(const f32* row, int n, int t, int top) const {
        double mx = -INFINITY;
        for (int i = 0; i < n; i++) if (row[i] > mx) mx = (double)row[i];
        double sum = 0.0;
        if (std::isfinite(mx)) for (int i = 0; i < n; i++) { const double v = (double)row[i]; if (v > -INFINITY) sum += std::exp(v - mx); }
        const double lse = std::isfinite(mx) && sum > 0 ? mx + std::log(sum) : 0.0;
        auto lp = [&](int i) { const double v = (double)row[i]; return v > -INFINITY && std::isfinite(lse) ? v - lse : -INFINITY; };
        TokenLogprob out;
        out.bytes = tok.token_bytes(t);
        out.logprob = lp(t);
        if (top > 0) {
            auto before = [&](int a, int b) {
                const f32 va = std::isnan(row[a]) ? -INFINITY : row[a], vb = std::isnan(row[b]) ? -INFINITY : row[b];
                return va > vb || (va == vb && a < b);
            };
            std::vector<int> best;          // a small sorted list: one pass over the row
            best.reserve((size_t)top + 1);
            for (int i = 0; i < n; i++) {
                if ((int)best.size() == top && !before(i, best.back())) continue;
                best.insert(std::upper_bound(best.begin(), best.end(), i, before), i);
                if ((int)best.size() > top) best.pop_back();
            }
            for (int i : best) out.top.push_back({tok.token_bytes(i), lp(i)});
        }
        return out;
    }
    void chat(const ChatRequest& r, TokenSink& sink) override {
        struct Publish { EngineGenerator& g; ~Publish() { g.publish_state(); } } publish{*this};     // every way out
        if (r.background) park_client(true);
        chat_impl(r, sink);
    }
    void chat_impl(const ChatRequest& r, TokenSink& sink) {
        Engine& eng = *s.eng;
        const int ctx = eng.options().max_ctx;
        Timer t_all;
        // A11: every request takes the cut answer; only a "continue" of exactly that answer uses it (state path)
        const std::shared_ptr<const Cut> prev_cut = std::move(cut);
        bool cont_state = !r.forced && prev_cut && !held.empty() && cut_matches(r, *prev_cut);

        // ---- 1. Multimodal image preparation & encoding (if any image parts are present)
        const bool has_img = chat_has_images(r.messages);
        std::vector<const ContentPart*> img_parts;
        std::vector<const vision::EncodedImage*> encoded_imgs;
        std::vector<ImageLayout> img_layouts;
        double vision_ms = 0;
        int vision_encoded_count = 0;
        if (has_img) {
            if (!vision) return sink.error(400, "this model does not have a vision encoder", "vision_unsupported");
            for (const ChatMessage& m : r.messages)
                for (const ContentPart& p : m.parts)
                    if (p.kind == ContentPart::IMAGE) img_parts.push_back(&p);
            encoded_imgs.assign(img_parts.size(), nullptr);
            img_pin = img_clock;
            // Decode & preprocess uncached images on CPU first (fast; validates images before borrowing VRAM)
            struct PendingImg {
                size_t ordinal;
                u64 hash;
                vision::PreprocessedImage pre;
            };
            std::vector<PendingImg> pending;
            std::vector<u64> seen_pending;
            for (size_t i = 0; i < img_parts.size(); i++) {
                const u64 h = img_parts[i]->hash;
                if (const auto* hit = find_cached_image(h)) {
                    encoded_imgs[i] = hit;
                    continue;
                }
                if (std::find(seen_pending.begin(), seen_pending.end(), h) != seen_pending.end()) continue;
                SoftErrors soft;
                vision::RgbImage rgb;
                std::string derr;
                if (!vision::decode_image_bytes(img_parts[i]->image.data(), img_parts[i]->image.size(), rgb, &derr))
                    return sink.error(400, strf("image %zu: %s", i, derr.c_str()), "invalid_image");
                pending.push_back({i, h, vision::preprocess_pixtral(rgb, vision->config())});
                seen_pending.push_back(h);
            }
            // Context check before any encode: the prompt length only needs the image layouts, which preprocessing
            // already gives (a request that cannot fit never borrows VRAM nor spends encoder time).
            {
                std::vector<ImageLayout> pre_layouts(img_parts.size());
                for (size_t i = 0; i < img_parts.size(); i++) {
                    if (encoded_imgs[i]) { pre_layouts[i] = {encoded_imgs[i]->merged_h, encoded_imgs[i]->merged_w}; continue; }
                    for (const auto& pi : pending)
                        if (pi.hash == img_parts[i]->hash) { pre_layouts[i] = {pi.pre.merged_h, pi.pre.merged_w}; break; }
                }
                const int img_id0 = tok.find_special("[IMG]") >= 0 ? tok.find_special("[IMG]") : vision->config().image_token_id;
                const int img_brk0 = tok.find_special("[IMG_BREAK]") >= 0 ? tok.find_special("[IMG_BREAK]") : vision->config().image_break_token_id;
                const int img_end0 = tok.find_special("[IMG_END]") >= 0 ? tok.find_special("[IMG_END]") : vision->config().image_end_token_id;
                std::vector<PromptEmbedRef> refs0;
                SoftErrors soft;
                std::vector<ChatMessage> before;         // a continue: without the partial answer, which may be empty (as render_all below)
                if (r.cont) before.assign(r.messages.begin(), r.messages.end() - 1);
                std::vector<int> ids0 = build_prompt_mm(tok, r.cont ? before : r.messages, r.reasoning_effort, img_id0, img_brk0, img_end0, pre_layouts, refs0, r.tools_json);
                if (r.cont) chat_assistant_open(tok, r.messages.back(), ids0);
                const size_t n0 = ids0.size();
                if ((int)n0 >= ctx)
                    return sink.error(400, strf("the prompt has %zu tokens, the context %d", n0, ctx), "context_length_exceeded");
            }
            if (!pending.empty()) {
                size_t max_vram = 0;
                for (const auto& pi : pending) max_vram = std::max(max_vram, vision->vram_needed(pi.pre));
                Timer tv;
                const bool vram_ok = eng.borrow_vram_begin(max_vram);
                struct BorrowGuard { Engine& e; ~BorrowGuard() { e.borrow_vram_end(); } } bg{eng};
                if (!vram_ok)       // never allocate into the reserve: the GPU also drives the display
                    return sink.error(503, strf("not enough free VRAM for the vision encoder: %.0f MB needed besides the reserve, %.0f MB free",
                                                max_vram / 1048576.0, gpu::mem_free() / 1048576.0), "vision_vram_unavailable");
                for (const auto& pi : pending) {
                    if (sink.cancelled()) return;
                    vision::EncodedImage enc = vision->encode(pi.pre, [&sink] { return sink.cancelled(); });
                    if (sink.cancelled() || enc.embeds.empty()) return;
                    put_cached_image(pi.hash, std::move(enc));
                    vision_encoded_count++;
                }
                vision_ms = tv.ms();
                if (s.eng->options().verbose)
                    fprintf(stderr, "serve: %s: encoded %d image(s) on GPU in %.1f ms (slab %d slots)\n",
                            r.id.c_str(), vision_encoded_count, vision_ms, eng.slab_slots());
            }
            // Resolve all pointers from cache (put_cached_image may have reallocated vector before all inserts finished)
            img_layouts.resize(img_parts.size());
            for (size_t i = 0; i < img_parts.size(); i++) {
                encoded_imgs[i] = find_cached_image(img_parts[i]->hash);
                if (!encoded_imgs[i]) return sink.error(500, "internal vision cache miss", "vision_error");
                img_layouts[i] = {encoded_imgs[i]->merged_h, encoded_imgs[i]->merged_w};
            }
        }

        // ---- 2. Render prompt token ids + embedding override pointers + prefix signatures
        const int img_id = vision ? (tok.find_special("[IMG]") >= 0 ? tok.find_special("[IMG]") : vision->config().image_token_id) : 10;
        const int img_brk = vision ? (tok.find_special("[IMG_BREAK]") >= 0 ? tok.find_special("[IMG_BREAK]") : vision->config().image_break_token_id) : 12;
        const int img_end = vision ? (tok.find_special("[IMG_END]") >= 0 ? tok.find_special("[IMG_END]") : vision->config().image_end_token_id) : 13;

        std::vector<int> ids;
        std::vector<u64> cur_sig;
        std::vector<PromptEmbedRef> embed_refs;
        size_t from = 0;
        long long pc_tokens = 0;      // A14: the cache entry in use
        double pc_ms = 0;
        const char* pc_saved = nullptr;
        const bool extends = !r.forced && !cont_state && extends_last(r, last, !held.empty());
        const char* how = "reset";
        // adds messages[first ..] to ids and cur_sig
        auto render_rest = [&](size_t first) {
            SoftErrors soft;
            embed_refs.clear();
            int img_cursor = 0;      // the images of the earlier messages come first in img_layouts
            for (size_t i = 0; i < first; i++)
                for (const ContentPart& p : r.messages[i].parts)
                    if (p.kind == ContentPart::IMAGE) img_cursor++;
            for (size_t i = first; i < r.messages.size(); i++) {
                const ChatMessage& m = r.messages[i];
                if (chat_implied_turn(r.messages, i)) ids.push_back(tok.eos);
                if (m.role == "tool") chat_tool_result(tok, m.content, ids);
                else if (m.role == "user") chat_user_mm(tok, m, img_id, img_brk, img_end, img_layouts, img_cursor, ids, embed_refs);
                else if (r.cont && i + 1 == r.messages.size()) chat_assistant_open(tok, m, ids);
                else chat_assistant(tok, m, ids);
            }
            cur_sig.resize(ids.size(), 0);
            for (const PromptEmbedRef& rf : embed_refs)
                cur_sig[rf.token_index] = patch_sig(img_parts[(size_t)rf.image_ordinal]->hash, rf.patch_index);
        };
        // the ids of the request on top of the held state: EOS, then the messages after the answer messages[n]
        auto render_after = [&](size_t n) {
            ids = held;
            cur_sig = held_sig;
            ids.push_back(tok.eos);
            render_rest(n + 1);
        };
        // the whole conversation rendered from its messages (A11 rendered path: the partial answer left open)
        auto render_all = [&] {
            SoftErrors soft;
            std::vector<ChatMessage> prefix;
            embed_refs.clear();
            if (r.cont) prefix.assign(r.messages.begin(), r.messages.end() - 1);
            const std::vector<ChatMessage>& rm = r.cont ? prefix : r.messages;
            if (!has_img) {
                ids = build_prompt(tok, rm, r.reasoning_effort, r.tools_json);
                cur_sig.assign(ids.size(), 0);
            } else {
                ids = build_prompt_mm(tok, rm, r.reasoning_effort, img_id, img_brk, img_end, img_layouts, embed_refs, r.tools_json);
                cur_sig.assign(ids.size(), 0);
                for (const PromptEmbedRef& rf : embed_refs)
                    cur_sig[rf.token_index] = patch_sig(img_parts[(size_t)rf.image_ordinal]->hash, rf.patch_index);
            }
            if (r.cont) {
                chat_assistant_open(tok, r.messages.back(), ids);
                cur_sig.resize(ids.size(), 0);
            }
        };
        auto held_is_prefix = [&] {
            return !held.empty() && held.size() < ids.size() && std::equal(held.begin(), held.end(), ids.begin()) &&
                   held_sig.size() == held.size() && std::equal(held_sig.begin(), held_sig.end(), cur_sig.begin());
        };
        bool back = false;         // the engine goes back to `at` first: `mark` or points[older]
        std::shared_ptr<const Mark> at;
        size_t older = SIZE_MAX;
        if (!r.forced && !cont_state && !extends) {
            if (mark && mark_matches(r, *mark)) at = mark;
            for (size_t k = points.size(); k-- > 0 && !at;) if (mark_matches(r, *points[k].mark)) { at = points[k].mark; older = k; }
        }
        if (r.forced) {            // replay: the recorded ids, on the state in use only when that was fed in the same way
            ids = r.forced->prompt;
            cur_sig.assign(ids.size(), 0);
            how = "recorded prompt";
            if (held_is_prefix() && feed_is_prefix(held_feed, r.forced->feed)) { from = held.size(); how = "recorded prompt, state held"; }
        } else if (cont_state) {          // A11 state path: the pending token comes back as the only new prompt token
            ids = held;
            cur_sig = held_sig;
            ids.push_back(prev_cut->pending);
            cur_sig.push_back(0);
            from = held.size();
            how = "continue, state";
        } else if (extends) {
            render_after(last.msgs.size());
            from = held.size();
            how = "message-level";
        } else if (at) {
            ids.assign(held.begin(), held.begin() + at->n);
            cur_sig.assign(held_sig.begin(), held_sig.begin() + at->n);
            ids.push_back(at->next);
            render_rest(at->msgs.size());
            back = !held_is_prefix();
            from = back ? (size_t)at->n : held.size();
            how = !back ? "token-level" : older == SIZE_MAX ? "back to the end of the last prompt" : "back to the end of an earlier prompt";
        } else {
            render_all();
            if (held_is_prefix()) { from = held.size(); how = "token-level"; }
        }
        // ids and cur_sig on top of a saved state that was found by its messages
        auto render_saved = [&](const SavedConv& c, int next) {
            if (next < 0) return render_after(c.msgs.size());
            ids = held;
            cur_sig = held_sig;
            ids.push_back(next);                       // the end of the question
            render_rest(c.msgs.size());
        };
        // A13: the snapshot the request starts from. Nothing to do when the state in use already begins with it.
        double session_ms = 0;
        const char* aside = nullptr;      // usage.engine "put_aside": this request found the other conversation in the engine, or its own in the file
        double aside_ms = 0;
        // an unrelated request takes the engine: the conversation in it waits in a file (jobs did that before)
        auto put_aside = [&] {
            Timer tp;
            if (!r.background && park_client(false)) { aside = "saved"; aside_ms = tp.ms(); }
        };
        // the conversation that was put aside: once claimed, its file is not deleted while it is read. (Its time may end between the
        // two calls; it cannot be another one, because this thread alone writes the file.)
        auto claim_aside = [&](SideInfo& p, size_t longer_than) {
            if (r.forced || cont_state || extends || (int)ids.size() >= ctx) return false;
            int n = 0;
            if (!park.look([&](const SideInfo& w) { n = (int)w.tokens; return (size_t)w.tokens > longer_than && (parked_by_msgs(r, w) || parked_by_ids(ids, cur_sig, w)); })) return false;
            return eng.can_hold(n) && park.claim(p);
        };
        SideInfo waiting;
        auto read_aside = [&] {
            ParkDrop used{park};
            Timer tl;
            const bool by_msgs = parked_by_msgs(r, waiting);
            if (const std::string e = load_state(park.path(), false, waiting.key, waiting.conv); e.empty()) {
                if (by_msgs) render_saved(waiting.conv, waiting.next);
                from = held.size();
                how = "put aside";
                aside = "restored";
                aside_ms = tl.ms();
            } else {
                fprintf(stderr, "warning: the conversation put aside could not be read back: %s\n", e.c_str());
                from = held_is_prefix() ? held.size() : 0;
                if (from == 0) how = "reset";
            }
        };
        const std::string snap = !r.state_file.empty() ? r.state_file : r.session.empty() ? std::string() : snaps.path(r.session);
        if (!snap.empty()) {
            SideInfo si;
            if (!file_exists(snap)) return sink.error(404, "no snapshot is named " + r.session, "not_found");
            if (!side_read(snap + ".json", si, true) || si.key.empty() || !same_build(si.build, build))
                return sink.error(409, "the snapshot " + r.session + " was made by another build, checkpoint or --kv mode", "session_incompatible");
            const size_t sn = (size_t)std::max(0ll, si.tokens);
            // the later turns of this chat may wait in the file (state_file is a job's own state: nothing is ahead of it)
            const bool later = r.state_file.empty() && claim_aside(waiting, std::max(from, sn));
            if (later) read_aside();
            if (!(from >= sn && hex16(state_key(ids, cur_sig, sn)) == si.key)) {
                const size_t n = si.conv.msgs.size();
                const bool by_msgs = extends_saved(r, si.conv);
                if (cont_state || extends || back || later) { render_all(); cont_state = back = false; from = 0; }      // back to the messages
                if (!by_msgs && !(sn < ids.size() && hex16(state_key(ids, cur_sig, sn)) == si.key))
                    return sink.error(409, "the conversation does not start with the snapshot " + r.session, "session_mismatch");
                if ((int)ids.size() < ctx) {
                    if (from == 0) put_aside();
                    Timer tl;
                    if (const std::string e = load_state(snap, true, si.key, si.conv); !e.empty())
                        return sink.error(500, "the snapshot could not be loaded: " + e);
                    session_ms = tl.ms();
                    if (by_msgs) render_after(n);
                    from = held.size();
                    how = "snapshot";
                }
            }
        } else if (claim_aside(waiting, from)) read_aside();
        else if (!r.forced && !cont_state && !extends && (int)ids.size() < ctx) {
            // A14: a longer prefix of the request on the disk than in the engine
            if (const CacheHit h = find_cached(r, ids, cur_sig, from); h.ok && eng.can_hold((int)h.e.tokens)) {
                if (from == 0) put_aside();
                Timer tl;
                if (const std::string e = load_state(cache.path(h.e.key), false, h.e.key, h.conv); e.empty()) {
                    if (h.by_msgs) render_after(h.conv.msgs.size());
                    from = held.size();
                    how = "prompt cache";
                    pc_tokens = h.e.tokens;
                    pc_ms = tl.ms();
                    if (!r.incognito) cache.touch(h.e.key);
                } else {
                    fprintf(stderr, "warning: prompt cache: entry %s dropped: %s\n", h.e.key.c_str(), e.c_str());
                    cache.drop(h.e.key);
                    from = held_is_prefix() ? held.size() : 0;
                    if (from == 0) how = "reset";
                }
            }
        }
        back = back && mark && from == (size_t)at->n;        // (not when a saved state was read instead)
        std::vector<const f32*> overrides;
        if (!embed_refs.empty()) {
            overrides.assign(ids.size(), nullptr);
            const int dim = eng.cfg().dim;
            for (const PromptEmbedRef& rf : embed_refs) {
                const vision::EncodedImage* ei = encoded_imgs[(size_t)rf.image_ordinal];
                overrides[rf.token_index] = ei->embeds.data() + (size_t)rf.patch_index * (size_t)dim;
            }
        }
        if ((int)ids.size() >= ctx)
            return sink.error(400, strf("the prompt has %zu tokens, the context %d", ids.size(), ctx), "context_length_exceeded");
        // the internals API (opt-in): the file is opened before anything is sent, so that a refusal is a plain error
        const InternalsRequest& iq = r.internals;
        internals::Shape ish;
        PassRecord srec;
        std::unique_ptr<internals::Store::Writer> iw;
        struct RecordOff { Engine& e; ~RecordOff() { e.set_record(nullptr); } } record_off{eng};     // every way out
        if (iq.any() && iq.file) {
            int st = 500;
            std::string msg;
            iw = recordings.create(r.id, st, msg);
            if (!iw) return sink.error(st, msg, st == 507 ? "storage_quota" : st == 501 ? "not_implemented" : "");
        }
        if (from == 0) { put_aside(); eng.reset(); drop_state(); }
        // no VRAM for this prompt: refused before the state is touched (a prompt for the ingestion pass is checked by the pass)
        std::string no_vram;
        if (const int n_pass = (int)(ids.size() - from) - 1; (r.forced || !g_ing.pass_for(n_pass)) && !eng.can_hold((int)ids.size(), &no_vram)) {
            if (cont_state) cut = prev_cut;
            return no_room(sink, no_vram);
        }
        if (back && older != SIZE_MAX) {
            // the larger part of a long conversation would be lost, and it may go on (this is another branch of it): it waits in the file
            const size_t lost = held.size() - (size_t)at->n;
            if (lost >= (size_t)kParkMin && lost >= held.size() / 2) put_aside();
            rewind_to_point(older);
        } else if (back) rewind_to_mark();
        // from here on the state belongs to this request (last.eos comes back when its answer is complete)
        last = SavedConv();
        if (cont_state) last.msgs = prev_cut->msgs;
        else last.msgs = strip_images(r.cont ? std::vector<ChatMessage>(r.messages.begin(), r.messages.end() - 1) : r.messages);
        last.effort = r.reasoning_effort;
        last.tools_json = r.tools_json;
        last.conv_id = r.incognito ? std::string() : r.conversation;
        incog = r.incognito;
        held_by_client = !r.background;
        Usage u;
        u.prompt_tokens = (int)ids.size();
        u.cached_tokens = (int)from;
        const int n_cached = (int)from;
        sink.counts(u.prompt_tokens, n_cached, 0, 0, 0);
        SamplerParams sp;
        sp.temperature = r.temperature;
        sp.top_p = r.top_p;
        sp.min_p = r.min_p;
        sp.top_k = r.top_k;
        sp.seed = (r.has_seed || r.seed_drawn) ? (u64)r.seed : (u64)std::chrono::steady_clock::now().time_since_epoch().count();
        Sampler smp(sp);
        if (cont_state) smp.set_rng(prev_cut->smp.rng().s);      // A11: the random draws go on (seed ignored)
        if (r.forced) {
            const u64 st[4] = {r.forced->rng[0], r.forced->rng[1], r.forced->rng[2], r.forced->rng[3]};
            smp.set_rng(st);
        }
        std::shared_ptr<RunTrace> tr;
        if (r.want_trace) {
            tr = std::make_shared<RunTrace>();
            tr->prompt = ids;
            tr->cached = n_cached;
            for (int k = 0; k < 4; k++) tr->rng[k] = smp.rng().s[k];
            tr->images = std::any_of(cur_sig.begin(), cur_sig.end(), [](u64 v) { return v != 0; });
        }
        // A12: what made this answer (the first request's seed on the state path)
        u.seed_known = true;
        u.seed_used = cont_state ? prev_cut->seed : sp.seed;
        const bool seeded = cont_state ? prev_cut->seeded : r.has_seed;
        const bool repro = (r.temperature == 0.0f || seeded) && (cont_state ? prev_cut->reproducible : !r.cont);
        u.reproducible = repro ? 1 : 0;
        u.prompt_ids_hash = strf("%016llx", (unsigned long long)ids_hash(ids.data(), ids.size()));
        u.continue_mode = !r.cont ? "" : cont_state ? "state" : "rendered";
        f32 delta = 0;
        // tool_choice "none" (A6, opt-in): [TOOL_CALLS] gets logit -inf, so the full row is needed (no GPU candidates)
        const int ban = r.tool_choice_none ? tok.find_special("[TOOL_CALLS]") : -1;
        std::vector<f32> banned_row;
        // A9 (opt-in): penalties / logit_bias on a copy of the raw row; A8: logprobs of the raw row. Both need the
        // whole row (no GPU candidates); with neither, the 1.1.0 path runs unchanged.
        LogitAdjust adj;
        adj.presence = r.presence_penalty;
        adj.frequency = r.frequency_penalty;
        adj.bias = r.logit_bias;
        const bool adjust = adj.active();
        std::vector<int> gen_counts;
        if (adjust && (adj.presence != 0.0f || adj.frequency != 0.0f)) {
            gen_counts.assign((size_t)eng.cfg().vocab, 0);
            if (cont_state)      // A11: the counts of the answer so far
                for (int g : prev_cut->gen_ids) if (g >= 0 && g < (int)gen_counts.size()) gen_counts[(size_t)g]++;
        }
        const bool want_lp = r.logprobs;
        StopMatcher stopm(r.stop);
        if (r.cont) stopm.resume(r.messages.back().content);      // a stop string may have begun before the cut
        bool stopped = false;
        const bool gs = g_gpu_sample && ban < 0 && !adjust && !want_lp && smp.cand_delta(&delta);
        const f32* logits = nullptr;
        const LogitCands* cd = nullptr;
        auto step_logits = [&](int tk, const f32* emb = nullptr) {
            if (emb) {
                if (gs) { cd = eng.step_embed_cands(emb, delta); logits = nullptr; }
                else { cd = nullptr; logits = eng.step_embed(emb, true); }
            } else {
                if (gs) { cd = eng.step_cands(tk, delta); logits = nullptr; }
                else { cd = nullptr; logits = eng.step(tk, true); }
            }
        };
        Timer t_pf;
        // the new part of the prompt but its last token through the layer-major pass when the policy says so; the
        // client vanishing (or the server stopping) during the pass is checked before every block of it: the sequence is
        // then reset (its state is undefined) and the next request starts from scratch
        const int n_new = (int)ids.size() - n_cached;
        const char* ing_how = "token steps";
        std::string ing_result = "token_steps", ing_note;      // usage.engine "ingest" / "ingest_note" (run report's ingest.result)
        sink.progress(0, n_new, 0);
        // the next n_pass tokens in one pass; false: cancelled (the state is empty then)
        auto run_pass = [&](const int n_pass) {
                IngestOptions io = g_ing.io;
                io.cancel = [&sink] { return sink.cancelled(); };
                const int before = (int)from - n_cached;
                io.progress = [&](int b, int nb) {        // A4: an estimate, by blocks
                    const int done = before + (int)((long long)n_pass * b / nb);
                    sink.counts(u.prompt_tokens, n_cached, done, 0, 0);
                    sink.progress(done, n_new, t_pf.ms());
                };
                IngestStats ist;
                const f32* const* ov = overrides.empty() ? nullptr : overrides.data() + from;
                const int got = eng.ingest(ids.data() + from, n_pass, io, &ist, ov);
                if (got < 0) {
                    drop_state();
                    if (!sink.cancelled()) no_room(sink, ist.note);
                    else if (s.eng->options().verbose)
                        fprintf(stderr, "serve: %s cancelled during the ingestion pass (%d new tokens, %.2f s; the engine was free %.0f ms after the cancel)\n",
                                r.id.c_str(), n_pass, ist.sec, ist.sec_cancel * 1e3);
                    return false;
                }
                if (s.eng->options().verbose && !r.incognito) fprintf(stderr, "serve: %s: %s\n", r.id.c_str(), ingest_line(ist).c_str());
                if (got == n_pass) {
                    feed_add(held_feed, 'p', n_pass);
                    held.insert(held.end(), ids.begin() + (long long)from, ids.begin() + (long long)from + n_pass);
                    held_sig.insert(held_sig.end(), cur_sig.begin() + (long long)from, cur_sig.begin() + (long long)from + n_pass);
                    from += (size_t)n_pass;
                    sink.counts(u.prompt_tokens, n_cached, (int)from - n_cached, 0, 0);
                    ing_how = "layer-major pass";
                    ing_result = "pass";
                } else {
                    ing_result = "not_run";
                    ing_note = ist.note;
                    warn_ingest_refused(ist);
                }
                return true;
        };
        // token steps up to (not including) token `to`; false: cancelled
        auto run_steps = [&](const size_t to) {
          if (!eng.can_hold((int)to, &no_vram)) { no_room(sink, no_vram); return false; }
          for (size_t i = from; i < to; i++) {
            if (sink.cancelled()) {             // every token (an atomic read), not every 16: ~0.4 s at 40 tokens/s
                if (s.eng->options().verbose) fprintf(stderr, "serve: %s cancelled during the prompt (%zu of %zu new tokens fed)\n", r.id.c_str(), i - (size_t)n_cached, ids.size() - (size_t)n_cached);
                return false;                                      // held stays equal to what was fed
            }
            const f32* ov = overrides.empty() ? nullptr : overrides[i];
            // A14: the state before the last prompt token (regenerate, compare and branch switches start again from it)
            if (i + 1 == ids.size() && cache.enabled() && (r.save_prompt_state || !r.stop.empty()) && !r.cont && !r.incognito && !r.background) pc_saved = cache_state(last);
            // (a continue keeps the mark of the question it belongs to)
            if (i + 1 == ids.size() && ids.size() >= kMarkMin && !(back && mark->n == (int)i) && !r.cont && !r.forced && !r.background) {
                auto m = std::make_shared<Mark>();
                m->msgs = last.msgs;
                m->effort = r.reasoning_effort;
                m->tools_json = r.tools_json;
                m->n = (int)i;
                m->next = ids[i];
                m->feed = held_feed;
                keep_mark((int)i);
                eng.state_save(mark_state);
                mark = std::move(m);
            }
            if (i + 1 == ids.size() && iq.any()) {       // from here on: the pass that produces the first generated token
                srec.experts = iq.experts;
                srec.attention = iq.attention;
                eng.set_record(&srec);
            }
            if (i + 1 == ids.size()) step_logits(ids[i], ov);
            else if (ov) eng.step_embed(ov, false);
            else eng.step(ids[i], false);
            feed_add(held_feed, 's', 1);
            held.push_back(ids[i]);
            held_sig.push_back(cur_sig[i]);
            sink.counts(u.prompt_tokens, n_cached, (int)(i + 1) - n_cached, 0, 0);
            sink.progress((int)(i + 1) - n_cached, n_new, t_pf.ms());
          }
          from = std::max(from, to);
          return true;
        };
        if (r.forced) {          // replay: segment by segment, as it was
            size_t at = 0;
            for (const FeedSeg& f : r.forced->feed) {
                const size_t end = std::min(at + (size_t)f.n, ids.size());
                if (f.how == 'p' && from == at && end > at && end < ids.size()) {
                    if (!run_pass((int)(end - at))) return;
                    if (from != end && tr) tr->note = "a pass of the recorded run could not be repeated: " + ing_note;
                }
                if (from < end && !run_steps(end)) return;
                at = end;
            }
        } else if (const int n_pass = (int)(ids.size() - from) - 1; g_ing.pass_for(n_pass) && !run_pass(n_pass)) return;
        if (!run_steps(ids.size())) return;
        if (tr) tr->feed = held_feed;
        const double s_pf = t_pf.sec();
        OutputParser p = cont_state ? prev_cut->parser : OutputParser(tok);
        if (r.cont && !cont_state && r.messages.back().content.empty() && !r.messages.back().reasoning.empty()) {
            p.state = OutputParser::REASONING;          // A11 rendered: the answer goes on inside the open [THINK]
            p.saw_think = true;
        }
        if (r.forced && r.forced->parser_state == (int)OutputParser::REASONING) { p.state = OutputParser::REASONING; p.saw_think = true; }
        // A10 thinking budget (on the state path it counts the reasoning of the whole answer)
        const int reasoning_base = cont_state ? prev_cut->reasoning_tokens : r.forced ? r.forced->reasoning_base : 0;
        if (tr) {
            tr->parser_state = (int)p.state;
            tr->reasoning_base = reasoning_base;
            tr->penalties_carried = cont_state && !gen_counts.empty();
        }
        std::vector<int> gen_ids = cont_state ? prev_cut->gen_ids : std::vector<int>();
        u64 out_hash = 0xCBF29CE484222325ull;
        int last_t = -1;
        std::vector<OutputParser::Delta> d;
        std::string content, reasoning;
        int announced = -1;           // tool calls whose name was given to the sink (sink.tool_call)
        // A7: content goes through the stop matcher; its held text is given out when another channel speaks or at the end
        auto give_content = [&](const std::string& t) { if (!t.empty()) { sink.content(t); content += t; } };
        auto flush_stop = [&] { if (stopm.enabled()) give_content(stopm.flush()); };
        auto announce = [&](int upto) {
            while (announced < upto && announced + 1 < (int)p.tool_calls.size()) {
                announced++;
                flush_stop();
                sink.tool_call(announced, strip_space(p.tool_calls[(size_t)announced].name));
            }
        };
        auto emit = [&] {
            for (auto& x : d) {
                if (stopped) break;
                if (x.channel == OutputParser::REASONING) { flush_stop(); sink.reasoning(x.text); reasoning += x.text; }
                else if (x.channel == OutputParser::CONTENT) {
                    if (!stopm.enabled()) give_content(x.text);
                    else {
                        give_content(stopm.push(x.text));
                        if (stopm.matched()) stopped = true;
                    }
                }
                else if (x.channel == OutputParser::TOOL_ARGS) { announce(x.tool_index); sink.tool_args(x.tool_index, x.text); }
            }
            d.clear();
            if (stopped) return;
            // a name is complete once [ARGS] arrived (A6) or a later call began
            announce((int)p.tool_calls.size() - (p.state == OutputParser::TOOL_ARGS ? 1 : 2));
        };
        // ---- the internals API: one record per generated token, of the pass that produced it. Reading the hidden state or
        // the whole logits row leaves the engine and the sampler as they were: the tokens are the same.
        bool rec_on = iq.any();
        int rec_n = 0;
        u64 rec_bytes = 0;
        double rec_ms = 0;
        std::vector<f32> rec_hidden, rec_top_v;
        std::vector<int> rec_order, rec_top;
        if (rec_on) {
            const ModelConfig& mc = eng.cfg();
            ish.moe_blocks = srec.moe_blocks;
            ish.attn_blocks = srec.attn_blocks;
            ish.top_k = mc.top_k;
            ish.n_experts = mc.n_experts;
            ish.attn_topk = mc.idx_topk;
            ish.dim = mc.dim;
            ish.vocab = mc.vocab;
            ish.n_top = std::min(iq.top_logits, mc.vocab);
            ish.parts = (iq.experts ? (u32)internals::EXPERTS : 0u) | (iq.attention ? (u32)internals::ATTENTION : 0u) |
                        (iq.hidden ? (u32)internals::HIDDEN : 0u) | (ish.n_top > 0 ? (u32)internals::TOP_LOGITS : 0u);
            const std::string h = internals::header_json(ish, r.id, (long long)std::time(nullptr), id, build, r.incognito ? std::string() : r.conversation);
            if (iw) iw->header(h);
            else sink.internals("{\"header\":" + h + "}");
            if (iq.hidden) rec_hidden.resize((size_t)mc.dim);
        }
        auto record_token = [&](int index, int t, bool forced) {
            Timer tr;
            internals::Token k;
            k.index = index;
            k.position = srec.pos;
            k.input_id = srec.token;
            k.token_id = t;
            k.forced = forced;
            k.expert = srec.ids.data();
            k.weight = srec.weights.data();
            k.tier = srec.tier.data();
            k.n_attended = srec.n_sel;
            k.attended = srec.sel;
            if (iq.hidden && !eng.read_hidden(rec_hidden.data())) die("serve: internal error: no hidden state to record");
            k.hidden = rec_hidden.data();
            if (ish.n_top > 0) {
                const f32* row = logits ? logits : eng.fetch_logits();
                rec_order.resize((size_t)ish.vocab);
                for (int i = 0; i < ish.vocab; i++) rec_order[(size_t)i] = i;
                auto val = [&](int i) { return std::isnan(row[i]) ? -INFINITY : row[i]; };
                std::partial_sort(rec_order.begin(), rec_order.begin() + ish.n_top, rec_order.end(),
                                  [&](int a, int b) { const f32 x = val(a), y = val(b); return x > y || (x == y && a < b); });
                rec_top.assign(rec_order.begin(), rec_order.begin() + ish.n_top);
                rec_top_v.resize((size_t)ish.n_top);
                for (int i = 0; i < ish.n_top; i++) rec_top_v[(size_t)i] = row[rec_top[(size_t)i]];
                k.top_id = rec_top.data();
                k.top_logit = rec_top_v.data();
            }
            const std::string b = internals::encode(ish, k);
            if (iw) {
                if (!iw->append(b)) {        // no room: the answer goes on without recording
                    rec_on = false;
                    eng.set_record(nullptr);
                    rec_ms += tr.ms();
                    return;
                }
            } else sink.internals(strf("{\"index\":%d,\"token_id\":%d,\"record\":\"", index, t) + internals::base64(b) + "\"}");
            rec_n++;
            rec_bytes += b.size();
            rec_ms += tr.ms();
        };
        FinishReason why = FinishReason::Length;
        const EngineStats::SpecStats sp0 = eng.stats().spec;
        u64 st0[5] = {};                              // usage.engine: the tier counters of the generation loop
        if (s.tiers) LiveStats::counts(s.tiers->stats(), st0);
        Timer t_gen;
        bool cancelled = false;
        // --draft-head: certified tokens from DraftGen (it settles the engine when it goes out of scope, also on an exception)
        std::unique_ptr<DraftGen> dg;
        // gs: no penalties, bias, ban or logprobs; a request that records the internals reads the pass of each token, and the
        // draft head runs passes ahead of the tokens it hands out
        if (gs && !rec_on && r.max_tokens > 1) dg = draft_gen(eng, smp, delta, tok.eos);
        int dtok = -1;
        u64 rng0[4] = {};                            // the random state before dtok was drawn
        for (int k = 0; k < r.max_tokens; k++) {
            if (sink.cancelled()) { cancelled = true; break; }
            // A10: the budget is spent and the answer is still thinking: [/THINK] is forced (no draw)
            const bool forced = r.max_reasoning_tokens > 0 && p.id_end_think >= 0 && p.state == OutputParser::REASONING &&
                                reasoning_base + u.reasoning_tokens >= r.max_reasoning_tokens;
            int t_ref = -1;
            if (!forced && cd && eng.options().head2_verify && eng.head2_active()) {   // the full row's token, from a copy of the sampler
                Sampler ref = smp;
                t_ref = ref.sample(eng.fetch_logits(), eng.cfg().vocab);
            }
            if (forced && dtok >= 0) {                // the draft head has drawn for this position: undo it, a forced token draws nothing
                smp.set_rng(rng0);
                dg->settle();
                dtok = -1;
            }
            int t = forced ? p.id_end_think : dtok >= 0 ? dtok : cd ? smp.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
            if (forced) u.reasoning_truncated = true;
            if (t < 0) {
                if (!logits) logits = eng.fetch_logits();
                const int V = eng.cfg().vocab;
                if ((ban >= 0 && ban < V) || adjust) {
                    banned_row.assign(logits, logits + V);
                    if (adjust) smp.adjust(banned_row.data(), V, adj, gen_counts);
                    if (ban >= 0 && ban < V) banned_row[(size_t)ban] = -INFINITY;
                    t = smp.sample(banned_row.data(), V);
                } else t = smp.sample(logits, V);
            }
            if (t_ref >= 0 && t_ref != t) die("head2 verify: serve token %d sampled %d from the candidates, %d from the full row", k, t, t_ref);
            if (!gen_counts.empty() && t >= 0 && t < (int)gen_counts.size()) gen_counts[(size_t)t]++;
            gen_ids.push_back(t);
            if (tr) tr->output.push_back(t);
            out_hash = ids_hash(&t, 1, out_hash);
            last_t = t;
            if (rec_on) record_token(k, t, forced);
            u.completion_tokens++;
            if (live) { live->tokens++; live->publish(s); }
            const bool was_r = p.state == OutputParser::REASONING;
            const bool was_c = p.state == OutputParser::CONTENT;
            if (want_lp && logits && !tok.is_special(t) && (was_r || was_c)) sink.logprob(was_r ? 1 : 0, token_logprob(logits, eng.cfg().vocab, t, r.top_logprobs));
            const bool more = p.feed(t, &d);
            if (!forced && (was_r || p.state == OutputParser::REASONING)) u.reasoning_tokens++;     // a forced [/THINK] is not reasoning
            sink.counts(u.prompt_tokens, n_cached, u.prompt_tokens - n_cached, u.completion_tokens, u.reasoning_tokens);
            emit();
            if (stopped) { why = FinishReason::Stop; break; }         // A7: a stop string; this token is not fed
            if (!more) { why = p.tool_calls.empty() ? FinishReason::Stop : FinishReason::ToolCalls; break; }   // EOS: not fed (the next prompt contains it)
            if (k + 1 == r.max_tokens || (dg ? dg->pos() : eng.pos()) >= ctx) break;     // the last token is not fed either
            if (!room_ahead(eng, dg.get(), &no_vram, [] {})) break;                      // cut like by max_tokens: "continue" goes on when there is room
            if (dg) {
                int budget = r.max_tokens - k - 1;
                if (r.max_reasoning_tokens > 0 && p.id_end_think >= 0 && p.state == OutputParser::REASONING)      // nothing is drafted past a forced [/THINK]
                    budget = std::max(1, std::min(budget, r.max_reasoning_tokens - (reasoning_base + u.reasoning_tokens)));
                std::memcpy(rng0, smp.rng().s, sizeof rng0);
                cd = nullptr;
                logits = nullptr;
                dtok = dg->next(t, budget);
            } else step_logits(t);
            feed_add(held_feed, 's', 1);
            held.push_back(t);
            held_sig.push_back(0);
        }
        if (dg) dg->settle();
        // the context is full: the same condition as for `cut` below, a continue would be refused
        u.stopped_by = !no_vram.empty() ? "vram" : why == FinishReason::Length && eng.pos() + 1 >= ctx ? "context" : "";
        const double s_gen = t_gen.sec();
        u64 st1[5] = {};
        if (s.tiers) LiveStats::counts(s.tiers->stats(), st1);
        if (live) { live->sample_vram(); live->publish(s); }      // the end of an answer: the VRAM figures too
        if (s.eng->options().verbose && !r.incognito)
            fprintf(stderr, "serve: %s: %d prompt tokens, %d reused (%s), %zu ingested in %.2f s (%.1f tokens/s, %s); %d generated (%d reasoning) in %.2f s "
                    "(%.2f tokens/s)%s; context %d\n", r.id.c_str(), u.prompt_tokens, u.cached_tokens, how, ids.size() - (size_t)u.cached_tokens, s_pf,
                    s_pf > 0 ? (double)(ids.size() - (size_t)u.cached_tokens) / s_pf : 0.0, ing_how, u.completion_tokens, u.reasoning_tokens, s_gen,
                    u.completion_tokens > 1 && s_gen > 0 ? (u.completion_tokens - 1) / s_gen : 0.0,
                    cancelled ? ", CANCELLED (client gone)" : why == FinishReason::Stop ? ", stop" : why == FinishReason::ToolCalls ? ", tool calls" : u.stopped_by.empty() ? ", length" : no_vram.empty() ? ", the context is full" : ", no VRAM for a longer context", eng.pos());
        if (!no_vram.empty() && !cancelled) fprintf(stderr, "warning: an answer ended early: %s\n", no_vram.c_str());
        if (cancelled) return;
        // usage.engine: exact figures of this answer (fields absent when not available: --provider direct has no tiers)
        u.engine_json = strf("{\"prompt_ms\":%.1f,\"generation_ms\":%.1f,\"tokens_per_second\":%.2f", s_pf * 1e3, s_gen * 1e3,
                             u.completion_tokens > 1 && s_gen > 0 ? (u.completion_tokens - 1) / s_gen : 0.0);
        u.prompt_ms = s_pf * 1e3;
        u.generation_ms = s_gen * 1e3;
        u.tokens_per_second = u.completion_tokens > 1 && s_gen > 0 ? (u.completion_tokens - 1) / s_gen : 0.0;
        u.prompt_cache_hit = pc_tokens > 0;
        if (vision_encoded_count > 0)
            u.engine_json += strf(",\"vision_ms\":%.1f,\"vision_images\":%d", vision_ms, vision_encoded_count);
        u.engine_json += ",\"ingest\":";
        json_quote(u.engine_json, ing_result);
        u.ingest = ing_result;
        if (iq.any()) {
            if (iw && !iw->finish()) rec_n = 0;
            u.internals_json = strf("{\"output\":\"%s\",", iw ? "file" : "stream");
            if (iw) u.internals_json += "\"id\":\"" + r.id + "\",\"file_bytes\":" + std::to_string(iw->bytes()) + ",";
            u.internals_json += strf("\"records\":%d,\"bytes\":%llu,\"truncated\":%s,\"record_ms\":%.1f}", rec_n, (unsigned long long)rec_bytes,
                                     rec_n < u.completion_tokens ? "true" : "false", rec_ms);
        }
        u.output_ids_hash = strf("%016llx", (unsigned long long)out_hash);
        if (!u.continue_mode.empty()) { u.engine_json += ",\"continue\":"; json_quote(u.engine_json, u.continue_mode); }
        u.engine_json += strf(",\"prompt_cache\":\"%s\",\"prompt_cache_tokens\":%lld", !cache.enabled() ? "off" : pc_tokens ? "hit" : "miss", pc_tokens);
        if (pc_tokens) u.engine_json += strf(",\"prompt_cache_load_ms\":%.0f", pc_ms);
        if (pc_saved) u.engine_json += strf(",\"prompt_state\":\"%s\"", pc_saved);
        if (g_mtp.on) {                                // --mtp-spec: steps with two tokens, and how many of them gave both
            const EngineStats::SpecStats& x = eng.stats().spec;
            const u64 kept = x.n_kept() - sp0.n_kept(), drop = x.n_dropped() - sp0.n_dropped();
            u.engine_json += strf(",\"mtp\":{\"guesses\":%llu,\"right\":%llu,\"steps_two\":%llu,\"kept\":%llu,\"tokens_in_pauses\":%llu}", (unsigned long long)(x.seen - sp0.seen),
                                  (unsigned long long)(x.right - sp0.right), (unsigned long long)(kept + drop), (unsigned long long)kept, (unsigned long long)(x.paused - sp0.paused));
        }
        if (!r.session.empty()) { u.engine_json += ",\"session\":"; json_quote(u.engine_json, r.session); u.engine_json += strf(",\"session_load_ms\":%.0f", session_ms); }
        if (aside) u.engine_json += strf(",\"put_aside\":\"%s\",\"put_aside_ms\":%.0f", aside, aside_ms);
        if (!u.stopped_by.empty()) u.engine_json += ",\"stopped_by\":\"" + u.stopped_by + "\"";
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
        const OutputParser p_cut = p;      // A11: before the flush, so that a character split by the cut can still complete
        p.finish(&d);
        emit();
        if (!stopped) {      // before the answer is remembered: the characters held back by the stop matcher belong to it
            announce((int)p.tool_calls.size() - 1);      // a call cut before its [ARGS] (length) is still reported
            flush_stop();
        }
        // the answer as a whole (A11: a continue extends the partial answer it was given, or the cut one)
        std::string full_content = content, full_reasoning = reasoning;
        bool hidden = !r.include_reasoning;
        if (cont_state) {
            const ChatMessage& a = r.messages.back();      // the texts as the client holds them
            full_content = a.content + content;
            full_reasoning = (a.reasoning.empty() ? prev_cut->reasoning : a.reasoning) + reasoning;
            hidden = hidden || prev_cut->hidden;
        } else if (r.cont) {
            full_content = r.messages.back().content + content;
            full_reasoning = r.messages.back().reasoning + reasoning;
        }
        last.content = full_content;
        last.reasoning = full_reasoning;
        last.calls = p.tool_calls;
        last.hidden = hidden;
        // A11: an answer cut by max_tokens that the engine can go on with (not after a stop string or a tool call)
        if (why == FinishReason::Length && !stopped && last_t >= 0 && p.tool_calls.empty() && eng.pos() + 1 < ctx) {
            auto c = std::make_shared<Cut>(tok);
            c->msgs = last.msgs;
            c->effort = r.reasoning_effort;
            c->tools_json = r.tools_json;
            c->content = full_content;
            c->reasoning = full_reasoning;
            c->hidden = hidden;
            c->pending = last_t;
            c->smp = smp;
            c->parser = p_cut;
            c->gen_ids = std::move(gen_ids);
            c->reasoning_tokens = reasoning_base + u.reasoning_tokens;
            c->seed = u.seed_used;
            c->seeded = seeded;
            c->reproducible = repro;
            cut = std::move(c);
        }
        // A7: after a stop string the engine state holds text the client never sees: no message-level continuation
        // (last.eos stays false; the held ids can still match as a token prefix, which is exact)
        if (stopped) sink.stop_matched(stopm.which());
        if (why != FinishReason::Length && !stopped && !sink.cancelled()) last.eos = true;
        if (tr && !r.save_to.empty() && last.eos && why == FinishReason::ToolCalls) {      // a job: its state after this step
            const u64 fr = disk_free_bytes(r.save_to);
            SideInfo si;
            si.conv = last;
            tr->note = fr && fr < state_bytes(held.size()) + ((u64)2 << 30) ? "not enough free space on the disk" : save_state(r.save_to, si);
            tr->saved = tr->note.empty();
        }
        u.trace = tr;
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

// A fatal error while the model loads (die -> exit(1)): /health shows "error" for 5 s, then the process ends with 1.
static std::atomic<bool> g_serve_loading{false};
static void serve_load_failed() {           // atexit
    if (!g_serve_loading.exchange(false)) return;
    {
        hooks::LoadState& ls = hooks::load_state();
        std::lock_guard<std::mutex> g(ls.mu);
        if (ls.error.empty()) ls.error = "the model could not be loaded (the reason is in the server log)";
    }
    fflush(stderr);
    Sleep(5000);
    guard::remove_token_file();
    _exit(1);                                // the HTTP threads still run: no static destruction under them
}

// The GPU layer reports a lost device through hooks::device_lost(): the server answers 503 device_lost for 2 s, then the
// process ends with exit code 3 (start.ps1 starts it again). The engine thread may hang in the driver by then.
static void watch_device() {
    std::thread([] {
        while (!hooks::device_lost().load()) Sleep(200);
        fprintf(stderr, "serve: the GPU is no longer available: stopping with exit code 3\n");
        fflush(stderr);
        Sleep(2000);
        guard::remove_token_file();
        _exit(3);
    }).detach();
}

static int cmd_serve(const Args& a) {
    fprintf(stderr, "nc %s (commit %s) serve\n", build_version().c_str(), build_commit().c_str());
    // options of nc run that would only cost here: refused on the command line, left out when nc.toml gives them to every command
    std::vector<std::string> not_here;
    for (const auto& [k, idle] : {std::pair<const char*, const char*>{"lookup", "0"}, {"mtp-spec", "off"}}) {
        if (!a.has(k) || (strcmp(k, "lookup") ? a.str(k) != "probe" : a.integer(k, 0) == 0)) continue;
        const std::string given = std::string("--") + k + " " + a.str(k);
        if (config::on_command_line(k)) die("%s works with nc run%s, not with nc serve", given.c_str(), strcmp(k, "lookup") ? "" : " and nc abbench");
        fprintf(stderr, "warning: %s of the configuration file does nothing in nc serve: %s is used\n", given.c_str(), idle);
        not_here.push_back(k);
    }
    // open to other computers? (src/server/remote.h): refused here, before anything listens, without a good key
    const std::string host = a.str("host", "127.0.0.1");
    const char* env_key = getenv("NC_API_KEY");
    const std::string api_key = !a.str("api-key").empty() ? a.str("api-key") : env_key ? env_key : "";
    remote::Options door;
    if (const std::string e = remote::configure(a.kv, host, api_key, door); !e.empty()) die("serve: %s", e.c_str());
    // the other serve options are checked before the model is loaded too (a bad --port was reported after
    // 10 s of loading; --max-tokens 0 or less silently became 1 token per request, the API's lower clamp)
    const int port = a.integer("port", 8080), queue = a.integer("queue", 4), default_max = a.integer("max-tokens", 0);
    if (port < 0 || port > 65535) die("serve: --port %d outside 0..65535 (0 = any free port)", port);
    if (queue < 0) die("serve: --queue must be >= 0");
    if (a.has("max-tokens") && default_max < 1) die("serve: --max-tokens (the default of a request without max_tokens) must be >= 1");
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
    // The HTTP server answers before the model is loaded (A2): /health reports the load phase, the engine routes answer
    // 503 model_loading, the page and the workspace work. The generator and the tokenizer are filled in below, before
    // set_ready(); until then the server reads neither.
    Session s;
    Tekken tok;
    EngineGenerator gen(s, tok, a.str("model-name", "mistral-5-nano"));
    gen.default_max = default_max;
    RequestLog reqlog;                            // A15; outlives the server
    LiveStats live;                               // /health "engine" ("" until the first publication)
    BuildIdentity bid;
    bid.kv = a.str("kv", kDefaultKv);
    ApiOptions o;
    o.start_loading = true;
    o.version_json = build_json(bid);
    o.page_html = std::move(page);
    o.health_extra = [&live] { return live.json(); };
    o.metrics_extra = [&live] { return live.metrics(); };
    o.on_shutdown = [] { std::thread(stop_server).detach(); };       // stop() joins the I/O threads: not on one of them
    o.http.bind = host;
    o.http.port = port;
    o.http.max_body_bytes = (size_t)64 << 20;     // 64 MiB for multi-image base64 chat payloads and file uploads
    std::string data_dir;
    {
        std::string data = a.str("data-dir");      // default <root>\data (common/program_dir.h)
        if (data.empty()) data = config::root_dir() + "\\data";
        data = full_path(data);
        data_dir = data;
        // A13 snapshots, A14 prompt cache (off by default)
        const double sgb = a.num("sessions-gb", 64), cgb = a.num("prompt-cache-gb", 0);
        const int cmin = a.integer("prompt-cache-min", 4096);
        if (!(sgb >= 0 && sgb <= 1e6)) die("serve: --sessions-gb must be >= 0 (0 = no snapshots)");
        if (!(cgb >= 0 && cgb <= 1e6)) die("serve: --prompt-cache-gb must be >= 0 (0 = off)");
        if (cmin < 2) die("serve: --prompt-cache-min must be >= 2");
        gen.snaps.open(data + "\\sessions", (u64)(sgb * 1073741824.0));
        // recordings of the internals API: only written when a request asks for one
        const double igb = a.num("internals-gb", 2);
        if (!(igb >= 0 && igb <= 1e6)) die("serve: --internals-gb must be >= 0 (0 = no files)");
        gen.recordings.open(data + "\\internals", (u64)(igb * 1073741824.0));
        gen.recordings.add_keeper();
        hooks::add_route("/api/internals", [&gen](const hooks::HttpCall& c, hooks::HttpReply& rp) { return gen.recordings.route(c, rp); });
        hooks::add_feature("internals", [] { return true; });
        gen.cache.open(data + "\\prompt-cache", (u64)(cgb * 1073741824.0), cmin);
        // A15 request log: counts, times and hashes, one line per job; text only with --log-content
        const std::string rl = a.str("request-log", data + "\\logs\\requests.jsonl");
        if (!http::iequals(rl, "off")) {
            if (const std::string e = reqlog.open(rl); e.empty()) {
                o.request_log = [&reqlog](std::string l) { reqlog.write(std::move(l)); };
                o.log_content = a.has("log-content");
                if (o.log_content) fprintf(stderr, "serve: --log-content: the request log holds the text of the conversations\n");
            } else if (a.has("request-log")) die("serve: --request-log: %s", e.c_str());
            else fprintf(stderr, "warning: no request log: %s\n", e.c_str());
        }
        std::string wd = a.str("workspace-dir");
        if (wd.empty()) wd = data + "\\workspace";
        if (!http::iequals(wd, "off") && !http::iequals(wd, "none")) o.workspace_dir = full_path(wd);
    }
    o.api_key = api_key;
    o.door = door;
    // --allow-host NAME[,NAME]: more names in the Host header (a name of this PC on the network, a reverse proxy)
    for (std::string l = a.str("allow-host"), n; !l.empty();) {
        const size_t c = std::min(l.find_first_of(",;"), l.size());
        n = l.substr(0, c);
        l.erase(0, c + 1);
        n.erase(std::remove(n.begin(), n.end(), ' '), n.end());
        if (n.empty()) continue;
        if (n.find_first_of(":/*[]") != std::string::npos) die("serve: --allow-host %s: give the name alone, without http://, port or wildcard", n.c_str());
        o.allow_hosts.push_back(n);
    }
    o.max_queue = queue;
    o.log = [](const std::string& l) { fprintf(stderr, "%s\n", l.c_str()); };
    if (const std::string n = remote::notice(a.kv, door); !n.empty()) fprintf(stderr, "warning: %s\n", n.c_str());
    // the model's tools (src/tools/register.h): settings and logs in --data-dir, the sandbox clean-up, the MCP servers
    for (const char* k : {"tools", "mcp"})
        if (a.has(k) && a.str(k) != "on" && a.str(k) != "off") die("serve: --%s must be on or off", k);
    caps::set_data_dir(a.str("data-dir"));
    caps::set_tools(a.str("tools", "on") == "on");
    caps::start_mcp(a.str("mcp", "off") == "on");
    // recorded runs and jobs (src/runs/jobs.h)
    if (a.has("record") && a.str("record") != "on" && a.str("record") != "off") die("serve: --record must be on or off");
    const double rgb = a.num("record-gb", 2);
    if (!(rgb > 0 && rgb <= 1e6)) die("serve: --record-gb must be above 0 (--record off records nothing)");
    runs::open(data_dir, a.str("record", "on") == "on", rgb);
    if (runs::recorder().on()) o.on_step = [](const StepRecord& r) { runs::recorder().step(r); };
    if (a.has("put-aside") && a.str("put-aside") != "on" && a.str("put-aside") != "off") die("serve: --put-aside must be on or off");
    const double pam = a.num("put-aside-minutes", 15);
    if (!(pam >= 0 && pam <= 1e6)) die("serve: --put-aside-minutes must be >= 0 (0 = no limit)");
    gen.max_points = a.integer("restore-points", gen.max_points);
    if (gen.max_points < 0 || gen.max_points > 32) die("serve: --restore-points must be in [0, 32]");
    ApiServer srv(gen, o);
    privacy::start(&gen.snaps, &gen.cache, &reqlog);       // "forget this" works while the model loads
    if (std::string e = srv.start(); !e.empty()) die("serve: %s", e.c_str());
    // behind the start: it deletes what is left there, which may be the file of the server that has this port
    gen.park.open(data_dir + "\\runs\\parked.ncsess", a.str("put-aside", "on") == "on", (long long)std::ceil(pam * 60000));
    // the token of this start, for scripts of this account (guard.h); deleted at every exit
    atexit(guard::remove_token_file);
    if (std::string e = guard::write_token_file(data_dir, strf("http://%s:%d", host == "0.0.0.0" ? "127.0.0.1" : host == "::" ? "[::1]" : host.find(':') != std::string::npos ? ("[" + host + "]").c_str() : host.c_str(), srv.port()),
                                                srv.port(), srv.token()); !e.empty())
        fprintf(stderr, "warning: no token file for scripts: %s\n", e.c_str());
    if (!o.page_html.empty() && o.page_html.find("__NC_NONCE__") == std::string::npos)
        fprintf(stderr, "warning: --page: the page has no __NC_NONCE__: its scripts and styles are blocked (docs: write <script nonce=\"__NC_NONCE__\">)\n");
    {
        static bool registered = false;
        if (!registered) { atexit(serve_load_failed); registered = true; }
    }
    g_serve_loading = true;
    hooks::set_load("checkpoint", -1);
    s.ck = Checkpoint::open(ckpt_dir(a), a.str("params"));
    tok = Tekken::load(s.ck.dir() + "/tekken.json");
    tok.check_model_vocab(s.ck.cfg.vocab);
    hooks::tokenize() = [&tok](std::string_view t) { return tok.encode(t); };      // const Tekken: thread-safe
    Args aa = a;
    aa.cmd = "run";              // the run defaults (FP8 caches, lookahead, 12-bit packing)
    aa.serving = true;           // game mode
    for (const std::string& k : not_here) aa.kv.erase(k);
    open_session(aa, s, false, -1, "tier");
    hooks::set_load("warmup", -1);
    warm_up(s, tok.bos, g_gpu_sample);
    if (vision::VisionEncoder::available(s.ck)) {
        gen.vision.reset(new vision::VisionEncoder(s.ck));
    }
    live.tiers = s.tiers != nullptr;
    live.sample_vram();
    live.publish(s);
    gen.live = &live;
    gen.publish_state();
    bid = build_identity_of(s);
    { std::lock_guard<std::mutex> g(gen.pub_mu); gen.build = build_json(bid); }      // constant from here on
    g_serve_loading = false;
    {
        std::lock_guard<std::mutex> g(g_srv_mu);      // before set_ready(): POST /api/admin/shutdown needs it
        g_srv = &srv;
    }
    srv.set_ready(build_json(bid), system_fingerprint(bid));
    hooks::set_load("ready", 1);
    watch_device();
    runs::start({[&srv](const LocalChat& q) { return srv.local_chat(q); }, [&srv] { return srv.build_json(); },
                 [&tok](const std::vector<int>& ids) { return tok.decode(ids, true); }, {}});
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    // the line starts with "serve: http" (scripts wait for it); the product names itself after the address
    fprintf(stderr, "serve: http://%s:%d/ (ChonkStream; model %s, context %d, queue %d%s%s%s)\n", host.c_str(), srv.port(), gen.id.c_str(),
            s.eng->options().max_ctx, o.max_queue, gen.vision ? ", vision" : "",
            o.api_key.empty() ? "" : ", API key required", o.page_html.empty() ? "" : ", page from --page");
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
    gen.park.close();                            // before the jobs, whose tool call over HTTP can last a minute: a script that waits may end this process
    runs::stop();
    privacy::stop();
    guard::remove_token_file();
    caps::stop_mcp();
    SetConsoleCtrlHandler(on_ctrl, FALSE);
    {
        std::lock_guard<std::mutex> g(g_srv_mu);
        g_srv = nullptr;
    }
    const ApiStats st = srv.stats();
    fprintf(stderr, "serve: stopped; %llu chat requests: %llu completed, %llu cancelled, %llu busy, %llu errors\n", st.chat_requests, st.completed,
            st.cancelled, st.rejected_busy, st.errors);
    if (quit.joinable()) quit.detach();          // may still be blocked in fgets; the process ends below
    hooks::tokenize() = nullptr;                 // tok goes out of scope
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
        FILE* f = open_path(a.str("out"), L"wb");
        if (!f) die("cannot write %s", a.str("out").c_str());
        fputs(s.c_str(), f);
        fclose(f);
    }
    return 0;
}

int main() {
    pin_start_dir();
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
    if (a.cmd == "version" || a.has("version")) { printf("%s\n", version_line().c_str()); return 0; }     // loads nothing
    if (a.cmd.empty() || a.cmd == "help" || a.has("help")) { fputs(USAGE, stdout); return a.cmd.empty() && !a.has("help") ? 2 : 0; }
    {   // "nc <name>" commands of the other parts (hooks.h): they need no model
        static const std::set<std::string> builtin = {"run", "bench", "abbench", "check", "tokens", "usage", "topics", "logits", "score", "serve"};
        auto it = hooks::commands().find(a.cmd);
        if (!builtin.count(a.cmd) && it != hooks::commands().end() && it->second) {
            std::map<std::string, std::string> kv = a.kv;
            if (!kv.count("_args")) kv["_args"] = "";
            return it->second(kv);
        }
    }
    configure_kernel_cache(a);           // before any GPU work (gpu::init)
    if (a.cmd == "run") return cmd_run(a);
    if (a.cmd == "bench") return cmd_bench(a);
    if (a.cmd == "abbench") return cmd_abbench(a);
    if (a.cmd == "check") return cmd_check(a);
    if (a.cmd == "tokens") return cmd_tokens(a);
    if (a.cmd == "usage") return cmd_usage(a);
    if (a.cmd == "topics") return cmd_topics(a);
    if (a.cmd == "logits") return cmd_logits(a);
    if (a.cmd == "score") return cmd_score(a);
    if (a.cmd == "serve") return cmd_serve(a);
    die("unknown command \"%s\"\n%s", a.cmd.c_str(), USAGE);
}
