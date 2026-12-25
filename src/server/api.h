// api.h — OpenAI-compatible HTTP API ("nc serve") on top of an abstract Generator. Link with http.cpp,
// src/load/json.cpp and -lws2_32. No dependency on the engine: the engine implements Generator (see the end of
// this comment) and main.cpp runs ApiServer::run() on the thread that owns the engine.
//
// Endpoints
//   GET  /                     one self-contained chat page (inline HTML/JS/CSS, streaming, no external resource), or
//                              ApiOptions::page_html (nc serve --page FILE) with the same headers and content policy
//   GET  /health               (no key needed) {"status":"ok"|"loading"|"error"|"device_lost","model":...,"busy":bool,
//                              "queued":n[,"loading":{"phase":...,"progress":p,"elapsed_ms":t[,"error":...]}],"vision":bool,
//                              "workspace":bool[,"context_length":n],"version":{...},"features":{"tokenize":bool,
//                              "sessions":bool,<hooks::features()>}[,<hooks::health() members>][,"engine":{...}]}
//                              "engine": ApiOptions::health_extra, when set and not empty. A server open to other
//                              computers adds "access" (remote.h); a remote visitor without the key gets only that
//   GET  /v1/models            {"object":"list","data":[{"id":...,"object":"model","created":...,"owned_by":"nc",
//                              ...,"system_fingerprint":...}]}
//   GET  /v1/models/<id>       the model object, 404 for another id
//   POST /v1/chat/completions  OpenAI chat completions, stream false (JSON) or true (server-sent events)
//   POST /v1/tokenize          {"text":s} | {"texts":[s,...]} | {"messages":[...],...} -> token counts (Generator::count_*)
//   POST /v1/detokenize        {"ids":[...],"keep_special":bool} -> {"object":"detokenize","text":...}
//   GET  /v1/requests          the running job and the queued ones (id, kind, state, position, token counts)
//   POST /v1/requests/<id>/cancel   removes a queued job or cancels the running one; 404 if finished or unknown
//   GET  /api/sessions         named snapshots (A13): list; POST saves the engine's state, or renders and reads "messages"
//   GET | DELETE /api/sessions/<name>   its sidecar / deletes it;  POST /api/sessions/<name>/load   restores it
//   GET | DELETE /api/prompt-cache      the on-disk prompt cache (A14): index and totals / wipes it
//   GET  /metrics              Prometheus text (A15): requests, tokens, tiers, queue, hooks::metrics()
//   POST /api/admin/vram       {"mode":"normal"|"reduced"|"freed"[,"vram_gb":x]} (A16): an engine job calling
//                              hooks::vram_ctl(); 501 when the slot is empty
//   POST /api/admin/shutdown   {} -> 202 {"stopping":true}, then ApiOptions::on_shutdown; loopback clients only
//   /api/<prefix>...           routes registered in hooks::routes() (src/server/hooks.h), after the built-in ones
//
// Loading (ApiOptions::start_loading): the server answers before the model is ready. Until set_ready(): /health says
// "loading" with hooks::load_state(), /v1/*, /api/sessions* and /api/admin/* answer 503 model_loading (Retry-After: 2);
// GET /, the workspace routes and the hook routes work. Chat responses carry X-Request-Id (errors included).
//   HEAD on every GET route (headers only), OPTIONS on every route (204 + Allow). Anything else: 404 / 405 (JSON).
//
// Request body of /v1/chat/completions (Content-Type application/json, UTF-8; anything not listed is ignored):
//   messages            required, non-empty array of {role, content}. role: "system" (or "developer", same thing),
//                       "user", "assistant". content: string, null, or an array of {"type":"text","text":...} parts
//                       (joined with "\n"; any other part type -> 400). User messages that follow each other are joined
//                       into one, "\n\n" between their texts (join_user). An assistant message may carry its earlier
//                       reasoning in "reasoning_content" (or "reasoning"): it is replayed as [THINK]...[/THINK], which
//                       keeps the conversation a token prefix of the engine state (see "state reuse" below).
//                       An assistant message may carry "tool_calls":[{"id","type":"function","function":{"name",
//                       "arguments":"<string>"}}] (content null or a string; arguments as an object -> 400 invalid_tools).
//                       role "tool" {"tool_call_id","content"}: content a string or text parts; it must follow an
//                       assistant message with tool_calls or another tool message (else 400 invalid_conversation).
//   tools               array of at most 128 {"type":"function","function":{"name","description"?,"parameters"?}}
//                       (name ^[A-Za-z0-9_-]{1,64}$; else 400 invalid_tools), rendered as [AVAILABLE_TOOLS] with
//                       tools_json_canonical() (src/tok/chat.h). tool_choice "auto" (default) | "none" (the tools block
//                       is still rendered, [TOOL_CALLS] is banned: full-logit sampling, opt-in); "required" or an
//                       object -> 400 not_supported. parallel_tool_calls is ignored.
//   max_tokens | max_completion_tokens   integer >= 1; without one: GeneratorInfo::default_max_tokens; clamped to
//                       ApiOptions::max_tokens_cap (0 = the context length)
//   temperature [0,2], top_p (0,1], seed (integer, any int64), stream (bool), stream_options.include_usage (bool)
//   reasoning_effort    extension: "low" | "high" | "max" (default GeneratorInfo::default_effort), or a name of another
//                       vendor, mapped by effort_level(): none, minimal -> low; medium -> high; xhigh -> max
//   top_k (integer >= 0), min_p [0,1)    extensions (same meaning as the CLI sampler)
//   stop                a string or an array of at most 4 strings of 1..256 bytes ("" / [] / null = none): the answer
//                       ends before the earliest match in the CONTENT (never streamed); the choice gets "stop_reason"
//                       (the matched string, or null) whenever the request had stop strings.
//   logprobs (bool), top_logprobs 0..20 (> 0 needs logprobs): choice "logprobs":{"content":[...],"reasoning_content":
//                       [...]} of the raw logits (full-row sampling, same tokens); per chunk when streaming.
//   presence_penalty, frequency_penalty [-2, 2]; logit_bias {"<id>": [-100, 100]} (at most 1024, -100 = banned):
//                       opt-in, they change the tokens (full-row sampling).
//   max_reasoning_tokens integer >= 1 (A10, opt-in): once that many reasoning tokens were generated, [/THINK] is
//                       forced (no draw); the choice gets "reasoning_truncated":true.
//   include_reasoning   bool, default true (A10): false sends no reasoning (usage still counts it).
//   continue            bool (A11): the last message is an assistant message, the partial answer to continue (its
//                       tool_calls -> 400 not_supported). usage.engine.continue = "state" (exact continuation of the
//                       answer the engine still holds) or "rendered" (the partial answer rendered open).
//                       "continue_final_message": true (vLLM, llama.cpp) means the same.
//   internals           object, opt-in (docs/API.md; loopback clients only, the tokens do not change): {"experts",
//                       "attention","hidden": bool, "top_logits": 0..100, "output": "stream"|"file"}. "stream" (the default
//                       with stream:true): chunks with "choices":[] and "internals":{"header":{...}}, then one {"index",
//                       "token_id","record":"<base64>"} per generated token (src/server/internals.h), before its text.
//                       "file": GET /api/internals/<request id>. The answer (final chunk) gets a top-level "internals"
//                       summary {"output","records","bytes","truncated","record_ms"}.
//   no seed             the server draws one in [0, 2^53) and reports it in "recipe" (A12).
//   session             "NAME" (A13): the snapshot the conversation starts from; it is loaded unless the engine already
//                       holds it. 404 not_found, 409 session_incompatible, 409 session_mismatch (not a prefix).
//   save_prompt_state   bool (A14): the state after the prompt goes to the prompt cache before the first token.
//   incognito           bool: nothing of this request goes to the disk (no prompt cache, no snapshot of its state, no line
//                       in the request log). The tokens are the same.
//   conversation        "ID" ([A-Za-z0-9_-], at most 64): the client's name of the conversation. It is written next to
//                       what is saved from it, so that "forget this" finds it (privacy.h). The tokens are the same.
//   stream_options.include_progress  bool (A4), with stream: ": progress {...}" comment lines while the prompt is read.
//                       Without it: the headers after 1 s, then a ": keep-alive" comment line every 10 s without output.
//   accepted only with their neutral value (else 400): n = 1, response_format = {"type":"text"}.
// Errors are {"error":{"message":...,"type":...,"param":...,"code":...}} with 400 (malformed JSON, invalid UTF-8,
// wrong field type or range, conversation refused by Generator::check), 401 (API key), 403 (Host header not local, a route
// closed to other computers), 429 (too many wrong keys, Retry-After),
// 404, 405, 413 (body > http.max_body_bytes), 415 (not application/json), 503 (queue full, Retry-After: 1).
// The JSON body is validated by json_validate() (strict RFC 8259, raw strings must be valid UTF-8, no duplicate
// keys, depth <= 64, <= 200000 values) BEFORE it is given to nc::Json, whose errors are fatal.
//
// Response (stream false):
//   {"id":"chatcmpl-...","object":"chat.completion","created":unix,"model":id,"choices":[{"index":0,
//    "message":{"role":"assistant","content":"..."|null,"reasoning_content":"..."(only if any)[,"tool_calls":[{"id":"call_<24 hex>",
//    "type":"function","function":{"name":...,"arguments":"<the generated text, white space stripped>"}}]]},
//    "finish_reason":"stop"|"length"|"tool_calls"}],      (content is null when calls exist and it is only white space)
//    "usage":{"prompt_tokens":p,"completion_tokens":c,"total_tokens":p+c,"prompt_tokens_details":{"cached_tokens":k},
//             "completion_tokens_details":{"reasoning_tokens":r}[,"engine":{...}]},   (engine: Usage::engine_json, when set)
//    "recipe":{"seed","temperature","top_p","min_p","top_k","reasoning_effort","max_tokens","max_reasoning_tokens",
//              "penalties","system_fingerprint","prompt_tokens","cached_tokens","ingest","prompt_ids_hash",
//              ("reasoning_effort_sent" too when the request named another effort than the one used)
//              "output_ids_hash","reproducible"}}    (A12; also on the final chunk, the one with finish_reason)
// Response (stream true): 200 text/event-stream, chunked; events "data: <json>\n\n":
//   {"object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
//   then deltas {"content":"..."} or {"reasoning_content":"..."} or, for a tool call, {"tool_calls":[{"index":i,"id":...,
//   "type":"function","function":{"name":...,"arguments":""}}]} once its name is complete, then {"tool_calls":[{"index":i,
//   "function":{"arguments":"<piece>"}}]}, then {"delta":{},"finish_reason":"stop"|"length"|"tool_calls"},
//   then (stream_options.include_usage) a chunk with "choices":[] and "usage", then "data: [DONE]".
//   The headers are sent when the generator produces its first event, so an error raised before any text (e.g. a
//   prompt longer than the context) is still a plain HTTP error; an error after text is sent as
//   data: {"error":{...}} followed by data: [DONE].
// Every delta is valid UTF-8: the sink holds back a multi-byte character split across calls and replaces invalid
// bytes by U+FFFD (Utf8Stream), whatever the generator sends. A character left incomplete on one channel when the
// other channel speaks (or at the end) becomes U+FFFD at that point: deltas keep the order of production.
//
// Scheduling: generation is strictly one request at a time, on the thread that calls ApiServer::run() (the engine is
// not thread-safe). Further chat requests wait in a FIFO of ApiOptions::max_queue entries; when it is full the request
// gets 503 at once. The I/O thread of a waiting or running request watches its client: when the client disconnects
// (or a send fails), the job is removed from the queue, or TokenSink::cancelled() becomes true for the generator.
//
// State reuse (the generator's decision, documented here because the server relies on it): the server passes the
// whole message list of every request. The engine generator renders it to token ids (build_prompt) and compares them
// with the ids its sequence state holds: the previous prompt + the generated tokens it fed back. The last sampled
// token (the EOS, or the token at the length limit) is never fed, so it is not part of the state: it comes back as
// part of the next prompt. If the held ids are a proper prefix of the new ids, only the suffix is fed
// (usage.prompt_tokens_details.cached_tokens = the prefix length); otherwise the engine resets and feeds everything.
// The GDP state cannot be rolled back, so a partial match (e.g. an edited earlier message, a different effort or
// system prompt, a client that drops the reasoning of earlier turns) costs a full prefill — never a wrong answer.
// Exception: the engine generator keeps the state from before the last prompt token in RAM and goes back to it after an
// answer that was stopped or ended at a stop string, and for another try of the same question (Mark in src/main.cpp).
// Re-tokenising the text of a generated answer does not always give back the sampled ids; the generator should
// therefore also recognise, at the level of the messages, "the previous conversation + the answer it produced + one
// user message" and continue from its state (see EngineGenerator in src/main.cpp).
//
// ------------------------------------------------------------------------------------------------ engine side
// class EngineGenerator : public nc::Generator {          // lives in main.cpp (or src/model), sketch:
//   GeneratorInfo info() const override { return {model_id, max_ctx, 1024, "high", 1.0f, 1.0f, 0.005f}; }
//   std::string check(const ChatRequest& r) const override { return chat_error(r.messages, r.reasoning_effort); }
//   void chat(const ChatRequest& r, TokenSink& sink) override {
//     ids = build_prompt(tok, r.messages, r.reasoning_effort);
//     if (ids.size() >= max_ctx) return sink.error(400, "...", "context_length_exceeded");
//     reuse = held ids are a proper prefix of ids ? held.size() : (eng.reset(), 0);   feed ids[reuse..], appending
//             each fed id to held (logits only for the last)
//     OutputParser p(tok); Sampler s({temperature, min_p, top_k, top_p, has_seed ? seed : clock});
//     loop: if (sink.cancelled()) break; tok = s.sample(...); p.feed(tok, &d): REASONING -> sink.reasoning,
//           CONTENT -> sink.content; EOS -> Stop; n == max_tokens or context full -> Length; else eng.step(tok, true)
//     held = every id fed so far (the last sampled token is not fed: the next prompt contains it)
//     sink.finish(reason, {prompt, generated, reuse, reasoning_tokens});
//   }
// };
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../tok/chat.h"       // nc::ChatMessage (header only: no link dependency on the tokenizer)
#include "http.h"
#include "remote.h"

namespace nc {
struct SavedConv;                  // sessions.h

// ------------------------------------------------------------------------------------------------ generator API
// "stop" (EOS) | "length" (max_tokens or context full) | "tool_calls" (EOS after at least one tool call)
enum class FinishReason { Stop, Length, ToolCalls };

// How a state was fed since its last reset: 's' = n token steps, 'p' = one layer-major pass of n tokens, '?' = n tokens
// of unknown origin (a snapshot of an older build). The two ways round differently, so an exact replay repeats them.
struct FeedSeg { char how; int n; };
void feed_add(std::vector<FeedSeg>& f, char how, int n);          // neighbouring steps are one segment
bool feed_is_prefix(const std::vector<FeedSeg>& a, const std::vector<FeedSeg>& b);      // b can go on after a
std::string feed_text(const std::vector<FeedSeg>& f);             // "p1200s34"
bool feed_parse(std::string_view s, std::vector<FeedSeg>& f);

// Everything that decides the tokens of one answer besides the sampling options (flight recorder, src/runs).
struct RunTrace {
    std::vector<int> prompt, output;     // token ids; output = the ids generated by this request, EOS included
    int cached = 0;                      // prompt tokens that were already in the state
    std::vector<FeedSeg> feed;           // of the whole prompt
    unsigned long long rng[4] = {};      // the sampler's random state before the first draw
    int parser_state = 0;                // OutputParser::Channel before the first token (a continued answer: 1 = reasoning)
    int reasoning_base = 0;              // reasoning tokens already spent (continued answer)
    bool images = false;                 // the prompt has image tokens: their embeddings are not kept
    bool penalties_carried = false;      // penalty counts came from an earlier request
    bool saved = false;                  // ChatRequest::save_to was written
    std::string note;                    // why it was not saved, or why the recorded way of feeding could not be repeated
};

struct Usage {
    int prompt_tokens = 0;        // tokens of the rendered prompt (all of them, reused or not)
    int completion_tokens = 0;    // generated tokens (reasoning included)
    int cached_tokens = 0;        // prompt tokens that were already in the engine state (not recomputed)
    int reasoning_tokens = 0;     // generated tokens inside [THINK]...[/THINK]
    std::string engine_json;      // "" = none; else a JSON object text built by the generator (numbers only), sent as
                                  // usage.engine after the standard fields (JSON answer and final usage chunk)
    // A10-A12, filled by the generator (defaults: "not known", the server then uses the request's values)
    bool reasoning_truncated = false;    // A10: the thinking budget forced [/THINK]
    std::string continue_mode;           // A11: "" (not a continue), "state" or "rendered"
    std::string ingest;                  // A12 recipe "ingest" ("token_steps", "pass", "not_run"; "" = null)
    std::string prompt_ids_hash, output_ids_hash;   // A12: FNV-1a 64 of the prompt / generated ids, 16 hex ("" = null)
    bool seed_known = false;             // A12: seed_used is the seed of the sampler that produced the answer (the
    unsigned long long seed_used = 0;    //      first request's on the state path of a continue)
    // A15, filled by the generator (< 0 = not known)
    double prompt_ms = -1, generation_ms = -1, tokens_per_second = -1;
    bool prompt_cache_hit = false;
    std::string stopped_by;              // why an answer with the reason Length ended before max_tokens: "vram" | "context" | ""
    int reproducible = -1;               // A12: -1 = the server decides from the request; 0 / 1 = the generator knows
    std::shared_ptr<const RunTrace> trace;  // filled in when ChatRequest::want_trace
    std::string internals_json;          // "" = none; else a JSON object: the summary of the recording (InternalsRequest)
};

// "internals" of a request (opt-in): what to record for every generated token. It never changes a token.
struct InternalsRequest {
    bool experts = false, attention = false, hidden = false;
    int top_logits = 0;                  // 0..100
    bool file = false;                   // true: written by the generator; false: TokenSink::internals()
    bool any() const { return experts || attention || hidden || top_logits > 0; }
};

struct ChatRequest {
    std::vector<ChatMessage> messages;   // roles "system" (first message only), "user", "assistant" — validated in
                                         // shape by the server; alternation rules are Generator::check's job
    std::string reasoning_effort;        // "low" | "high" | "max": the effort used
    std::string effort_sent;             // the name in the request when it was mapped to another one ("" = it was not)
    int max_tokens = 0;                  // >= 1 (already defaulted and clamped)
    float temperature = 1.0f;            // [0, 2]; 0 = greedy
    float top_p = 1.0f;                  // (0, 1]
    float min_p = 0.0f;                  // [0, 1)
    int top_k = 0;                       // 0 = off
    bool has_seed = false;
    unsigned long long seed = 0;
    bool stream = false;                 // informative only (the sink is the same)
    std::string tools_json;              // "" = no tools; else tools_json_canonical() of the request's "tools"
    bool tool_choice_none = false;       // tool_choice "none" with tools: [TOOL_CALLS] is banned (full-logit path)
    // A7: up to 4 stop strings (1..256 bytes each), matched on the decoded content only (StopMatcher). Empty = none.
    std::vector<std::string> stop;
    // A8: log-probabilities of the raw logits (forces the full-row path; the tokens are unchanged)
    bool logprobs = false;
    int top_logprobs = 0;                // 0..20, > 0 only with logprobs
    // A9 (opt-in, changes the tokens): penalties in [-2, 2]; logit_bias (token id, [-100, 100]), zero entries dropped
    float presence_penalty = 0.0f, frequency_penalty = 0.0f;
    std::vector<std::pair<int, float>> logit_bias;
    // A10: thinking budget (0 = none; opt-in, changes the tokens) and include_reasoning (false: no reasoning sent)
    int max_reasoning_tokens = 0;
    bool include_reasoning = true;
    // A11: "continue": true — the last message is an assistant message, the partial answer to continue
    bool cont = false;
    // A12: no "seed" given: the server drew `seed` in [0, 2^53) (has_seed stays false: the request is not seeded)
    bool seed_drawn = false;
    std::string session;                 // A13: "" = none; else a valid snapshot name
    bool save_prompt_state = false;      // A14: save the state after the prompt in the prompt cache
    bool include_progress = false;       // A4: the sink forwards progress() to the client
    bool incognito = false;              // nothing of it is written to the disk
    std::string conversation;            // the client's conversation id ("" = not given)
    InternalsRequest internals;
    std::string id;                      // "chatcmpl-..." (for logs)
    // ---- set by the server itself, never from a request body (src/runs)
    bool want_trace = false;             // fill in Usage::trace
    bool background = false;             // a job or a replay: the conversation of the user is put aside first (see park in main.cpp)
    std::shared_ptr<const RunTrace> forced; // replay: these prompt ids, fed the same way, from this random state
    std::string state_file;              // start from this state file (as `session`, but a path)
    std::string save_to;                 // write the state here when the answer ends with tool calls
};

// A8: one generated token. bytes = its exact bytes; logprob = log-softmax of the raw logits (temperature 1, before any
// filter or penalty) in double; top = the top_logprobs most likely tokens (bytes, logprob), most likely first.
struct TokenLogprob {
    std::string bytes;
    double logprob = 0;
    std::vector<std::pair<std::string, double>> top;
};

// POST /v1/tokenize with "messages": the rendered prompt and the size of its parts (see PromptCounts in chat.h).
struct TokenCount {
    std::vector<int> ids;
    PromptCounts parts;
    int reusable_tokens = 0;             // ids the engine holds now that a request with these ids would not recompute
    int cache_hit_tokens = 0;            // the longest prompt-cache entry that is a prefix (0: no prompt cache)
};

// Receives the output of one generation. All calls come from the generation thread.
class TokenSink {
  public:
    virtual ~TokenSink() = default;
    // True once the client is gone or the server stops: return from chat() promptly (check at least once per token).
    // Calling finish() after a cancellation is allowed and ignored.
    virtual bool cancelled() const = 0;
    virtual void content(std::string_view utf8) = 0;     // answer text delta (may split UTF-8 characters: handled)
    virtual void reasoning(std::string_view utf8) = 0;   // [THINK] text delta
    // Tool calls (index 0, 1, ...): tool_call() once the name of call `index` is complete (stripped), then its argument
    // text in pieces as generated; the sink strips the surrounding white space. Calls come in index order.
    virtual void tool_call(int index, std::string_view name) { (void)index; (void)name; }
    virtual void tool_args(int index, std::string_view piece) { (void)index; (void)piece; }
    // A8 (only when ChatRequest::logprobs): one generated non-control token of channel 0 (content) or 1 (reasoning),
    // called BEFORE the text of that token is given to content() / reasoning(). Tool-call tokens are not reported.
    virtual void logprob(int channel, const TokenLogprob& lp) { (void)channel; (void)lp; }
    // InternalsRequest with file false: a JSON object to pass on (the header, then one per generated token, before its
    // text). May block while the client reads slowly.
    virtual void internals(std::string json) { (void)json; }
    // A7: the stop string that ended the answer, called just before finish(FinishReason::Stop, ...).
    virtual void stop_matched(std::string_view stop) { (void)stop; }
    // Exactly one of finish() / error() ends a generation; later calls are ignored.
    virtual void finish(FinishReason why, const Usage& usage) = 0;
    // status: 400 for a request the model cannot serve (code e.g. "context_length_exceeded"), 500 for a failure.
    virtual void error(int status, const std::string& message, const std::string& code = "") = 0;
    // Optional: the token counts of the request so far (GET /v1/requests). prompt = rendered prompt tokens, cached =
    // those already in the state, ingested = new prompt tokens fed so far (0 .. prompt - cached), generated and
    // reasoning as in Usage. Cheap (a few relaxed stores): may be called for every token.
    virtual void counts(int prompt, int cached, int ingested, int generated, int reasoning) {
        (void)prompt; (void)cached; (void)ingested; (void)generated; (void)reasoning;
    }
    // A4: new prompt tokens fed so far (done, an estimate inside a layer-major pass) of the total to feed. May be called
    // at any rate: the sink limits what it sends. The first call opens the stream, so errors should come before it (after
    // it, or after ApiOptions::stream_open_ms, they are an error event of the stream instead of an HTTP status).
    virtual void progress(int done, int total, double elapsed_ms) { (void)done; (void)total; (void)elapsed_ms; }
};

// The effort of the model behind a name of reasoning_effort ("" = unknown name). The model knows low, high and max; the
// other names are those of OpenAI and vLLM (docs/API.md has the same table).
const char* effort_level(std::string_view name);
// The user message `next` right after the user message `m`: one message, as Mistral's own library makes it (mistral-common,
// normalize.py, _aggregate_user_messages): "\n\n" between texts of different messages, nothing beside a picture, an empty
// text left out.
void join_user(ChatMessage& m, ChatMessage&& next);

struct GeneratorInfo {
    std::string model_id = "nc";
    int context_length = 4096;
    int default_max_tokens = 1024;
    std::string default_effort = "high";
    float default_temperature = 1.0f, default_top_p = 1.0f, default_min_p = 0.0f;
    bool vision = false;                 // true when the loaded model has a vision encoder
};

// The answer of a snapshot / prompt-cache operation: body is the JSON answer (status < 400), or message / param / code
// describe the error.
struct ApiReply {
    int status = 200;
    std::string body, message, param, code;
    void fail(int st, std::string msg, std::string c = "", std::string p = "") {
        status = st;
        message = std::move(msg);
        code = std::move(c);
        param = std::move(p);
    }
};
// POST /api/sessions
struct SessionSave {
    std::string name, title;             // name: checked by the server (Generator::session_name_ok)
    bool overwrite = false;
    bool from_messages = false;          // true: read `prompt` (messages, effort, tools) and save that state
    ChatRequest prompt;
    std::string sources_json;            // kept in the sidecar as it is: the fingerprints of the files in `prompt`
};

class Generator {
  public:
    virtual ~Generator() = default;
    // Called from I/O threads at any time: must return constant data (no engine access).
    virtual GeneratorInfo info() const = 0;
    // Called from I/O threads, concurrently with chat(), before a request is queued: "" if the request can be
    // served, otherwise the reason (-> 400). Must not touch the engine (e.g. return chat_error(messages, effort)).
    virtual std::string check(const ChatRequest&) const { return ""; }
    // Called on the thread running ApiServer::run(), one request at a time. Must end with sink.finish() or
    // sink.error() unless sink.cancelled() (a missing end becomes a 500 for the client). Exceptions are caught and
    // become a 500; die() ends the process.
    virtual void chat(const ChatRequest& req, TokenSink& sink) = 0;

    // ---- tokenizer (POST /v1/tokenize, /v1/detokenize). Called on I/O threads, concurrently with chat(): use only
    // const data (the tokenizer) and data published under a lock. can_tokenize() false -> 501 not_implemented.
    virtual bool can_tokenize() const { return false; }
    virtual void count_text(std::string_view text, std::vector<int>& ids) const { (void)text; ids.clear(); }
    // the request passed check(); "" or the reason it cannot be rendered (-> 400)
    virtual std::string count_chat(const ChatRequest& req, TokenCount& out) const { (void)req; (void)out; return "not available"; }
    virtual int vocab_size() const { return 0; }
    virtual std::string detokenize(const std::vector<int>& ids, bool keep_special) const { (void)ids; (void)keep_special; return ""; }

    // ---- named snapshots (A13) and the prompt cache (A14). can_sessions() false -> 501 not_implemented. I/O threads,
    // also while the model loads (files only):
    virtual bool can_sessions() const { return false; }
    virtual bool can_prompt_cache() const { return false; }              // the cache is on (/health "features")
    virtual bool session_name_ok(const std::string& name) const { (void)name; return false; }
    virtual void sessions_list(ApiReply& a) { a.fail(501, "snapshots are not available", "not_implemented"); }
    virtual void session_read(const std::string& name, ApiReply& a) { (void)name; sessions_list(a); }
    virtual void session_delete(const std::string& name, ApiReply& a) { (void)name; sessions_list(a); }
    virtual void prompt_cache(bool wipe, ApiReply& a) { (void)wipe; a.fail(501, "the prompt cache is not available", "not_implemented"); }
    // engine thread, as chat(): jobs. The sink is only used for cancelled() and counts().
    virtual void session_save(const SessionSave& q, TokenSink& sink, ApiReply& a) { (void)q; (void)sink; sessions_list(a); }
    virtual void session_load(const std::string& name, TokenSink& sink, ApiReply& a) { (void)name; (void)sink; sessions_list(a); }
    // A15: tokens the conversation state holds now (any thread)
    virtual int context_tokens() const { return 0; }
    // privacy.h: does the state in memory belong to a conversation that `match` accepts (any thread), and drop it (engine
    // thread; false: nothing dropped). match gets the conversation and whether its last request was incognito.
    using StateMatch = std::function<bool(const SavedConv&, bool incognito)>;
    virtual bool state_matches(const StateMatch& match) const { (void)match; return false; }
    virtual bool drop_state_if(const StateMatch& match) { (void)match; return false; }
    // any thread: the part of it that needs no engine, a conversation that only waits in a file. It does not wait for a running answer.
    virtual void drop_waiting(const StateMatch& match) { (void)match; }
    // engine thread: a job has ended and no other one waits (A14 autosave)
    virtual void idle() {}
};

// ------------------------------------------------------------------------------------------------ background work, recorder
struct StepCall { std::string id, name, arguments; };
// One chat request that ended, for the flight recorder. References are valid during the call only.
struct StepRecord {
    const ChatRequest& req;
    const Usage* usage = nullptr;                    // null: it did not end normally
    std::string id, run, kind, outcome;              // run: "" = the recorder finds it; kind "chat" | "job"; outcome "completed" | "cancelled"
    std::string content, reasoning, finish, stop_hit;
    std::vector<StepCall> calls;
    std::string params_json;                         // the sampling options as fields of a chat request (seed as used)
    std::string build_json;
};
// A chat request made by the server itself (a job, a replay). It waits for nobody: it only starts when no client has
// work, and it is given up as soon as a client asks for something ("yielded"); the caller then does it again.
struct LocalChat {
    std::string body;                                // as POST /v1/chat/completions
    std::string kind = "job", run;                   // kind: shown by GET /v1/requests
    std::string conversation;                        // the job id: names its lines in the request log (privacy.h)
    std::string state_file, save_to;
    std::shared_ptr<const RunTrace> forced;
    bool record = true;                              // give it to ApiOptions::on_step
    long long quiet_ms = 0;                          // only when the last client request ended at least this long ago
    std::function<bool()> stop;                      // asked several times per second; true: give up ("stopped")
    std::function<void(int prompt, int fed, int generated)> progress;
};
struct LocalAnswer {
    // "completed" | "error" (status, message, code) | "busy" (not started) | "yielded" | "stopped" | "cancelled" (the
    // cancel route) | "shutdown"
    std::string outcome;
    int status = 200;
    std::string message, code, content, reasoning, finish, id;
    std::vector<StepCall> calls;
    Usage usage;
};

// ------------------------------------------------------------------------------------------------ server
struct ApiOptions {
    http::Options http;                  // bind (default 127.0.0.1), port, limits, timeouts; io_threads is raised to at
                                         // least max_queue + 4 (each waiting chat request holds an I/O thread)
    std::string api_key;                 // "" = none; else "Authorization: Bearer <key>" on /v1/* (constant-time compare)
    remote::Options door;                // open to other computers? what is open to them? (remote.h; needs api_key)
    int max_queue = 4;                   // chat requests waiting behind the running one (0 = no waiting: busy -> 503)
    int max_tokens_cap = 0;              // 0 = GeneratorInfo::context_length
    int stream_open_ms = 1000;           // a streamed answer sends its headers after this time without an event ...
    int keepalive_ms = 10000;            // ... then ": keep-alive" (an SSE comment) after each such time without output
    bool serve_page = true;              // GET /
    std::string page_html;               // GET / body; "" = the built-in page (chat_page_html()); same headers either way
    std::string workspace_dir;           // "" = disabled; else on-disk store for /api/{projects,conversations,files}
    // "" = none; else a JSON object text sent as the "engine" member of /health. Called on I/O threads, concurrently
    // with the generator: it must only read data that is safe to read from any thread (atomics).
    std::function<std::string()> health_extra;
    // A15: "" or Prometheus lines (each ending with '\n') added to /metrics; same rule as health_extra
    std::function<std::string()> metrics_extra;
    // A15: one JSON line per job (chat requests, also the refused ones, snapshots, memory mode); called on any thread,
    // must not block. log_content adds the messages and the answer text.
    std::function<void(std::string)> request_log;
    bool log_content = false;
    // flight recorder: called for every chat request that offers tools or holds tool messages, and for every LocalChat with
    // record, on a thread of the server, before the client gets the end of the answer. Empty: nothing is traced.
    std::function<void(const StepRecord&)> on_step;
    // A16: called on an I/O thread after the 202 of POST /api/admin/shutdown was sent; it must return at once and make
    // another thread call stop(). Empty: 501.
    std::function<void()> on_shutdown;
    // DNS-rebinding guard: requests whose Host is not localhost / 127.0.0.1 / [::1] / the bind address itself / one of
    // allow_hosts (any port) get 403. With a bind address that is not loopback any IP address is accepted too.
    bool check_host = true;
    std::vector<std::string> allow_hosts;            // --allow-host: more names of this server, without port
    std::string token;                               // tests only: a fixed X-NC-Token; "" = a random one (guard.h)
    std::function<void(const std::string&)> log;     // one line per chat request (and server events); may be empty
    // true: start() serves the loading state until set_ready() (Generator::info() is read again there). false: ready
    // at once (the generator is complete when the server is constructed).
    bool start_loading = false;
    std::string version_json = "{}";     // /health "version" until set_ready() gives the final one
    std::string system_fingerprint;      // "" = the field is left out (until set_ready() gives one)
};

// Every chat request ends in exactly one of: completed (the generator finished; also if the client vanished during
// the very last send), cancelled (the client left, or the server stopped, before the end), rejected_busy (503, queue
// full), errors (4xx before queueing, or an error raised by the generator).
struct ApiStats {
    unsigned long long chat_requests = 0, completed = 0, cancelled = 0, rejected_busy = 0, errors = 0;
    int queued = 0;
    bool busy = false;
    http::Stats http;
};

class ApiServer {
  public:
    ApiServer(Generator& gen, const ApiOptions& opt);
    ~ApiServer();                        // stop(); destroy only after run() has returned
    ApiServer(const ApiServer&) = delete;
    ApiServer& operator=(const ApiServer&) = delete;

    std::string start();                 // binds and starts the I/O threads; "" or an error message
    // Loading state only: the model is ready. Reads Generator::info() again; version_json / fingerprint replace the
    // ApiOptions values. Call once, from the engine thread, before run().
    void set_ready(const std::string& version_json, const std::string& system_fingerprint);
    bool ready() const;
    void run();                          // generation loop on the CALLING thread, until stop()
    // Thread-safe, idempotent (also from a console control handler): queued requests get 503, the running one is
    // cancelled, the I/O threads are joined; run() returns once the generator has returned.
    void stop();
    int port() const;
    // Runs one request of the server itself and waits for its end; any thread but the engine's. See LocalChat.
    LocalAnswer local_chat(const LocalChat& q);
    std::string build_json() const;      // the version object of /health
    const std::string& token() const;    // the X-NC-Token of this object (every /api/ route needs it, see guard.h)
    ApiStats stats() const;

    struct Impl;
  private:
    std::unique_ptr<Impl> m_;
};

// ------------------------------------------------------------------------------------------------ helpers (tested)
// Incremental UTF-8 sanitiser: push() returns the longest complete, valid prefix of everything pushed so far
// (invalid sequences replaced by U+FFFD per maximal subpart, Unicode 15 §3.9), holding back an incomplete trailing
// sequence; flush() returns the held-back bytes as U+FFFD (or "").
class Utf8Stream {
  public:
    std::string push(std::string_view bytes);
    std::string flush();
    size_t pending() const { return held_.size(); }
  private:
    std::string held_;
};
// whole-string version (= push + flush). renamed from utf8_sanitize: src/tok/tekken.h declares an nc::utf8_sanitize
// of its own, and nc.exe links both modules.
std::string api_utf8_sanitize(std::string_view bytes);
bool utf8_valid(std::string_view bytes);
// A7: stop strings over a text stream. push() returns the text that can be emitted now: everything before the earliest
// match (then matched() is true and every later push returns ""), or everything except the longest suffix that could
// still be the start of a stop string (held back). flush() returns the held text (end of the content channel).
class StopMatcher {
  public:
    explicit StopMatcher(std::vector<std::string> stops = {}) : stops_(std::move(stops)) {}
    bool enabled() const { return !stops_.empty(); }
    // A11: the answer goes on after `sent`, a text the client has already. A stop string that begins in it is recognised; its first
    // part cannot be taken back. Before the first push().
    void resume(std::string_view sent);
    std::string push(std::string_view text);
    std::string flush();
    bool matched() const { return matched_ >= 0; }
    const std::string& which() const;            // the matched string ("" if none)
  private:
    size_t hold() const;                         // the longest end of buf_ that is the beginning of a stop string
    std::string give(size_t n);                  // the first n bytes of buf_, without those the client has already
    std::vector<std::string> stops_;
    std::string buf_;
    size_t sent_ = 0;                            // that many bytes at the start of buf_ were sent before (resume)
    int matched_ = -1;
};
// Appends `s` as a JSON string literal (with quotes). Invalid UTF-8 becomes U+FFFD; control characters, '"', '\\',
// U+2028 and U+2029 are escaped; '<' '>' '&' are escaped too, so that the output is safe inside HTML <script>.
void json_quote(std::string& out, std::string_view s);
// Strict validation of a JSON text before nc::Json::parse (which dies on errors): "" if valid, otherwise a message
// with the byte offset.
std::string json_validate(std::string_view text, int max_depth = 64, size_t max_values = 200000);
// The chat page served at GET / (for tests).
const char* chat_page_html();

} // namespace nc
