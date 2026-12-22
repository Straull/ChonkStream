// internals.h - the recording format and the files of the internals API (docs/next/internals.md): what the engine chose
// while it computed each generated token. Opt-in per request ("internals" of POST /v1/chat/completions); nothing here
// touches the engine (src/main.cpp takes the values from Engine::set_record / read_hidden / fetch_logits).
//
// One record per generated token, for the forward pass that PRODUCED it (that pass read the token before it). All
// numbers little-endian, every part a multiple of 4 bytes long:
//   u32 size       bytes of the whole record, this word included
//   u32 index      0 for the first generated token of the request, then 1, 2, ...
//   i32 position   position in the sequence of the token the pass read
//   i32 input_id   id of that token (-1: an image patch)
//   i32 token_id   id of the generated token
//   u32 flags      1 experts, 2 attention, 4 hidden, 8 top logits: the parts that follow, in this order;
//                  16 = token_id was forced (max_reasoning_tokens), not sampled
//   u32 n_attended positions per attention block in the attention part; 0 = every position 0..position was attended
//   u32 n_top      entries of the top-logits part
//   experts        f32 weight[M][K], u16 expert[M][K], u8 tier[M][K], 0..3 bytes of padding
//   attention      u32 position[A][n_attended], ascending
//   hidden         f32 [dim]
//   top logits     i32 id[n_top], f32 raw_logit[n_top], highest first (equal values: the lower id first)
// M, K, A, dim and the block numbers are in the header, a JSON object: the first event of a stream, or the start of a file:
//   "NCINTRN1", u32 length of the header text (padded with spaces to a multiple of 4), the header, the records.
#pragma once
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "../common/base.h"
#include "hooks.h"

namespace nc::internals {

constexpr int kVersion = 1;
enum Flag : u32 { EXPERTS = 1, ATTENTION = 2, HIDDEN = 4, TOP_LOGITS = 8, FORCED = 16 };

struct Shape {                                 // constant over one recording
    std::vector<int> moe_blocks, attn_blocks;  // block numbers
    int top_k = 0, n_experts = 0, attn_topk = 0, dim = 0, vocab = 0, n_top = 0;
    u32 parts = 0;                             // EXPERTS | ATTENTION | HIDDEN | TOP_LOGITS
    size_t max_record_bytes() const;           // a token in the sparse-attention regime
};
// id, model: of the request; build: a JSON object text or ""; conversation: the client's id of it or "" (for "forget this")
std::string header_json(const Shape& s, const std::string& id, long long created, const std::string& model, const std::string& build,
                        const std::string& conversation = "");

struct Token {
    int index = 0, position = -1, input_id = -1, token_id = -1;
    bool forced = false;
    const u16* expert = nullptr;               // [M][K]
    const f32* weight = nullptr;
    const u8* tier = nullptr;                  // 0 VRAM, 1 RAM, 2 SSD, 3 unknown
    int n_attended = 0;
    const int* attended = nullptr;             // [A][n_attended]
    const f32* hidden = nullptr;               // [dim]
    const int* top_id = nullptr;               // [n_top]
    const f32* top_logit = nullptr;
};
std::string encode(const Shape& s, const Token& t);
std::string base64(std::string_view bytes);

// <data>\internals\<request id>.nci. A file is written as .part and gets its name when the answer is complete.
class Store {
  public:
    class Writer {
      public:
        ~Writer();                             // not finished: the file is deleted
        void header(const std::string& json);
        bool append(std::string_view record);  // false: no room (quota, disk): the file stays as it is, append no more
        bool finish();
        u64 bytes() const { return n_; }
      private:
        friend class Store;
        FILE* f_ = nullptr;
        std::string part_, path_;
        u64 n_ = 0, limit_ = 0;
        bool ok_ = true;
    };
    void open(const std::string& dir, u64 quota);        // creates nothing; deletes what a killed server left unfinished
    void add_keeper();                                   // "forget this" and retention (privacy.h) know the files; this object stays alive
    bool enabled() const { return quota_ > 0 && !dir_.empty(); }
    // a new file; null: status and message say why (507 no room, 500)
    std::unique_ptr<Writer> create(const std::string& id, int& status, std::string& message);
    // GET /api/internals; GET (?offset=N&length=M, at most 16 MB per answer), DELETE /api/internals/<id>. Any thread.
    bool route(const hooks::HttpCall& c, hooks::HttpReply& r) const;
    u64 used() const;
  private:
    std::string path(const std::string& id) const { return dir_ + "\\" + id + ".nci"; }
    std::string dir_;
    u64 quota_ = 0;
};

} // namespace nc::internals
