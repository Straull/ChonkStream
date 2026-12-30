// topics.h - a library of past expert routings, used as a prior for the RAM tier (src/tier/tier.h, "LIBRARY OF ROUTINGS").
//
// The library file holds, for each of a number of recorded texts, how often every expert was used per token: one byte per
// expert, nothing else (no text, no token ids, no order of use). While a conversation runs, its own use counts say which of
// those texts it resembles; the experts that such texts use are then evicted last and read back first.
// PLACEMENT ONLY: nothing here can change a token.
//
// File (little endian), `nc topics` writes it:
//   48-byte header  char magic[8] "NCTOPIC1"; u32 version (1), ordinals, experts per ordinal, rows; u64 checkpoint identity
//                   (Tiers::identity(), the one of the usage file); u64 hash of the header (with this field 0) and the rows;
//                   u64 zero
//   rows x ordinals x experts bytes: round(255 * sqrt(uses / tokens)), an expert being used at most once per token and ordinal
// load() refuses, with a reason and without a side effect, whatever is not exactly such a file for this checkpoint: wrong size
// (checked before anything is allocated), magic, version, dimensions, identity or hash. Every byte value of a row is legal and
// only ever indexes a table of 256 entries, so the content of an accepted file cannot reach outside its own array.
#pragma once
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/base.h"

namespace nc::topics {

inline constexpr int MAX_ROWS = 1024;

struct Library {
    int n_ord = 0, n_exp = 0, rows = 0;
    u64 ident = 0;
    std::vector<u8> q;                                  // [rows][n_ord * n_exp]
    size_t n() const { return (size_t)n_ord * (size_t)n_exp; }
};
typedef std::shared_ptr<const Library> LibraryPtr;

// one row from the use counts of a text of `tokens` tokens
void add_row(Library& l, const u32* counts, u64 tokens);
bool save(const std::string& path, const Library& l, std::string* why);
LibraryPtr load(const std::string& path, int n_ord, int n_exp, u64 ident, std::string* why);      // null: *why

// The use rates f = (byte / 255)^2 of the rows, as tables: score of a text with use counts c against row r =
// sum c log(0.9 f_r + 0.1 mean f_r + 1e-4) / sum c; weight of the row = softmax(score / TEMPERATURE).
// TEMPERATURE: 0.2 up to 1.6.0. Each text of assets/experts-topics.bin predicted from those on other subjects: with 0.12, fewer of
// its uses fall outside the experts ranked first (35 % of all: 23.2 instead of 26.6 %; 50 %: 9.3, 10.0; 66 %: 2.4 with both).
inline constexpr double TEMPERATURE = 0.12;
class Model {
  public:
    explicit Model(LibraryPtr l);
    const Library& lib() const { return *l_; }
    std::vector<double> weights(const std::vector<u32>& counts) const;       // [rows], sum 1; no use at all: equal weights
    // [n]: how likely each expert is used within a few hundred tokens of a text like that: sum of weight * (1 - exp(-500 f))
    std::vector<f32> predict(const std::vector<double>& w) const;
  private:
    LibraryPtr l_;
    std::vector<f32> lp_;                               // [rows][256]
    f32 seen_[256];
};

// The library counts as much as this many conversations of the user's own: with a long history it only refines, and a topic that
// the user knows and the library does not is not pushed out.
inline constexpr f32 LIBRARY_WEIGHT = 16.0f;

// 0.5 (1 - rank / n), rank 0 = the highest score, equal scores in ascending index: what an expert starts a conversation with
std::vector<f32> prior_of(const std::vector<f32>& score);

// The model on a thread of its own: post() the counts of the conversation, take() the new prior a token or so later.
class Worker {
  public:
    explicit Worker(LibraryPtr l);
    ~Worker();
    const Model& model() const { return m_; }
    // the prior from history + LIBRARY_WEIGHT * predict(weights(counts)); history: how many earlier conversations of this user
    // used the expert. Replaces a job that has not started.
    void post(std::vector<u32> counts, std::vector<f32> history);
    bool take(std::vector<f32>& prior);                 // true once per finished job; never waits
    void cancel();                                      // forget what was posted (another conversation)
  private:
    void run();
    Model m_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false, job_ = false, ready_ = false;
    u64 gen_ = 0;
    std::vector<u32> counts_;
    std::vector<f32> history_, out_;
    std::thread th_;
};

// What the tier manager's counter `use` (TierOptions::evict_by_use) holds besides the conversation's own uses: the prior,
// 0 .. 0.5 per expert at the start of the conversation, fading with the same half-life. Part of the tier state.
struct Prior {
    std::vector<f32> held;                              // [n] the part of use[g] that is prior, in raw units
    std::vector<u64> start;                             // [n] the totals when the conversation began
    double scale = 1.0;                                 // raw units of 1.0 when the conversation began
    u64 routed = 0;                                     // routed (token, ordinal, rank) entries of the conversation
    int next = 0;                                       // updates done
    bool long_prompt = false;                           // a prompt of LONG_PROMPT tokens or more was read in this conversation
    bool operator==(const Prior&) const = default;
    void put(std::vector<f32>& use, const std::vector<f32>& p) {
        for (size_t g = 0; g < held.size(); g++) {
            const f32 v = (f32)((double)p[g] * scale), own = use[g] - held[g];
            use[g] = (own > 0.0f ? own : 0.0f) + v;
            held[g] = v;
        }
    }
};
// tokens of the conversation after which the prior is computed again
inline constexpr int UPDATE_AT[] = {20, 40, 60, 100, 200, 350};
inline constexpr int UPDATES = (int)(sizeof UPDATE_AT / sizeof UPDATE_AT[0]);

// From a prompt of this many tokens on (what the conversation already held included) the library stays out until the next
// conversation: the prompt has shown which experts the text uses, and the library would push them out of the RAM for its own.
// With it the tokens after prompts of 4K and 16K were slower than without.
inline constexpr u64 LONG_PROMPT = 1024;

} // namespace nc::topics
