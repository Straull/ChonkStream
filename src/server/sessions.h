// sessions.h — the files of nc serve that hold conversation states: named snapshots (/api/sessions, contract A13) and
// the on-disk prompt cache (/api/prompt-cache, A14). This module knows folders, sidecars, quotas and the index; it
// never touches the engine (src/main.cpp writes and reads the states themselves with src/model/session.h).
//
//   <data>\sessions\<name>.ncsess         the state (session file, format version 2)
//   <data>\sessions\<name>.ncsess.json    its sidecar (SideInfo)
//   <data>\prompt-cache\<key>.ncsess[.json], index.json = [{"key","tokens","bytes","last_used","build","conv","n_msgs"}]
//
// Sidecar: {"name","title","created","tokens","bytes","effort","tools_hash","ids_hash","key","build":{...},
//   "conversation"?,"sources_json"?,"tools_json"?,"messages":[...],
//   "last":{"content","reasoning","tool_calls":[...],"eos":bool,"hidden"?:true}}.
// `messages` is the conversation before the last answer, `last` that answer. An image is kept as its hash, type and size
// ("nc_image"), never its bytes. ids_hash = FNV-1a 64 of the token ids. key = the same hash, continued over the (index,
// signature) pairs of the image tokens when there are any: equal keys and lengths = the same model input.
//
// Threads: every method may be called from any thread (own locks). The engine thread is the only one that writes states.
#pragma once
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/base.h"
#include "../tok/chat.h"

namespace nc {

struct Json;

constexpr u64 FNV64_INIT = 0xCBF29CE484222325ull;
u64 fnv64(const void* p, size_t n, u64 h = FNV64_INIT);

// A conversation as the server knows it: the messages of the last request (image bytes stripped, see strip_images in
// main.cpp) and the answer the engine produced after them.
struct SavedConv {
    std::vector<ChatMessage> msgs;
    std::string effort, tools_json, content, reasoning;
    std::vector<ToolCall> calls;      // raw, as generated
    bool eos = false;                 // the answer is complete (the state holds everything but its EOS)
    bool hidden = false;              // its reasoning was not sent (include_reasoning:false)
    std::string conv_id;              // the client's conversation (field "conversation"), "" = not given; only for "forget this"
};
// The arguments of a tool call as they are compared. Programs often write the JSON they got back in another way: other white space,
// the keys in another order, 1.0 as 1. Two texts that mean the same give the same text here; nothing else does. A text that is no
// valid JSON stays as it is, without the white space around it. Empty = "{}", as the chat template writes it.
std::string canonical_args(const std::string& args);
// the same calls: names and arguments, compared as above. Ids are not compared.
bool same_calls(const std::vector<ToolCall>& a, const std::vector<ToolCall>& b);

// h[k] = hash of effort, tools and the first k messages (compared like EngineGenerator::same): the message-level index
std::vector<u64> conv_hashes(const std::string& effort, const std::string& tools_json, const std::vector<ChatMessage>& msgs);

// One conversation waits in a file while another request has the engine (park_client in main.cpp). May the state that the
// engine holds now take that place? A side request of a client program (a title, tags) must not push the long conversation
// out: never below kParkMin tokens; and a state that answered a single question, unless it is the longer one or belongs to
// the same conversation (its first user message), leaves the file alone. saved = null: nothing waits.
constexpr long long kParkMin = 4096;
bool may_replace_parked(const SavedConv& now, long long now_tokens, const SavedConv* saved, long long saved_tokens);

// The server keeps the states before the answers of some earlier turns (EngineGenerator::points). at: their positions, rising, all
// below `now`; the index of the one to give up when there are too many. Without point i a request that needs it reads from the one
// before: at[i] - at[i - 1] tokens more. How likely that is falls with the distance d of the edit from the end, as 1 / d: between
// at[i] and at[i + 1] it is log((now - at[i]) / (now - at[i + 1])). The smallest product goes, never the latest point.
size_t restore_point_to_drop(const std::vector<int>& at, int now);

struct SideInfo {
    std::string name, title, effort, ids_hash, key, build;     // build: JSON object text (version.h build_json)
    long long created = 0, tokens = 0;
    u64 bytes = 0;                                             // the session file
    SavedConv conv;                                            // only read with with_conv
    int next = -1;                                             // the conversation put aside, >= 0: its state ends before this last token of
                                                               // the question conv.msgs ends with (not in the sidecar)
    std::string sources_json;                                  // fingerprints of the files read into it (the page's JSON), with_conv only
};
std::string side_json(const SideInfo& s, bool with_messages);
// false: absent, not JSON or not a sidecar. with_conv: the messages and the last answer too.
bool side_read(const std::string& path, SideInfo& out, bool with_conv);
// same version, commit, kernel_hash, checkpoint_id and kv (two build objects as JSON text)
bool same_build(const std::string& a, const std::string& b);
// those five fields as one 16-digit hash ("" if not a build object)
std::string build_key(const std::string& build);

bool make_dirs(const std::string& dir);                       // the folder and its parents; true when it exists
void messages_json(std::string& o, const std::vector<ChatMessage>& msgs);      // appended; images as hash, type and size
bool write_file_atomic(const std::string& path, const std::string& text);
// free bytes on the volume of `dir` (or of its nearest existing parent); 0 = unknown
u64 disk_free_bytes(const std::string& dir);

// The file of the conversation put aside (--put-aside; park_client in main.cpp), and what is known of it. Its text is in it, so it
// does not stay: it is deleted when it has been read back, at every start and stop, by "forget this", and when nobody needed it for
// `limit_ms` after it was written (--put-aside-minutes). A thread of its own sees to that, so a long answer or an engine that hangs
// does not keep the file. The engine thread alone writes, claims and drops; a claimed file is not deleted while it is read.
class AsideFile {
  public:
    ~AsideFile() { close(); }
    // Deletes what a killed server left behind. on false: nothing is ever written. limit_ms 0: no limit. look_ms: the thread looks at
    // least so often while a file waits (after a sleep of the PC), and tries again to delete one that another program had open.
    void open(const std::string& path, bool on, long long limit_ms, long long look_ms = 15000);
    void close();                                              // ends the thread and deletes the file
    bool on() const { return on_; }
    const std::string& path() const { return path_; }
    using Test = std::function<bool(const SideInfo&)>;
    bool look(const Test& f) const;                            // f(what waits, or is being read); false when there is nothing
    bool claim(SideInfo& out);                                 // about to be read: the file stays until drop(); false when nothing waits
    void begin();                                              // about to be written: what waited no longer counts
    void written(SideInfo s);                                  // it waits from now on
    void drop();
    // Any thread: deletes the file now when it only waits and f(what waits). false: it stays (none, another one, written or read just now).
    bool drop_waiting(const Test& f);
  private:
    enum State { NONE, WRITING, WAITS, CLAIMED };
    void erase();                                              // mu_ held
    void run();
    std::string path_;
    bool on_ = false;
    long long limit_ = 0, look_ = 15000, since_ = 0;
    mutable std::mutex mu_;                                    // held for the deletion too: never by an open file
    std::condition_variable cv_;
    std::thread th_;
    State state_ = NONE;
    SideInfo s_;
    bool left_ = false, warned_ = false, stop_ = false;        // left_: a file could not be deleted
};

class SnapshotStore {
  public:
    void open(const std::string& dir, u64 quota);              // creates nothing; deletes what an interrupted save has left
    bool enabled() const { return quota_ > 0 && !dir_.empty(); }
    u64 quota() const { return quota_; }
    const std::string& dir() const { return dir_; }
    static bool valid_name(const std::string& name);           // ^[A-Za-z0-9._-]{1,64}$, not a Windows device name
    std::string path(const std::string& name) const { return dir_ + "\\" + name + ".ncsess"; }
    bool make_dir() const;
    bool exists(const std::string& name) const;
    u64 used(const std::string& except = "") const;            // bytes of every snapshot and sidecar (but `except`)
    // GET /api/sessions; build = the running build ("" while loading: "compatible" is then null)
    std::string list_json(const std::string& build);
    bool remove(const std::string& name, bool& existed);       // false: a file is in use
    std::vector<std::string> names() const;                    // every snapshot on the disk, with or without a sidecar
  private:
    struct Cached { long long mtime = 0; u64 size = 0; SideInfo s; };
    std::string dir_;
    u64 quota_ = 0;
    std::mutex mu_;
    std::map<std::string, Cached> cache_;                      // sidecar summaries, by name (mtime and size checked)
};

struct CacheEntry {
    std::string key;
    long long tokens = 0, last_used = 0;                       // last_used: unix ms
    u64 bytes = 0;                                             // state + sidecar
    std::string build;                                         // build_key() of the build that wrote it
    std::string conv;                                          // conv_hashes(...)[n_msgs], 16 hex; "" = token-level only
    int n_msgs = 0;
};

class PromptCache {
  public:
    // Reads the index and reconciles it with the files (leftovers of a killed process are deleted). quota 0 = off: the
    // entries of an earlier run can still be listed and wiped, nothing is loaded or saved.
    void open(const std::string& dir, u64 quota, int min_tokens);
    bool enabled() const { return quota_ > 0; }
    int min_tokens() const { return min_; }
    std::string path(const std::string& key) const { return dir_ + "\\" + key + ".ncsess"; }
    std::vector<CacheEntry> entries() const;
    bool touch(const std::string& key);                        // false: no such entry
    std::string make_room(u64 bytes);                          // evicts the least recently used; "" or why it cannot fit
    void add(const CacheEntry& e);
    void drop(const std::string& key);                         // a broken entry
    bool remove(const std::string& key);                       // false: its file is in use and stays
    int clear();                                               // entries deleted
    std::string json() const;
  private:
    bool erase_files(const std::string& key) const;
    void write_index() const;                                  // mu_ held
    std::string dir_;
    u64 quota_ = 0;
    int min_ = 4096;
    mutable std::mutex mu_;
    std::vector<CacheEntry> e_;
};

} // namespace nc
