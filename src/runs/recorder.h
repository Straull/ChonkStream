// recorder.h - the flight recorder of nc serve: every chat request with tools (and every step of a job) is kept in a
// local file, with everything an exact replay needs.
//
// A run is one conversation with tools. The server finds the run a request belongs to by itself: the request begins with
// the messages and the answer of an earlier step. A request that begins with a step that is not the last one (an edited
// message, a regenerated answer) or that comes from another conversation opens a new run, with that step as its parent.
// An incognito request is never recorded (ApiServer). No client has to do anything.
//
//   <data>\runs\<run id>.jsonl    one JSON object per line, only ever appended; a line cut by a crash is ignored:
//     {"t":"run","id","created","source","title","parent"?,"parent_step"?,"job"?}
//     {"t":"msg","h","m"}          a message (as in /v1/chat/completions), once; "h" = its hash
//     {"t":"tools","h","j"}        a tool list, canonical text
//     {"t":"step","n","ts","id","conversation"?,"outcome","build":{},"params":{},"tools","messages":["h",..],"content","reasoning","calls":[..],
//      "finish","stop_hit","prompt_tokens","cached","keep","ids","out","feed","rng":[4],"parser","reasoning_base","exact","why"}
//                                  ids: the prompt ids after the first `keep` ids of (prompt + output) of the step before
//     {"t":"tool","ts","call_id","name","arguments","body":{}}      the answer of POST /api/tools/call or of a decision
//   <data>\runs\index.json        a summary of every run, rebuilt from the files when it is missing
//
// The files hold conversations, file contents and tool results in clear text. Quota: --record-gb, the oldest runs go first.
// Threads: every method may be called from any thread (one lock; appending is a few small writes).
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "../server/api.h"
#include "../tools/tjson.h"
#include "../tools/toolbox.h"

namespace nc::runs {

struct Step {
    int n = 0;
    double ts = 0;
    std::string id, outcome, finish, content, reasoning, why;       // why: the reason when it cannot be replayed exactly
    bool exact = false;                                              // it can be replayed
    bool holes = false;                                              // the file lacks some of its messages (a write of 1.5.0 that failed)
    int prompt_tokens = 0, output_tokens = 0;
    tj::Value build, params, calls;                                  // calls: as "tool_calls" of a message
    std::string tools_json;
    std::vector<tj::Value> messages;                                 // tool messages also have the "name" of their tool
    std::vector<std::string> hashes;                                 // of the messages
    std::vector<tj::Value> events;                                   // tool events that followed this step
    std::shared_ptr<RunTrace> trace;                                    // with_ids
};
struct Run {
    std::string id, title, source, parent, job, conversation;
    double created = 0;
    int parent_step = 0;
    std::vector<Step> steps;
};

struct RunBrief { std::string id, title, source, parent, job, conversation; double updated = 0; unsigned long long bytes = 0; bool pinned = false; };

class Recorder {
  public:
    // on = false: nothing is recorded; the files of earlier runs can still be read and deleted
    void open(const std::string& data_dir, bool on, double quota_gb);
    bool on() const { return on_; }
    void step(const StepRecord& s);                                  // ApiOptions::on_step
    void tool(const tools::ToolEvent& e);                            // tools::set_tool_observer
    // A run for a job, before its first step. title: shown in the lists.
    std::string new_run(const std::string& source, const std::string& title, const std::string& job, const std::string& parent = "", int parent_step = 0);
    void pin(const std::string& run, bool keep);                     // the quota does not delete the run of a job that still works
    bool load(const std::string& run, Run& out, bool with_ids);
    std::string list_json(const std::set<std::string>& without = {});
    std::vector<RunBrief> briefs();                                  // for "forget this" and retention (jobs.cpp)
    bool remove(const std::string& run);                             // false: no such run, or its file is in use
    int clear();                                                     // runs deleted
    static bool valid_id(const std::string& id);
  private:
    struct Info {
        std::string id, title, source, parent, job, conversation, fingerprint;
        double created = 0, updated = 0;
        int parent_step = 0, steps = 0, tools = 0;
        unsigned long long bytes = 0;
        std::vector<unsigned long long> links;                       // after step k: the hash of the conversation with its answer (0: none)
    };
    struct Tail { std::string run; std::vector<int> ids; std::vector<std::string> known; };   // of the runs in use: the last ids, the hashes written
    std::string path(const std::string& id) const { return dir_ + "\\" + id + ".jsonl"; }
    bool append(Info& r, const std::string& lines);
    std::string create(const std::string& source, const std::string& title, const std::string& job, const std::string& parent, int parent_step);
    Tail& tail(const std::string& run);
    void save_index();
    void trim(const std::string& keep);
    std::mutex mu_;
    std::string dir_;
    bool on_ = false;
    unsigned long long quota_ = 0;
    std::map<std::string, Info> runs_;
    std::vector<Tail> tails_;                                        // most recently used last
    std::map<std::string, std::string> calls_;                       // call id -> run
    std::vector<std::string> pins_;
};
Recorder& recorder();

// The hash chain of a conversation: h[k] covers the first k messages. White space around texts, ids and the reasoning do
// not count (clients drop them).
std::vector<unsigned long long> link_hashes(const std::vector<ChatMessage>& msgs);

} // namespace nc::runs
