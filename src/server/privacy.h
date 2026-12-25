// privacy.h - "forget this", retention, and the end of an incognito conversation (docs/USAGE.md).
//
// Everything a conversation leaves on the disk outside its own file is kept by some store: attachments, snapshots, the prompt
// cache, the tool logs, the request log, recorded runs. Each store is one Keeper in a central list. A part of the server that
// starts to keep something made from a conversation MUST add a Keeper, or "forget this" will not find it. As a safety net, the
// data folder is searched at the end for files that still name the conversation, and they are reported.
//
//   POST /api/privacy/forget {"conversation":ID}                   what would be deleted; nothing is touched
//        -> {"conversation":{"id","title"},"items":[{"key","kind","label","count","bytes","optional","selected","others"}],
//            "stays":[{"kind","detail"}]}
//   POST /api/privacy/forget {"conversation":ID,"delete":true,"skip":[key..],"also":[key..]}
//        -> {"deleted":[item..],"failed":[item + "reason"],"left":[file..],"stays":[..]}
//        optional items: a selected one is left out with "skip", one that is not selected is added with "also".
//   POST /api/privacy/release {}                                   the engine drops an incognito conversation from its memory
//        -> {"released":bool,"pending":null|"why it happens later"}
//   GET  /api/privacy/retention      {"days":{kind:n},"keep_pinned":bool,"last_run":ms}; 0 days = kept for ever
//   PUT  /api/privacy/retention      {"days":{..},"keep_pinned":bool}
//   POST /api/privacy/retention/run  {"dry_run":true[,"days":{..},"keep_pinned"]} what the rules delete now, per kind; without
//                                    dry_run the stored rules are applied
//
// Retention: <data>\retention.json; every rule is off until the user sets it. The rules are applied one minute after the start
// and then every six hours. Conversations go with all that was made from them, as with "forget this", but for a snapshot that another
// conversation names: that stays. A dry run names the snapshots that would go.
//
// Deleting a file does not erase it physically: an SSD keeps old blocks for a while, and Windows may have copies (shadow
// copies, backups, the page file). The page and the documents say so.
#pragma once
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "../common/base.h"
#include "api.h"

namespace nc {
class RequestLog;
class SnapshotStore;
class PromptCache;
namespace privacy {

// What identifies one conversation in the data of the stores.
struct Trace {
    std::string id, title;
    std::set<u64> answers;                  // hashes of its answers and reasoning (long texts only)
    std::vector<std::string> questions;     // its long user messages
    std::set<std::string> output_hashes;    // output_ids_hash of its recipes
    std::set<std::string> calls;            // ids of its tool calls
    // The state was saved from this conversation. Files of older builds have no conversation id: then an answer or a long
    // question of it must be in the saved messages.
    bool owns(const SavedConv& c) const;
};
struct Item {
    std::string kind, id;                   // key = kind + ":" + id
    std::string label;                      // a name for the user, "" = the kind alone
    long long count = 1;
    unsigned long long bytes = 0;
    bool optional = false, selected = true;
    int others = 0;                         // other conversations that need it
};
struct Expired {
    long long count = 0, failed = 0;
    unsigned long long bytes = 0;
    std::vector<std::string> names;
    std::vector<Item> with;                 // the snapshots that go with these conversations
};
struct Keeper {
    std::string kind;
    std::function<void(const Trace&, std::vector<Item>&)> find;                    // the items of a conversation (reads only)
    std::function<std::string(const Trace&, const Item&)> erase;                   // "" or why it could not be deleted
    std::function<Expired(long long before_ms, bool dry)> expire;                  // retention; empty = no rule for this kind
};
// Replaces a keeper of the same kind. Items are deleted in the order of the list; the conversation itself is always the last.
void add_keeper(Keeper k);
// Deletes the lines of a conversation (or of a job) in the tool, network, sandbox and request logs. "" or an error.
std::string erase_log_lines(const std::string& conversation);

// Set by ApiServer: the conversation the engine holds in memory.
struct EngineSlot {
    std::function<bool(const Generator::StateMatch&)> holds;
    std::function<std::string(const Generator::StateMatch&)> drop;                 // "" or why it happens later
};
EngineSlot& engine();

// nc serve: registers the stores it owns and starts the retention thread; stop() before they go away.
void start(SnapshotStore* snaps, PromptCache* cache, RequestLog* log);
void stop();

} // namespace privacy
} // namespace nc
