// backup.h - one file with every conversation (all branches), project and attachment of the workspace, and its restore.
//
// The file is text, one JSON object per line (UTF-8), so it can also be read without this program:
//   {"format":"chonkstream-backup","version":1,"created_at":MS}
//   {"kind":"project","data":{the project as stored}}
//   {"kind":"conversation","data":{the conversation as stored}}
//   {"kind":"file","data":{the description as stored},"base64":"<contents>"}
//   {"kind":"end","projects":N,"conversations":N,"files":N,"left_out":[{"kind","id","reason"}],"sha256":"<of every byte before this line>"}
// Not in it: prompts, presets, books, library snapshots, caches, logs, settings. Incognito conversations are in no store.
//
// Restore: the parts of the file are collected in <workspace>\restore.part, then the whole file is checked (complete, its
// checksum, every type, id and count) before the first object is written. Every object gets a new id and the references between
// them follow; nothing that exists is changed or replaced. A failure while writing removes what was written. The file may come
// from anybody, so a restored conversation counts as text from outside (taint.h): tools ask before every call.
#pragma once
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

#include "store.h"

namespace nc {

struct BackupLimits {
    u64 file = (u64)16 << 30;
    size_t line = (size_t)96 << 20;             // a conversation has at most 64 MB, an attachment 32 MB (43 in base64)
    size_t projects = 10000, conversations = 100000, files = 100000;
};

// The body of a POST or PUT to /api/projects, /api/conversations or /api/files: "" or the field with a wrong type. The store
// reads some fields with functions that end the process on a wrong type.
std::string workspace_body_error(std::string_view path, const Json& body);

class WorkspaceBackup {
  public:
    explicit WorkspaceBackup(WorkspaceStore& st);
    ~WorkspaceBackup();

    // Writes the backup in pieces; false when the sink refused one (the client left). The workspace can be used meanwhile.
    bool write(const std::function<bool(std::string_view)>& sink);

    // One restore at a time; begin() drops one that was left unfinished.
    StoreResult begin(const Json& body);                                          // {"bytes":N} -> 201 {"id","part_bytes"}
    StoreResult part(std::string_view id, u64 offset, std::string_view data);     // in order
    StoreResult finish(std::string_view id);                                      // checks everything, then writes
    StoreResult drop(std::string_view id);

    BackupLimits limits;

  private:
    struct Reader;
    struct Checked;
    WorkspaceStore& st_;
    std::mutex mu_;
    std::string id_;                            // of the running restore, "" = none
    u64 want_ = 0, have_ = 0;
    FILE* f_ = nullptr;

    std::string staged() const { return st_.root() + "/restore.part"; }
    void close_staged();
    std::string check(Reader& r, Checked& c);
    std::string commit(Reader& r, Checked& c);
};

} // namespace nc
