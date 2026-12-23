// store.h — local on-disk JSON & file workspace store for ChonkStream (/api/projects, /api/conversations, /api/files,
// and, through hooks::add_route, /api/prompts, /api/presets and /api/search).
// Thread-safe (mutex-guarded), atomic file writes, strict ID validation (no path traversal), zero external dependencies.
#pragma once
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "../common/base.h"
#include "../load/json.h"
#include "../tools/taint.h"

namespace nc {

struct StoreResult {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    std::string content_disposition;   // optional (for non-image binary downloads)
};

// for privacy.h
struct ConvFile { std::string id, name; u64 bytes = 0; bool shared = false; };        // shared: another conversation or a project uses it too
struct ConvCopy { std::string id, title; u64 bytes = 0; };

class WorkspaceStore {
  public:
    explicit WorkspaceStore(const std::string& root_dir);

    const std::string& root() const { return root_; }
    static bool valid_id(std::string_view id);
    static std::string json_text(const Json& j);                 // back to compact JSON
    static constexpr size_t kFileLimit = (size_t)32 << 20;       // one attachment
    // JSON values of one conversation: in the body of a save, and in a stored file. The server adds the "untrusted" lists between
    // the two, so what it wrote can always be read again (checked before every write).
    static constexpr size_t kBodyValues = 4000000, kStoredValues = 5000000;

    // Projects
    StoreResult list_projects();
    StoreResult get_project(std::string_view id);
    StoreResult create_project(const Json& body);
    StoreResult update_project(std::string_view id, const Json& body);
    StoreResult delete_project(std::string_view id);

    // Conversations
    StoreResult list_conversations(std::string_view project_filter = "");
    StoreResult get_conversation(std::string_view id);
    StoreResult create_conversation(const Json& body);
    StoreResult update_conversation(std::string_view id, const Json& body);
    StoreResult delete_conversation(std::string_view id);

    // Files
    StoreResult list_files();
    StoreResult get_file_meta(std::string_view id);
    StoreResult get_file_data(std::string_view id);
    StoreResult upload_file(const Json& body);
    StoreResult delete_file(std::string_view id);

    // Prompts and sampler presets (kind "prompts" or "presets"): small JSON objects, one file each.
    StoreResult list_items(const std::string& kind);
    StoreResult get_item(const std::string& kind, std::string_view id);
    StoreResult create_item(const std::string& kind, const Json& body);
    StoreResult update_item(const std::string& kind, std::string_view id, const Json& body);
    StoreResult delete_item(const std::string& kind, std::string_view id);

    // Full-text search over conversation titles, message content and reasoning, and text files (no index).
    StoreResult search(const std::string& query, int limit);

    // ---- for "forget this" and retention (privacy.h); they change nothing
    std::vector<ConvFile> conversation_files(std::string_view id);
    // conversations that hold messages of this one: forks, compact copies, summaries (settings.copy_of names it)
    std::vector<ConvCopy> conversation_copies(std::string_view id, const std::set<std::string>& nodes);
    int conversations_naming(const std::string& text, std::string_view except);      // how many hold "text" as a JSON string
    std::vector<ConvCopy> old_conversations(i64 before_ms, bool keep_pinned);         // not changed since
    // uploaded before, used by nothing. all false: a conversation or a project could not be read, and the list is empty
    std::vector<ConvFile> unused_files(i64 before_ms, bool& all);
    bool file_exists(std::string_view id);

  private:
    friend class WorkspaceBackup;                                // backup.h: reads and writes whole objects
    std::string root_;
    std::mutex mu_;
    u64 seq_ = 0;

    bool ensure_dirs();
    std::string new_id(const char* prefix);
    std::string proj_path(std::string_view id) const;
    std::string conv_path(std::string_view id) const;
    std::string file_meta_path(std::string_view id) const;
    std::string file_bin_path(std::string_view id) const;
    bool atomic_write(const std::string& path, const void* data, size_t len);
    // Busy: the file is there, but another program holds it. waits: pauses of 30 ms that are left for such files.
    enum class Got { Ok, Missing, Busy };
    Got get(const std::string& path, std::string& out, int& waits);
    bool read_all(const std::string& path, std::string& out) { int none = 0; return get(path, out, none) == Got::Ok; }
    // reads one object for its caller: "" or the answer that says why not
    bool read_one(const std::string& path, std::string& out, const char* what, StoreResult& no);
    std::vector<std::string> list_json_ids(const std::string& subdir, const char* suffix = ".json");
    std::string item_path(const std::string& kind, std::string_view id) const;
    // text from outside in a conversation being saved (see mark_conversation in store.cpp); caller holds mu_
    std::string file_source(const std::string& id, std::string& name, std::string* text);
    void add_file(const std::string& conv, const std::string& id, std::string name, std::vector<taint::Source>& v);
    std::vector<taint::Source> node_sources(const Json& m, const std::string& conv);
    std::string mark_nodes(const Json& arr, const std::string& conv, std::vector<taint::Source>& all);
    void mark_conversation(const std::string& conv, const std::string& project, const std::string& sys, const Json& body, const Json* cur,
                           std::string& msgs_json, std::string& extra);
    // new objects under an id given by the caller (create_*, upload_file and the restore of a backup); caller holds mu_
    StoreResult new_project(const std::string& id, const Json& body, i64 created, i64 updated);
    StoreResult new_conversation(const std::string& id, const Json& body, i64 created, i64 updated);
    StoreResult new_file(const std::string& id, const std::string& name, const std::string& mime, const std::vector<u8>& bytes);
    // the same from a backup: they take the lock; the times stay (0 = now)
    StoreResult restore_project(const std::string& id, const Json& body, i64 created, i64 updated);
    StoreResult restore_conversation(const std::string& id, const Json& body, i64 created, i64 updated);
    StoreResult restore_file(const std::string& id, const Json& meta, const std::string& b64);
    bool id_in_use(const std::string& id) const;
    // file ids that a conversation or project names (attachments of messages and nodes, file_ids)
    static void file_refs_of(const Json& j, std::vector<std::string>& out);
    // file ids referenced by any conversation (messages, nodes, file_ids) or project; caller holds mu_. false: one of them could
    // not be read, so nobody knows which files it needs. except: a conversation that is left out; its own go to mine.
    bool collect_file_refs(std::vector<std::string>& out, std::string_view except = {}, std::vector<std::string>* mine = nullptr);
    // deletes the given files that nothing references any more; caller holds mu_. Returns the number deleted. Nothing is deleted
    // while a conversation or a project cannot be read.
    int delete_orphan_files(const std::vector<std::string>& candidates);
};

} // namespace nc
