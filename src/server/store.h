// store.h — local on-disk JSON & file workspace store for ChonkStream (/api/projects, /api/conversations, /api/files).
// Thread-safe (mutex-guarded), atomic file writes, strict ID validation (no path traversal), zero external dependencies.
#pragma once
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "../common/base.h"
#include "../load/json.h"

namespace nc {

struct StoreResult {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    std::string content_disposition;   // optional (for non-image binary downloads)
};

class WorkspaceStore {
  public:
    explicit WorkspaceStore(const std::string& root_dir);

    const std::string& root() const { return root_; }
    static bool valid_id(std::string_view id);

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

  private:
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
    bool read_all(const std::string& path, std::string& out);
    std::vector<std::string> list_json_ids(const std::string& subdir, const char* suffix = ".json");
};

} // namespace nc
