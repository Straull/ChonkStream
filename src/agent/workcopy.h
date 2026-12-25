// workcopy.h - the private copy of a folder that the agent mode works on, its tools, and the way back into the real folder.
//
//   <data>\agent\<task id>\task.json       settings, permission, changes and decisions; written after every step
//   <data>\agent\<task id>\manifest.json   path, size and SHA-256 of every file that was copied, and what was left out
//   <data>\agent\<task id>\copy\           the copy: only this program writes in it
//   <data>\agent\<task id>\base\           a file as it was copied, kept from its first change on
//   <data>\agent\<task id>\backup\         a file of the real folder as it was before an accepted change replaced it
//   <data>\agent\run\<call id>\            what one program sees: a copy of the copy, deleted after the run
//
// The real folder is read once, when the copy is made (and again to compare hashes in the review), and written only by
// accept() and undo(), for changes that the person chose one by one.
//
// The permission belongs to one task, one copy, one mode and one set of limits. Without it only the tools that read work. No
// other tool exists here: tool() knows its own list and never calls the tool registry (src/tools), whose settings and
// remembered permissions play no part. What the files say changes nothing: the permission does not depend on any text.
//
// Programs run through nc-sandbox.exe at level 1 (no network, nothing readable but the throwaway copy, Python and what Windows
// opens to every app: Windows, Program Files, much of the registry; limits of time, memory, processes, output and disk). What the test command writes is dropped. What a
// command of the model writes is taken back into the copy, after the same checks as a write of its own.
//
// workcopy.cpp: the copy, its changes, the review. worktools.cpp: the tools and the programs.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../common/winpath.h"
#include "../tools/tjson.h"
#include "files.h"
#include "leftout.h"
#include "worktools.h"

namespace nc::agent {

struct Limits {
    int files = 5000, mb = 200;                                             // of the copy, also while it grows
    int run_seconds = 120, run_memory_mb = 2048, run_processes = 32, run_disk_mb = 1024;       // of one program
};
Limits max_limits();
// Reads the members that are present. "" or the reason.
std::string read_limits(const tj::Value* v, Limits& l);
void limits_value(const Limits& l, tj::Value& o);

constexpr int kCopyDays = 14, kBackupDays = 30;

struct ToolReply {
    std::string content;             // for the model; outside text stands between its markers
    bool is_error = false;
    std::string kind, source;        // of the outside text in it ("" = the server's own words only)
    std::string outside;             // that text, for the record of outside text
    bool stopped = false;            // ended by `stop`: there is no result, the call is made again later
    bool finished = false;           // the tool "finish"
};

struct Change {
    std::string id, rel;
    std::string base, now;           // SHA-256 before and after; "" = the file does not exist
    std::string by = "tool";         // tool | program
    std::string state = "open";      // open | accepted | refused | conflict | interrupted | writing
    std::string why;
    std::string written;             // accepted: SHA-256 of what was written ("" = deleted)
    bool backup = false;
    const char* kind() const { return base.empty() ? "new" : now.empty() ? "deleted" : "changed"; }
};

struct Preview {
    std::string folder;              // as shown: "D:/work/calc"
    std::wstring root;               // its final path
    std::string refused;             // not empty: this folder cannot be used
    Scan scan;
};
// Looks at a folder; writes nothing. contents: also look for keys inside the files.
Preview preview(const std::string& folder, const std::vector<std::string>& include, const Limits& l, bool contents);
tj::Value left_out_value(const std::vector<LeftOut>& v);

class Work {
  public:
    // Makes the copy. nullptr with err (code: "folder_refused", "too_big", "copy_failed").
    static std::shared_ptr<Work> create(const std::string& id, const std::string& folder, const std::vector<std::string>& include, const Limits& l,
                                        const std::string& test, const std::string& programs, std::string& err, std::string& code);
    // After a restart. nullptr with err; busy: its files are there, but another program holds one of them.
    static std::shared_ptr<Work> open(const std::string& id, std::string& err, bool* busy = nullptr);

    // ---- the permission. plan: what the person approved (its hash); programs: all | test | none
    void approve(const std::string& plan, const Limits& l, const std::string& test, const std::string& programs);
    void end_grant();
    bool granted() const;

    // ---- the tools (worktools.cpp)
    std::string tools_json();                                         // the "tools" member of a chat request
    static bool reads_only(const std::string& name);
    // The call of the task `id` (which must be this one). stop: asked while a program runs.
    ToolReply tool(const std::string& id, const std::string& name, const std::string& arguments, const std::function<bool()>& stop);
    std::string listing(const std::string& sub, size_t max_lines);    // names and sizes, one per line
    unsigned long long version();                                     // depends only on what the copy holds now

    // ---- the review
    tj::Value changes_value();
    struct Pick { std::string id, after; bool all = true; std::vector<int> hunks; };
    tj::Value accept(const Pick& p);
    tj::Value refuse(const std::string& id);
    tj::Value undo(const std::string& id);
    bool decided();                                                   // a change was accepted or refused
    void close();                                                     // what is open is refused, the copy is deleted; backups stay
    bool closed();
    bool can_undo();                                                  // a change that was accepted, or broke off half-way, could still be put back
    void remove();                                                    // everything, backups too
    int drop_backups(double older_than);                              // unix seconds

    // ---- for the view of a task
    tj::Value grant_value(), copy_value(), counts_value(), last_test_value();
    const std::vector<LeftOut>& left_out() const { return left_; }    // these four never change
    size_t left_more() const { return left_more_; }
    const std::string& folder() const { return folder_; }
    const std::string& id() const { return id_; }
    std::string test(), programs();
    Limits limits();

  private:
    struct Orig { std::string rel, hash; unsigned long long size = 0; };
    struct GrantRec { double given = 0; std::string task, plan, copy; Limits limits; std::string test, programs; };
    struct RunOut { bool ran = false, stopped = false; int exit_code = -1; std::string text, limit, back; long long ms = 0; };
    struct Real;                                                      // an open file of the real folder

    std::wstring dir(const wchar_t* sub = L"") const;
    std::wstring at(const wchar_t* sub, const std::string& rel) const;
    bool save();
    std::string grant_error(const std::string& name) const;           // "" = the permission covers this tool, now, here
    std::string now_hash(const std::string& key) const;               // "" = not in the copy
    void count(unsigned long long& files, unsigned long long& bytes) const;
    // One change of the copy (nullptr = delete); the only way anything is written there. "" or why not.
    std::string put(const std::string& rel, const std::string* data, const char* by);
    // worktools.cpp
    std::string check_rel(const std::string& path, std::string& rel, bool write) const;      // "" or the message
    ToolReply t_list(const tj::Value& a), t_search(const tj::Value& a), t_read(const tj::Value& a), t_replace(const tj::Value& a), t_write(const tj::Value& a),
        t_delete(const tj::Value& a), t_finish(const tj::Value& a);
    ToolReply t_program(const std::string& command, bool test, const std::function<bool()>& stop);
    RunOut run(const std::string& command, const Limits& l, bool back, const std::function<bool()>& stop);
    std::string take_back(const std::wstring& tree);
    // the real folder
    bool open_real(const std::string& rel, DWORD access, DWORD disposition, bool make_dirs, Real& f, std::string& code, std::string& why);
    bool real_hash(const std::string& rel, std::string& hash, bool* twin = nullptr);        // "" = no such file; false: cannot tell. twin: it has a second name (hard link)
    bool write_real(Change& c, const std::string* data, std::string& code, std::string& why);
    bool put_back(Change& c, std::string& code, std::string& why);
    Change* find(const std::string& id);
    tj::Value change_value(const Change& c, bool with_hunks);

    std::string id_, folder_;
    std::wstring root_;                        // of the real folder, a final path
    winpath::FileId root_id_;
    double created_ = 0;
    Limits limits_;
    std::string test_, programs_ = "all";
    std::unique_ptr<GrantRec> grant_;
    std::vector<std::string> include_, made_dirs_;        // made_dirs_: folders that accepted new files needed
    std::map<std::string, Orig> files_;        // lower-case path -> what was copied
    std::vector<LeftOut> left_;
    size_t left_more_ = 0;
    std::map<std::string, Change> changes_;    // lower-case path -> the change
    std::map<std::string, FileEntry> here_;    // lower-case path -> every file the copy holds now
    int next_change_ = 1;
    tj::Value last_test_;
    bool closed_ = false;
    bool batch_ = false;                       // put() does not save: the caller does
    mutable std::recursive_mutex mu_;          // not held while a program runs
};

// "" when the mode can be used here, else why not.
std::string unavailable();
// Deletes what no task needs: run folders of a server that died, and the folders of tasks whose job is gone.
void sweep_orphans(const std::function<bool(const std::string& id)>& keep);

} // namespace nc::agent
