// workcopy.cpp - see workcopy.h: the copy, its changes, the review and the way back into the real folder.
#include "workcopy.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "../tools/exec.h"
#include "../tools/settings.h"
#include "diff.h"

namespace nc::agent {

using tj::Value;
using tools::narrow;
using tools::widen;

namespace {
Value S(const std::string& s) { return Value::string(s); }
Value I(unsigned long long n) { return Value::integer((int64_t)n); }
Value strs(const std::vector<std::string>& v) { Value a = Value::array(); for (auto& s : v) a.push(S(s)); return a; }
bool binary(const std::string& s) { return s.substr(0, 8192).find('\0') != std::string::npos; }
const char* const kFull = "the state of the task could not be written (is the drive full?)";
} // namespace

// ------------------------------------------------------------------------------------------------ limits
Limits max_limits() { Limits l; l.files = 20000; l.mb = 2000; l.run_seconds = 900; l.run_memory_mb = 16384; l.run_processes = 128; l.run_disk_mb = 8192; return l; }
std::string read_limits(const Value* v, Limits& l) {
    if (!v || v->is_null()) return "";
    if (!v->is_obj()) return "\"limits\" must be an object";
    const Limits m = max_limits();
    struct F { const char* name; int* to; int lo, hi; } fs[] = {{"files", &l.files, 1, m.files}, {"mb", &l.mb, 1, m.mb}, {"run_seconds", &l.run_seconds, 1, m.run_seconds},
        {"run_memory_mb", &l.run_memory_mb, 64, m.run_memory_mb}, {"run_processes", &l.run_processes, 2, m.run_processes}, {"run_disk_mb", &l.run_disk_mb, 1, m.run_disk_mb}};
    for (const F& f : fs)
        if (const Value* x = v->get(f.name); x && !x->is_null()) {
            if (!x->is_int || x->i < f.lo || x->i > f.hi) return std::string("\"limits.") + f.name + "\" must be " + std::to_string(f.lo) + " to " + std::to_string(f.hi);
            *f.to = (int)x->i;
        }
    return "";
}
void limits_value(const Limits& l, Value& o) {
    o.set("files", I(l.files));
    o.set("mb", I(l.mb));
    o.set("run_seconds", I(l.run_seconds));
    o.set("run_memory_mb", I(l.run_memory_mb));
    o.set("run_processes", I(l.run_processes));
    o.set("run_disk_mb", I(l.run_disk_mb));
}
Value left_out_value(const std::vector<LeftOut>& v) {
    Value a = Value::array();
    for (auto& l : v) {
        Value o = Value::object();
        o.set("path", S(l.path));
        o.set("dir", Value::boolean(l.dir));
        o.set("kind", S(l.kind));
        o.set("why", S(l.why));
        a.push(std::move(o));
    }
    return a;
}

// ------------------------------------------------------------------------------------------------ the folder
static std::wstring env_folder(const wchar_t* name, const wchar_t* below = L"") {
    wchar_t b[1024];
    const DWORD n = GetEnvironmentVariableW(name, b, 1024);
    return n && n < 1024 ? winpath::final_folder(std::wstring(b, n) + below) : L"";
}
Preview preview(const std::string& folder, const std::vector<std::string>& include, const Limits& l, bool contents) {
    Preview p;
    p.folder = folder;
    // the rules of the folder tools: absolute, exists, does not hold the program or its data folder
    Value f = Value::object(), a = Value::array(), j = Value::object();
    f.set("name", S("copy"));
    f.set("path", S(folder));
    a.push(f);
    j.set("folders", a);
    tools::Settings s;
    if (!tools::settings_from_json(j, s, p.refused, true)) return p;
    p.root = winpath::final_folder(backslashed(s.folders[0].path));
    if (p.root.empty()) { p.refused = "the folder could not be opened"; return p; }
    while (p.root.size() > 7 && p.root.back() == L'\\') p.root.pop_back();
    p.folder = slashed(p.root);
    const std::wstring profile = env_folder(L"USERPROFILE"), appdata = env_folder(L"USERPROFILE", L"\\AppData"), temp = env_folder(L"USERPROFILE", L"\\AppData\\Local\\Temp");
    if (p.root.compare(0, 8, L"\\\\?\\UNC\\") == 0) p.refused = "a folder of another computer cannot be used: copy it to this PC first";
    else if (p.root.size() <= 7) p.refused = "a whole drive cannot be used: choose the folder of the project";
    else if (tools::readable_by_app_packages(winpath::plain(p.root)) || winpath::within(p.root, env_folder(L"ProgramData"))) p.refused = "this folder belongs to Windows or to the installed programs";
    else if (tools::personal_folder(winpath::plain(p.root)) || (!profile.empty() && winpath::within(profile, p.root)))
        p.refused = "this is a whole personal folder: choose the folder of the project inside it";
    else if (!appdata.empty() && winpath::within(p.root, appdata) && (temp.empty() || !winpath::within(p.root, temp) || winpath::within(temp, p.root)))
        p.refused = "this folder holds the settings and passwords of programs";
    else if (const std::string e = forbidden_path(p.folder.size() > 3 ? p.folder.substr(3) : ""); !e.empty()) p.refused = e;
    if (p.refused.empty()) p.scan = scan_folder(p.root, include, {(size_t)l.files, (unsigned long long)l.mb << 20}, contents);
    return p;
}

// ------------------------------------------------------------------------------------------------ the copy
static bool valid_id(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    for (char c : id) if (!isalnum((unsigned char)c) && c != '_') return false;
    return true;
}
std::wstring Work::dir(const wchar_t* sub) const { return agent_folder() + L"\\" + widen(id_) + (*sub ? std::wstring(L"\\") + sub : L""); }
std::wstring Work::at(const wchar_t* sub, const std::string& rel) const { return dir(sub) + L"\\" + backslashed(rel); }

std::shared_ptr<Work> Work::create(const std::string& id, const std::string& folder, const std::vector<std::string>& include, const Limits& l, const std::string& test,
                                   const std::string& programs, std::string& err, std::string& code) {
    code = "folder_refused";
    if (!valid_id(id)) { err = "bad id"; return nullptr; }
    Preview p = preview(folder, include, l, true);
    if (!p.refused.empty()) { err = p.refused; return nullptr; }
    if (!p.scan.stopped.empty()) { code = "too_big"; err = "the folder is too large for this mode: " + p.scan.stopped; return nullptr; }
    if (p.scan.files.empty()) { err = "there is nothing in this folder that can be copied"; return nullptr; }
    std::shared_ptr<Work> w(new Work);
    w->id_ = id;
    w->folder_ = p.folder;
    w->root_ = p.root;
    w->root_id_ = winpath::file_id(p.root);
    w->created_ = now_s();
    w->limits_ = l;
    w->test_ = test;
    w->programs_ = programs;
    w->include_ = include;
    w->left_ = std::move(p.scan.left);
    w->left_more_ = p.scan.left_more;
    code = "copy_failed";
    const std::wstring d = w->dir();
    auto fail = [&](const char* why) { delete_tree(d); err = why; return std::shared_ptr<Work>(); };
    ULARGE_INTEGER fr{};
    if (!make_folders(d + L"\\copy")) return fail("the copy could not be made in the data folder");
    if (GetDiskFreeSpaceExW(d.c_str(), &fr, nullptr, nullptr) && fr.QuadPart < p.scan.bytes * 3 + (1ull << 30)) return fail("not enough free space on the drive of the data folder");
    for (const std::string& x : p.scan.dirs) make_folders(w->at(L"copy", x));
    for (const FileEntry& f : p.scan.files) {
        std::string data;
        const std::string k = lower_path(f.rel);
        if (w->files_.count(k)) {                             // possible in folders that tell a.txt from A.txt
            if (w->left_.size() < Scan::kMaxLeft) w->left_.push_back({f.rel, false, "unreadable", "another file has the same name but for upper and lower case"});
            else w->left_more_++;
            continue;
        }
        if (!read_whole(p.root + L"\\" + backslashed(f.rel), data, (unsigned long long)l.mb << 20)) {
            if (w->left_.size() < Scan::kMaxLeft) w->left_.push_back({f.rel, false, "unreadable", "it could not be read (in use, or no permission)"});
            else w->left_more_++;
            continue;
        }
        if (!write_whole(w->at(L"copy", f.rel), data)) return fail("the copy could not be written (is the drive full?)");
        w->files_[k] = {f.rel, sha(data), data.size()};
        w->here_[k] = {f.rel, data.size()};
    }
    Value m = Value::object(), fs = Value::array();
    for (auto& [k, o] : w->files_) {
        Value x = Value::array();
        x.push(S(o.rel));
        x.push(S(o.hash));
        x.push(I(o.size));
        fs.push(std::move(x));
    }
    m.set("files", std::move(fs));
    m.set("left_out", left_out_value(w->left_));
    m.set("left_out_more", I(w->left_more_));
    if (!write_whole(d + L"\\manifest.json", m.dump()) || !w->save()) return fail("the copy could not be written (is the drive full?)");
    err.clear();
    code.clear();
    return w;
}

bool Work::save() {
    if (batch_) return true;
    Value o = Value::object();
    o.set("version", I(1));
    o.set("id", S(id_));
    o.set("folder", S(folder_));
    o.set("root", S(narrow(root_)));
    o.set("root_volume", I(root_id_.volume));
    o.set("root_index", S(std::to_string(root_id_.index)));
    o.set("created", Value::number(created_));
    Value l = Value::object();
    limits_value(limits_, l);
    o.set("limits", std::move(l));
    o.set("test", S(test_));
    o.set("programs", S(programs_));
    o.set("include", strs(include_));
    o.set("made_dirs", strs(made_dirs_));
    o.set("next_change", I(next_change_));
    o.set("last_test", last_test_);
    o.set("closed", Value::boolean(closed_));
    if (grant_) {
        Value g = Value::object(), gl = Value::object();
        g.set("mode", S("agent"));
        g.set("given", Value::number(grant_->given));
        g.set("task", S(grant_->task));
        g.set("plan", S(grant_->plan));
        g.set("copy", S(grant_->copy));
        limits_value(grant_->limits, gl);
        g.set("limits", std::move(gl));
        g.set("test", S(grant_->test));
        g.set("programs", S(grant_->programs));
        o.set("grant", std::move(g));
    }
    Value cs = Value::array();
    for (auto& [k, c] : changes_) {
        Value x = Value::object();
        x.set("id", S(c.id));
        x.set("path", S(c.rel));
        x.set("base", S(c.base));
        x.set("now", S(c.now));
        x.set("by", S(c.by));
        x.set("state", S(c.state));
        x.set("why", S(c.why));
        x.set("written", S(c.written));
        x.set("backup", Value::boolean(c.backup));
        cs.push(std::move(x));
    }
    o.set("changes", std::move(cs));
    return write_whole(dir(L"task.json"), o.dump());
}

// The state of a task, which nobody may take for lost because a backup or a scanner has it open: read_whole_file tries for a while.
static bool read_state(const std::wstring& p, std::string& out, bool* busy) {
    bool missing = false;
    if (tools::read_whole_file(narrow(p), out, missing)) return true;
    if (busy && !missing) *busy = true;
    return false;
}
std::shared_ptr<Work> Work::open(const std::string& id, std::string& err, bool* busy) {
    err = "the copy of this task is gone, or its files are damaged";
    if (!valid_id(id)) return nullptr;
    std::shared_ptr<Work> w(new Work);
    w->id_ = id;
    std::string a, b, e;
    Value o, m;
    if (!read_state(w->dir(L"task.json"), a, busy) || !tj::parse(a, o, e) || o.int_or("version", 0) != 1 || o.str_or("id", "") != id) return nullptr;
    if (!read_state(w->dir(L"manifest.json"), b, busy) || !tj::parse(b, m, e) || !m.get("files")) return nullptr;
    w->folder_ = o.str_or("folder", "");
    w->root_ = widen(o.str_or("root", ""));
    w->root_id_.volume = (DWORD)o.int_or("root_volume", 0);
    w->root_id_.index = strtoull(o.str_or("root_index", "0").c_str(), nullptr, 10);
    w->root_id_.ok = w->root_id_.index != 0;
    w->created_ = o.num_or("created", 0);
    if (!read_limits(o.get("limits"), w->limits_).empty()) return nullptr;
    w->test_ = o.str_or("test", "");
    w->programs_ = o.str_or("programs", "none");
    if (const Value* v = o.get("include")) for (auto& x : v->a) w->include_.push_back(x.s);
    if (const Value* v = o.get("made_dirs")) for (auto& x : v->a) w->made_dirs_.push_back(x.s);
    w->next_change_ = (int)o.int_or("next_change", 1);
    if (const Value* v = o.get("last_test")) w->last_test_ = *v;
    w->closed_ = o.bool_or("closed", false);
    if (const Value* g = o.get("grant"); g && g->str_or("mode", "") == "agent") {
        auto r = std::make_unique<GrantRec>();
        r->given = g->num_or("given", 0);
        r->task = g->str_or("task", "");
        r->plan = g->str_or("plan", "");
        r->copy = g->str_or("copy", "");
        r->test = g->str_or("test", "");
        r->programs = g->str_or("programs", "none");
        if (read_limits(g->get("limits"), r->limits).empty()) w->grant_ = std::move(r);
    }
    for (const Value& f : m.get("files")->a) {
        if (f.a.size() != 3) return nullptr;
        const std::string k = lower_path(f.a[0].s);
        w->files_[k] = {f.a[0].s, f.a[1].s, (unsigned long long)f.a[2].i};
        w->here_[k] = {f.a[0].s, (unsigned long long)f.a[2].i};
    }
    if (const Value* v = m.get("left_out")) for (auto& x : v->a) w->left_.push_back({x.str_or("path", ""), x.bool_or("dir", false), x.str_or("kind", ""), x.str_or("why", "")});
    w->left_more_ = (size_t)m.int_or("left_out_more", 0);
    if (const Value* v = o.get("changes"))
        for (auto& x : v->a) {
            Change c;
            c.id = x.str_or("id", "");
            c.rel = x.str_or("path", "");
            c.base = x.str_or("base", "");
            c.now = x.str_or("now", "");
            c.by = x.str_or("by", "tool");
            c.state = x.str_or("state", "open");
            c.why = x.str_or("why", "");
            c.written = x.str_or("written", "");
            c.backup = x.bool_or("backup", false);
            const std::string k = lower_path(c.rel);
            if (c.now.empty()) w->here_.erase(k);
            else {
                WIN32_FILE_ATTRIBUTE_DATA fa{};
                GetFileAttributesExW(w->at(L"copy", c.rel).c_str(), GetFileExInfoStandard, &fa);
                w->here_[k] = {c.rel, ((unsigned long long)fa.nFileSizeHigh << 32) | fa.nFileSizeLow};
            }
            if (c.state == "writing") {                       // the server ended while the real file was written
                std::string h;
                const bool known = w->real_hash(c.rel, h);
                c.state = known && h == c.written ? "accepted" : known && h == c.base ? "open" : "interrupted";
                if (c.state == "interrupted") c.why = "the server ended while this file was written: undo puts back what was there before";
            }
            w->changes_[k] = std::move(c);
        }
    if (!w->closed_) {                                        // a change of the copy that was not noted any more: the disk counts
        const Scan s = scan_folder(w->dir(L"copy"), {"*"}, {1000000, 1ull << 40}, false);
        w->batch_ = true;
        for (const FileEntry& f : s.files) {
            if (f.rel.size() > 7 && f.rel.compare(f.rel.size() - 7, 7, ".nc-tmp") == 0) { DeleteFileW(w->at(L"copy", f.rel).c_str()); continue; }
            const std::string k = lower_path(f.rel);
            const auto h = w->here_.find(k);
            std::string data;
            if (h != w->here_.end() && h->second.size == f.size && !w->changes_.count(k) && !file_there(w->at(L"base", f.rel))) continue;
            if (read_whole(w->at(L"copy", f.rel), data) && sha(data) != w->now_hash(k)) w->put(f.rel, &data, "tool");
        }
        std::vector<std::string> gone;
        for (auto& [k, f] : w->here_) if (!file_there(w->at(L"copy", f.rel))) gone.push_back(f.rel);
        for (auto& r : gone) w->put(r, nullptr, "tool");
        w->batch_ = false;
    }
    w->save();
    err.clear();
    return w;
}

std::string Work::now_hash(const std::string& key) const {
    if (auto c = changes_.find(key); c != changes_.end()) return c->second.now;
    auto f = files_.find(key);
    return f == files_.end() ? "" : f->second.hash;
}
void Work::count(unsigned long long& files, unsigned long long& bytes) const {
    files = here_.size();
    bytes = 0;
    for (auto& [k, f] : here_) bytes += f.size;
}
std::string Work::put(const std::string& rel0, const std::string* data, const char* by) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (closed_) return "the copy is closed";
    const std::string key = lower_path(rel0);
    const auto h = here_.find(key);
    const std::string rel = h != here_.end() ? h->second.rel : rel0;
    if (data) {
        unsigned long long n, z;
        count(n, z);
        if (h == here_.end()) n++;
        else z -= h->second.size;
        if (n > (unsigned long long)limits_.files) return "the copy may hold at most " + std::to_string(limits_.files) + " files";
        if (z + data->size() > (unsigned long long)limits_.mb << 20) return "the copy may hold at most " + std::to_string(limits_.mb) + " MB";
    }
    const auto o = files_.find(key);
    const std::wstring p = at(L"copy", rel), b = at(L"base", rel);
    if (o != files_.end() && !file_there(b)) {                // its first state is kept before the first change
        std::string old;
        if (file_there(p) && (!read_whole(p, old) || sha(old) != o->second.hash || !write_whole(b, old))) return "the first state of " + rel + " could not be kept: nothing was changed";
    }
    if (data ? !write_whole(p, *data) : !DeleteFileW(p.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND && GetLastError() != ERROR_PATH_NOT_FOUND)
        return "could not " + std::string(data ? "write " : "delete ") + rel + " (is there a folder of this name, or is the path too long?)";
    if (data) here_[key] = {rel, data->size()};
    else here_.erase(key);
    const std::string base = o == files_.end() ? "" : o->second.hash, now = data ? sha(*data) : "";
    auto c = changes_.find(key);
    if (base == now) { if (c != changes_.end()) changes_.erase(c); }
    else {
        if (c == changes_.end()) {
            c = changes_.emplace(key, Change()).first;
            c->second.id = "c" + std::to_string(next_change_++);
            c->second.rel = rel;
            c->second.base = base;
        }
        c->second.now = now;
        c->second.by = by;
    }
    if (last_test_.is_obj()) last_test_.set("after_last_change", Value::boolean(false));
    return save() ? "" : kFull;
}
unsigned long long Work::version() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    std::string t;
    for (auto& [k, c] : changes_) t += k + "\n" + c.now + "\n";
    return tools::fnv1a64(t.data(), t.size());
}

// ------------------------------------------------------------------------------------------------ the permission
void Work::approve(const std::string& plan, const Limits& l, const std::string& test, const std::string& programs) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    limits_ = l;
    test_ = test;
    programs_ = programs;
    grant_.reset(new GrantRec{now_s(), id_, plan, narrow(dir(L"copy")), l, test, programs});
    save();
}
void Work::end_grant() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (!grant_) return;
    grant_.reset();
    save();
}
std::string Work::grant_error(const std::string& name) const {
    if (reads_only(name)) return "";
    if (!grant_ || closed_ || grant_->task != id_ || grant_->copy != narrow(dir(L"copy"))) return "no permission";
    if (name == "run_tests") return grant_->programs == "none" ? "The person did not allow programs in this task." : "";
    if (name == "run_command") return grant_->programs != "all" ? "The person did not allow this tool in this task." : "";
    return "";
}
bool Work::granted() const { std::lock_guard<std::recursive_mutex> g(mu_); return grant_error("write_file").empty(); }
std::string Work::test() { std::lock_guard<std::recursive_mutex> g(mu_); return test_; }
std::string Work::programs() { std::lock_guard<std::recursive_mutex> g(mu_); return programs_; }
Limits Work::limits() { std::lock_guard<std::recursive_mutex> g(mu_); return limits_; }

Value Work::grant_value() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (!grant_) return Value::null();
    Value o = Value::object();
    std::vector<std::string> t;
    for (const char* n : {"replace_text", "write_file", "delete_file", "run_tests", "run_command"})
        if (grant_error(n).empty() && (strcmp(n, "run_tests") || !grant_->test.empty())) t.push_back(n);
    o.set("given", Value::number(grant_->given));
    o.set("plan", S(grant_->plan));
    o.set("tools", strs(t));
    o.set("programs", S(grant_->programs));
    o.set("test", S(grant_->test));
    return o;
}
Value Work::copy_value() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Value o = Value::object();
    unsigned long long n, z;
    count(n, z);
    o.set("files", I(n));
    o.set("bytes", I(z));
    o.set("left_out", I(left_.size() + left_more_));
    o.set("exists", Value::boolean(!closed_));
    return o;
}
Value Work::last_test_value() { std::lock_guard<std::recursive_mutex> g(mu_); return last_test_; }
Value Work::counts_value() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    int n[6] = {};
    for (auto& [k, c] : changes_) {
        n[c.base.empty() ? 0 : c.now.empty() ? 2 : 1]++;
        n[c.state == "accepted" ? 4 : c.state == "refused" ? 5 : 3]++;
    }
    Value o = Value::object();
    const char* names[6] = {"new", "changed", "deleted", "open", "accepted", "refused"};
    for (int i = 0; i < 6; i++) o.set(names[i], I(n[i]));
    return o;
}

// ------------------------------------------------------------------------------------------------ the review
// files that other programs run or obey without being asked
static bool runs_by_itself(const std::string& rel) {
    const std::string r = "/" + lower_path(rel), n = r.substr(r.rfind('/') + 1);
    for (const char* d : {"/.vscode/", "/.idea/", "/.github/", "/.husky/", "/.circleci/", "/.devcontainer/", "/.cargo/", "/node_modules/", "/.config/", "/.mvn/", "/.gitlab/", "/.buildkite/"}) if (r.find(d) != std::string::npos) return true;
    for (const char* f : {"package.json", "makefile", "cmakelists.txt", "setup.py", "setup.cfg", "pyproject.toml", "conftest.py", "tox.ini", "noxfile.py", "build.rs", "build.gradle", "build.gradle.kts",
                          "gemfile", "rakefile", "dockerfile", "docker-compose.yml", "compose.yaml", ".gitlab-ci.yml", "jenkinsfile", ".pre-commit-config.yaml", ".gitattributes", ".gitmodules",
                          ".envrc", "desktop.ini", "autorun.inf", "sitecustomize.py", "usercustomize.py", ".mcp.json", ".gitconfig", ".bashrc", ".bash_profile", ".profile", ".zshrc", ".yarnrc", ".yarnrc.yml",
                          ".pnpmfile.cjs", "gradlew", "configure", "justfile", "taskfile.yml", "cargo.toml", "pom.xml", "composer.json", "nuget.config", "meson.build", "wscript", "sconstruct", "pytest.ini", "manage.py",
                          "agents.md"})
        if (n == f) return true;
    const size_t dot = n.rfind('.');
    const std::string e = dot == std::string::npos ? "" : n.substr(dot);
    if (n.find(".config.") != std::string::npos || n.compare(0, 9, "gruntfile") == 0 || n.compare(0, 8, "gulpfile") == 0) return true;      // vite.config.js, jest.config.ts: run by their tool
    for (const char* x : {".wsh", ".jse", ".msc", ".pif", ".inf", ".scf", ".msix", ".appx", ".appref-ms", ".library-ms", ".search-ms", ".code-workspace", ".cmake", ".mk", ".pyw", ".pyc", ".pyd", ".sys", ".ocx", ".xll",
                          ".xlam", ".dotm", ".pptm", ".so", ".dylib", ".exe", ".dll", ".com", ".scr", ".msi", ".bat", ".cmd", ".ps1", ".psm1", ".psd1", ".vbs", ".vbe", ".wsf", ".hta", ".reg", ".lnk", ".url", ".sh", ".sln", ".csproj", ".vbproj",
                          ".fsproj", ".vcxproj", ".props", ".targets", ".pth", ".cpl", ".jar", ".docm", ".xlsm"})
        if (e == x) return true;
    return false;
}
Value Work::change_value(const Change& c, bool with_hunks) {
    Value o = Value::object();
    o.set("id", S(c.id));
    o.set("path", S(c.rel));
    o.set("kind", S(c.kind()));
    o.set("state", S(c.state));
    o.set("why", S(c.why));
    o.set("before", S(c.base));
    o.set("after", S(c.now));
    o.set("by", S(c.by));
    o.set("backup", Value::boolean(c.backup));
    if (!with_hunks) return o;
    std::string a, b, h;
    const bool have = (c.base.empty() || read_whole(at(L"base", c.rel), a)) && (c.now.empty() || read_whole(at(L"copy", c.rel), b));
    const bool bin = binary(a) || binary(b), large = a.size() + b.size() > (4u << 20);
    Value w = Value::array(), hs = Value::array();
    if (runs_by_itself(c.rel)) w.push(S("Other programs run or obey this file by themselves (an editor, a build, an installer): read it with care."));
    if (b.size() > 2 && b[0] == 'M' && b[1] == 'Z' && bin) w.push(S("This is a program."));
    if (!bin && !large) if (const std::string s = find_secret(b); !s.empty()) w.push(S("The new text " + s + "."));
    // a change that is not shown, or not all of it, must say so: accepting takes what is not shown too
    if (!have) w.push(S("The files of the copy could not be read: this change cannot be shown."));
    else if (bin) w.push(S("This is not a text file: what is in it cannot be shown."));
    else if (large) w.push(S("The file is too large: the change is not shown. Accepting takes all of it."));
    if (!c.now.empty()) {
        const std::string t = " " + lower_path(test_), path = lower_path(c.rel), name = path.substr(path.rfind('/') + 1);
        const size_t i = t.find(name);
        if (i != std::string::npos && !isalnum((unsigned char)t[i - 1]) && t[i - 1] != '_' && t[i - 1] != '-') w.push(S("The test command names this file: a test that passes may say nothing any more."));
    }
    // also after a refused attempt: the original may be back
    bool twin = false;
    if ((c.state == "open" || c.state == "conflict") && real_hash(c.rel, h, &twin)) {
        if (h == c.base && !twin) { o.set("state", S("open")); if (c.state == "conflict") o.set("why", S("")); }
        else if (h != c.base) o.set("state", S("conflict"));
        if (h != c.base) o.set("why", S(c.base.empty() ? "a file of this name exists in the folder now" : h.empty() ? "the file is no longer in the folder" : "the file in the folder was changed since the copy was made"));
    }
    size_t added = 0, removed = 0, lines = 0;
    bool cut = false, long_line = false, hidden_break = false, inexact = false, line_ends = false, whole = bin || large || c.base.empty() || c.now.empty();
    auto line = [](const char* mark, const std::string& t) { Value p = Value::array(); p.push(S(mark)); p.push(S(t)); return p; };
    // which line ends the file had: an added line may bring the other one
    const auto a_all = std::count(a.begin(), a.end(), '\n');
    long long a_cr = 0;
    for (size_t i = a.find("\r\n"); i != std::string::npos; i = a.find("\r\n", i + 2)) a_cr++;
    if (have && !bin && !large) {
        const Diff d = diff_lines(a, b);
        added = d.added;
        removed = d.removed;
        whole |= d.whole;
        for (size_t k = 0; k < d.hunks.size() && !cut; k++) {
            const Hunk& u = d.hunks[k];
            Value x = Value::object(), ls = Value::array();
            size_t gone[2] = {0, 0}, come[2] = {0, 0};             // lines that end with LF, with CR LF
            for (const DiffLine& l : u.lines) {
                if (++lines > 2000) { cut = true; break; }
                std::string_view t = l.text;
                const bool nl = !t.empty() && t.back() == '\n';
                if (nl) t.remove_suffix(1);
                const bool cr = !t.empty() && t.back() == '\r';
                if (cr) t.remove_suffix(1);
                if (nl && l.mark != ' ') (l.mark == '-' ? gone : come)[cr]++;
                const std::string_view shown = t.substr(0, tj::utf8_prefix(t, 2000));
                if (l.mark != ' ') { long_line |= shown.size() < t.size(); hidden_break |= t.find('\r') != std::string_view::npos; }
                const char mark[2] = {l.mark, 0};
                const std::string text = tj::utf8_sanitize(shown);
                inexact |= l.mark != ' ' && text != shown;
                ls.push(line(mark, text + (shown.size() < t.size() ? " [...]" : "")));
                if (!nl) ls.push(line("\\", "no line end at the end of the file"));
            }
            line_ends |= (gone[0] && !gone[1] && come[1]) || (gone[1] && !gone[0] && come[0]) || (a_all && !a_cr && come[1]) || (a_all && a_cr == a_all && come[0]);
            x.set("n", I(k + 1));
            x.set("old_start", I(u.old_start + (u.old_lines ? 1 : 0)));
            x.set("old_lines", I(u.old_lines));
            x.set("new_start", I(u.new_start + (u.new_lines ? 1 : 0)));
            x.set("new_lines", I(u.new_lines));
            x.set("lines", std::move(ls));
            hs.push(std::move(x));
        }
    }
    if (long_line) w.push(S("A line is longer than 2,000 characters: its end is not shown. Accepting takes all of it."));
    if (inexact) w.push(S("A line holds bytes that are not UTF-8 text: they cannot be shown exactly, and two lines that look the same can differ."));
    if (line_ends) w.push(S("The ends of some lines change (LF or CR LF): this cannot be seen in the lines."));
    if (hidden_break) w.push(S("A line holds a line break that most programs do not show: what follows it is a line of its own."));
    o.set("binary", Value::boolean(bin));
    o.set("bytes_before", I(a.size()));
    o.set("bytes_after", I(b.size()));
    o.set("added", I(added));
    o.set("removed", I(removed));
    o.set("whole_only", Value::boolean(whole));
    o.set("cut", Value::boolean(cut));
    o.set("warnings", std::move(w));
    o.set("hunks", std::move(hs));
    return o;
}
Value Work::changes_value() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Value a = Value::array();
    for (auto& [k, c] : changes_) a.push(change_value(c, !closed_));
    return a;
}
Change* Work::find(const std::string& id) {
    for (auto& [k, c] : changes_) if (c.id == id) return &c;
    return nullptr;
}
bool Work::decided() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    for (auto& [k, c] : changes_) if (c.state == "accepted" || c.state == "refused" || c.state == "interrupted") return true;
    return false;
}
static Value result(const std::string& id, bool ok, const std::string& state, const std::string& code = "", const std::string& msg = "") {
    Value o = Value::object();
    o.set("id", S(id));
    o.set("ok", Value::boolean(ok));
    o.set("state", S(state));
    if (!code.empty()) o.set("code", S(code));
    if (!msg.empty()) o.set("message", S(msg));
    return o;
}
Value Work::accept(const Pick& p) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Change* c = find(p.id);
    auto no = [&](const char* code, const std::string& why) { return result(p.id, false, c ? c->state : "", code, why); };
    if (!c || closed_) return no("not_open", "this change is not open any more");
    if (c->state != "open" && c->state != "conflict") return no("not_open", "this change was decided already");
    if (p.after != c->now) return no("changed_since", "the copy changed after you looked at it: look at the change again");
    std::string b, code, why;
    const bool del = c->now.empty();
    if (!del && (!read_whole(at(L"copy", c->rel), b) || sha(b) != c->now)) return no("changed_since", "the file of the copy is not what was shown");
    if (!p.all) {
        std::string a;
        const bool text = !del && !c->base.empty() && read_whole(at(L"base", c->rel), a) && sha(a) == c->base && !binary(a) && !binary(b);
        const Diff d = text ? diff_lines(a, b) : Diff();
        if (!text || d.whole) return no("not_open", "this change can only be taken as a whole");
        std::vector<bool> take(d.hunks.size(), false);
        for (int n : p.hunks) {
            if (n < 1 || n > (int)take.size()) return no("not_open", "there is no part " + std::to_string(n));
            take[(size_t)n - 1] = true;
        }
        if (std::find(take.begin(), take.end(), true) == take.end()) return no("not_open", "no part was chosen");
        b = apply_hunks(a, d, take);
    }
    if (!write_real(*c, del ? nullptr : &b, code, why)) {
        if (c->state != "interrupted") c->state = code == "in_use" || code == "read_only" || code == "write_failed" ? "open" : "conflict";
        c->why = why;
        save();
        return no(code.c_str(), why);
    }
    c->state = "accepted";
    c->why.clear();
    save();
    Value r = result(p.id, true, c->state);
    r.set("backup", Value::boolean(c->backup));
    return r;
}
Value Work::refuse(const std::string& id) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Change* c = find(id);
    if (!c || (c->state != "open" && c->state != "conflict")) return result(id, false, c ? c->state : "", "not_open", "this change was decided already");
    c->state = "refused";
    c->why.clear();
    save();
    return result(id, true, c->state);
}
Value Work::undo(const std::string& id) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    Change* c = find(id);
    if (c && c->state == "refused" && !closed_) {
        c->state = "open";
        save();
        return result(id, true, c->state);
    }
    if (!c || (c->state != "accepted" && c->state != "interrupted")) return result(id, false, c ? c->state : "", "not_open", "this change was not accepted");
    std::string code, why;
    if (!put_back(*c, code, why)) return result(id, false, c->state, code, why);
    c->state = closed_ ? "refused" : "open";
    c->why.clear();
    c->written.clear();
    c->backup = false;
    save();
    DeleteFileW(at(L"backup", c->rel).c_str());
    return result(id, true, c->state);
}
bool Work::closed() { std::lock_guard<std::recursive_mutex> g(mu_); return closed_; }
bool Work::can_undo() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    for (auto& [k, c] : changes_) if (c.state == "accepted" || c.state == "interrupted" || c.state == "writing") return true;
    return false;
}
void Work::close() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    if (closed_) return;
    for (auto& [k, c] : changes_) if (c.state == "open" || c.state == "conflict") c.state = "refused";
    grant_.reset();
    closed_ = true;
    save();
    delete_tree(dir(L"copy"));
    delete_tree(dir(L"base"));
}
void Work::remove() {
    std::lock_guard<std::recursive_mutex> g(mu_);
    grant_.reset();
    closed_ = true;
    delete_tree(dir());
}
int Work::drop_backups(double older_than) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    int n = 0;
    for (auto& [k, c] : changes_) {
        WIN32_FILE_ATTRIBUTE_DATA fa{};
        const std::wstring p = at(L"backup", c.rel);
        if (!c.backup || !GetFileAttributesExW(p.c_str(), GetFileExInfoStandard, &fa)) continue;
        const double t = (double)(((((unsigned long long)fa.ftLastWriteTime.dwHighDateTime) << 32) | fa.ftLastWriteTime.dwLowDateTime) - 116444736000000000ull) / 1e7;
        if (t < older_than && DeleteFileW(p.c_str())) { c.backup = false; n++; }
    }
    if (n) save();
    return n;
}

// ------------------------------------------------------------------------------------------------ the real folder
struct Work::Real {
    HANDLE h = INVALID_HANDLE_VALUE;
    std::vector<HANDLE> parents;                  // held open: no folder on the way can be renamed or replaced meanwhile
    std::vector<std::string> made;                // folders made on the way
    bool keep = false;                            // the made folders stay
    std::wstring root;
    void close() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
        for (HANDLE p : parents) CloseHandle(p);
        parents.clear();
    }
    ~Real() {
        close();
        for (size_t k = keep ? 0 : made.size(); k-- > 0;) RemoveDirectoryW((root + L"\\" + backslashed(made[k])).c_str());
    }
};
static bool erase_open(HANDLE h) { FILE_DISPOSITION_INFO x{TRUE}; return SetFileInformationByHandle(h, FileDispositionInfo, &x, sizeof x) != 0; }

// Opens root\rel. Every folder on the way is opened and held, and each must really be the folder of that name below the
// root: a link, a short name (PROGRA~1) or a replaced folder has another final path and is refused.
bool Work::open_real(const std::string& rel, DWORD access, DWORD disposition, bool make_dirs, Real& f, std::string& code, std::string& why) {
    auto no = [&](const char* c, const std::string& w) { code = c; why = w; return false; };
    auto same = [](HANDLE h, const std::wstring& want) {
        std::wstring fin = winpath::final_path(h);
        while (fin.size() > 7 && fin.back() == L'\\') fin.pop_back();
        return fin.size() == want.size() && winpath::within(fin, want);
    };
    f.root = root_;
    if (!root_id_.ok || !winpath::file_id(root_).same(root_id_)) return no("outside", "the folder is not the one that was copied any more");
    std::string norm;
    if (const std::string e = check_rel(rel, norm, true); !e.empty() || norm != rel) return no("outside", e.empty() ? "this path is not accepted" : e);
    std::wstring cur = root_;
    BY_HANDLE_FILE_INFORMATION bi{};
    for (size_t a = 0;;) {
        HANDLE d = CreateFileW(cur.c_str(), FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | winpath::kAnonymous, nullptr);
        if (d == INVALID_HANDLE_VALUE) return no("missing", "a folder on the way to it could not be opened");
        f.parents.push_back(d);
        if (!same(d, cur)) return no("link", "a folder on the way to it is a link");
        if (!GetFileInformationByHandle(d, &bi) || !(bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return no("missing", "a folder on the way to it is a file now");
        const size_t e = rel.find('/', a);
        cur += L"\\" + widen(rel.substr(a, e == std::string::npos ? e : e - a));
        if (!winpath::links_stay_inside(root_, cur)) return no("link", "there is a link on the way to it");
        if (e == std::string::npos) break;
        a = e + 1;
        if (file_there(cur)) continue;
        if (!make_dirs) return no("missing", "its folder does not exist");
        if (!CreateDirectoryW(cur.c_str(), nullptr)) return no("write_failed", "its folder could not be made (error " + std::to_string(GetLastError()) + ")");
        f.made.push_back(rel.substr(0, e));
    }
    std::wstring target;
    if (winpath::read_link(cur, target) != 0) return no("link", "it is a link now");
    f.h = CreateFileW(cur.c_str(), access, FILE_SHARE_READ, nullptr, disposition, FILE_ATTRIBUTE_NORMAL | winpath::kAnonymous, nullptr);
    if (f.h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return no("missing", "the file is no longer in the folder");
        if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) return no("exists", "a file of this name exists in the folder now");
        if (e == ERROR_SHARING_VIOLATION) return no("in_use", "another program has the file open");
        if (e == ERROR_ACCESS_DENIED) return no("read_only", "the file is read-only, or a folder, or you have no permission");
        return no("write_failed", "the file could not be opened (error " + std::to_string(e) + ")");
    }
    if (!same(f.h, cur)) {
        if (disposition == CREATE_NEW) erase_open(f.h);
        return no("link", "it leads to another place");
    }
    if (!GetFileInformationByHandle(f.h, &bi) || (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return no("exists", "a folder of this name exists");
    if (bi.nNumberOfLinks > 1 && access != GENERIC_READ) return no("hard_link", "the file has a second name on the disk (a hard link), perhaps outside the folder");
    return true;
}
bool Work::real_hash(const std::string& rel, std::string& hash, bool* twin) {
    Real f;
    std::string code, why, data;
    hash.clear();
    if (!open_real(rel, GENERIC_READ, OPEN_EXISTING, false, f, code, why)) return code == "missing";
    if (!read_handle(f.h, data, 1ull << 32)) return false;
    BY_HANDLE_FILE_INFORMATION bi{};
    if (twin) *twin = GetFileInformationByHandle(f.h, &bi) && bi.nNumberOfLinks > 1;
    hash = sha(data);
    return true;
}
bool Work::write_real(Change& c, const std::string* data, std::string& code, std::string& why) {
    Real f;
    auto no = [&](const char* k, const std::string& w) { code = k; why = w; return false; };
    std::string old, check;
    const bool fresh = c.base.empty();
    if (!open_real(c.rel, GENERIC_READ | (data ? GENERIC_WRITE : 0) | (fresh || !data ? DELETE : 0), fresh ? CREATE_NEW : OPEN_EXISTING, fresh, f, code, why)) return false;
    if (!fresh) {
        if (!read_handle(f.h, old, 1ull << 32)) return no("write_failed", "the file could not be read");
        if (sha(old) != c.base) return no("changed_outside", "the file in the folder was changed since the copy was made");
        if (!write_whole(at(L"backup", c.rel), old) || !read_whole(at(L"backup", c.rel), check) || check != old) return no("write_failed", "the backup could not be written: nothing was changed");
        c.backup = true;
    }
    c.written = data ? sha(*data) : "";
    c.state = "writing";                                      // noted before the first byte: see open()
    made_dirs_.insert(made_dirs_.end(), f.made.begin(), f.made.end());
    if (!save()) { if (fresh) erase_open(f.h); return no("write_failed", kFull); }
    f.keep = true;
    if (!data) return erase_open(f.h) || no("read_only", "the file could not be deleted (is it read-only?)");
    if (write_handle(f.h, *data)) return true;
    f.keep = !fresh;
    if (fresh) erase_open(f.h);
    else if (!write_handle(f.h, old)) {
        c.state = "interrupted";
        return no("write_failed", "the file was only written in part: undo puts back what was there before");
    }
    return no("write_failed", "the file could not be written (is the drive full?): it was left as it was");
}
bool Work::put_back(Change& c, std::string& code, std::string& why) {
    Real f;
    auto no = [&](const char* k, const std::string& w) { code = k; why = w; return false; };
    std::string old, cur;
    const DWORD all = GENERIC_READ | GENERIC_WRITE | DELETE;
    if (!c.base.empty() && (!c.backup || !read_whole(at(L"backup", c.rel), old) || sha(old) != c.base)) return no("no_backup", "the backup is gone");
    if (c.written.empty() && c.state == "accepted") {         // it was deleted
        if (!open_real(c.rel, all, CREATE_NEW, true, f, code, why)) return false;
        f.keep = true;
        return write_handle(f.h, old) || no("write_failed", "the file could not be written");
    }
    if (!open_real(c.rel, all, OPEN_EXISTING, false, f, code, why)) return false;
    if (!read_handle(f.h, cur, 1ull << 32)) return no("write_failed", "the file could not be read");
    if (c.state == "accepted" && sha(cur) != c.written) return no("changed_outside", "the file was changed after you accepted it");
    if (!c.base.empty()) return write_handle(f.h, old) || no("write_failed", "the file could not be written");
    if (!erase_open(f.h)) return no("write_failed", "the file could not be deleted");
    f.close();
    for (size_t k = made_dirs_.size(); k-- > 0;)              // the folders that were made for it, when they are empty
        if (c.rel.compare(0, made_dirs_[k].size() + 1, made_dirs_[k] + "/") == 0 && RemoveDirectoryW((root_ + L"\\" + backslashed(made_dirs_[k])).c_str()))
            made_dirs_.erase(made_dirs_.begin() + (long long)k);
    return true;
}

// ------------------------------------------------------------------------------------------------ the mode
std::string unavailable() {
    if (!tools::tools_switch()) return "the tools are turned off on this server (--tools off)";
    wchar_t b[32768];
    std::wstring e(b, GetModuleFileNameW(nullptr, b, 32768));
    if (!file_there(e.substr(0, e.find_last_of(L'\\') + 1) + L"nc-sandbox.exe")) return "nc-sandbox.exe was not found next to the program";
    return "";
}
void sweep_orphans(const std::function<bool(const std::string&)>& keep) {
    const std::wstring d = agent_folder();
    std::vector<std::wstring> v;
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileW((d + L"\\*").c_str(), &fd);
    if (f == INVALID_HANDLE_VALUE) return;
    do if (wcscmp(fd.cFileName, L".") && wcscmp(fd.cFileName, L"..") && (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) v.push_back(fd.cFileName);
    while (FindNextFileW(f, &fd));
    FindClose(f);
    for (auto& n : v) {
        if (n == L"run") { tools::sandbox_cleanup_once(); delete_tree(d + L"\\run"); }
        else if (n.compare(0, 4, L"job_") == 0 && !keep(narrow(n))) delete_tree(d + L"\\" + n);
    }
}

} // namespace nc::agent
