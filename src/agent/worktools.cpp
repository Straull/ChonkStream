// worktools.cpp - the tools of a work copy (class Work, workcopy.h) and the programs it runs (worktools.h).
#include "worktools.h"

#include <algorithm>
#include <cstring>

#include "../net/egress_text.h"        // wrap_untrusted
#include "../tools/exec.h"
#include "../tools/fstools.h"
#include "../tools/sandbox_client.h"
#include "../tools/settings.h"
#include "diff.h"
#include "texts.h"
#include "workcopy.h"

namespace nc::agent {

using tj::Value;
using tools::narrow;
using tools::widen;

namespace {

ToolReply error(const std::string& s) { ToolReply r; r.content = "Error: " + s; r.is_error = true; return r; }
ToolReply said(const std::string& s) { ToolReply r; r.content = s; return r; }
// head and tail: words of the server; text: what a file or a program says
ToolReply outside(const char* kind, const std::string& source, const std::string& head, const std::string& text, const std::string& tail = "") {
    ToolReply r;
    r.kind = kind;
    r.source = net::clean_source(source);
    r.outside = tj::utf8_sanitize(text);
    r.content = head + net::wrap_untrusted(r.source, r.outside) + tail;
    return r;
}
std::string replace_all(std::string s, const std::string& a, const std::string& b) {
    for (size_t i = 0; !a.empty() && (i = s.find(a, i)) != std::string::npos; i += b.size()) s.replace(i, a.size(), b);
    return s;
}
std::string replace_nocase(std::string s, const std::string& a, const std::string& b) {
    auto low = [](std::string x) { for (char& c : x) c = (char)tolower((unsigned char)c); return x; };
    std::string l = low(s);
    const std::string la = low(a);
    for (size_t i = 0; !a.empty() && (i = l.find(la, i)) != std::string::npos; i += b.size()) { s.replace(i, a.size(), b); l.replace(i, a.size(), b); }
    return s;
}
bool valid_utf8(const std::string& s) { return tj::utf8_sanitize(s) == s; }
bool ascii(const std::string& s) { return std::none_of(s.begin(), s.end(), [](char c) { return (unsigned char)c >= 128; }); }
std::string to_lf(const std::string& s) { return replace_all(s, "\r\n", "\n"); }
// most lines end with CR LF
bool uses_crlf(const std::string& s) { return s.find("\r\n") != std::string::npos && std::count(s.begin(), s.end(), '\n') < 2 * std::count(s.begin(), s.end(), '\r'); }
std::string str(const Value& a, std::initializer_list<const char*> names) {
    for (const char* n : names) if (const Value* v = a.get(n); v && v->is_str()) return v->s;
    return "";
}
bool has_str(const Value& a, std::initializer_list<const char*> names) {
    for (const char* n : names) if (const Value* v = a.get(n); v && v->is_str()) return true;
    return false;
}

struct Tool { const char *name, *description, *parameters; };
const Tool kTools[] = {
    {"list_files", "Lists the files of the folder with their sizes.", R"({"type":"object","properties":{"path":{"type":"string","description":"a sub-folder; the whole folder when left out"}},"required":[]})"},
    {"search_files", "Finds the lines that hold a text, in all files or below one path. Each result is \"path:line: text\".",
     R"({"type":"object","properties":{"text":{"type":"string","description":"what to look for; upper and lower case are the same"},"path":{"type":"string","description":"a sub-folder or a file; everything when left out"},"files":{"type":"string","description":"only files with such a name, like *.py"},"regex":{"type":"boolean","description":"text is a regular expression"}},"required":["text"]})"},
    {"read_file", "Reads a text file. Long files are cut: give first_line and last_line to read a part.",
     R"({"type":"object","properties":{"path":{"type":"string","description":"path of the file"},"first_line":{"type":"integer","description":"first line, from 1"},"last_line":{"type":"integer","description":"last line"}},"required":["path"]})"},
    {"replace_text", "Replaces one passage of a file. old_text must be copied exactly from the file, spaces and line breaks too, and must occur exactly once: take some lines around it when needed.",
     R"({"type":"object","properties":{"path":{"type":"string","description":"path of the file"},"old_text":{"type":"string","description":"the exact passage to replace"},"new_text":{"type":"string","description":"the text that takes its place"}},"required":["path","old_text","new_text"]})"},
    {"write_file", "Writes a new file. For a file that exists already use replace_text, or give overwrite true to replace all of it.",
     R"({"type":"object","properties":{"path":{"type":"string","description":"path of the file"},"content":{"type":"string","description":"the whole content"},"overwrite":{"type":"boolean","description":"replace an existing file"}},"required":["path","content"]})"},
    {"delete_file", "Deletes one file.", R"({"type":"object","properties":{"path":{"type":"string","description":"path of the file"}},"required":["path"]})"},
    {"run_tests", "Runs the test command of the person and returns its output. Files that it writes are not kept.", R"({"type":"object","properties":{},"required":[]})"},
    {"run_command", "Runs one command line (cmd.exe) in the folder: {programs}the usual Windows commands are there. dir, del, Remove-Item, Move-Item and Copy-Item are refused here: use list_files, delete_file, copy, move or ren. A line that needs PowerShell must begin with it. No network, nothing outside the folder, {seconds} seconds at most. Several lines run one after "
                    "another. A longer script is better written with write_file and then run. Every call gets a new copy of the folder: build folders (build, dist, out), caches and files that .gitignore names are not kept for the next one.",
     R"({"type":"object","properties":{"command":{"type":"string","description":"the command line"}},"required":["command"]})"},
    {"finish", "Ends the work.",
     R"({"type":"object","properties":{"status":{"type":"string","enum":["done","cannot"],"description":"done: the goal is reached and checked. cannot: it cannot be reached"},"report":{"type":"string","description":"what you changed and how you checked it, or what is missing; a few sentences"}},"required":["status","report"]})"},
};

} // namespace

// ------------------------------------------------------------------------------------------------ the list
bool Work::reads_only(const std::string& n) { return n == "list_files" || n == "search_files" || n == "read_file"; }

std::string Work::tools_json() {
    const std::string test_cmd = test(), prog = programs();
    const Limits l = limits();
    std::string o;
    for (const Tool& t : kTools) {
        if (!strcmp(t.name, "run_tests") && (prog == "none" || test_cmd.empty())) continue;
        if (!strcmp(t.name, "run_command") && prog != "all") continue;
        std::string d = replace_all(replace_all(t.description, "{programs}", python_folders().empty() ? "powershell and " : "python, powershell and "), "{seconds}", std::to_string(l.run_seconds));
        o += (o.empty() ? "" : ",") + std::string("{\"type\":\"function\",\"function\":{\"name\":\"") + t.name + "\",\"description\":" + tj::quoted(d) + ",\"parameters\":" + t.parameters + "}}";
    }
    return "[" + o + "]";
}

std::string Work::check_rel(const std::string& path, std::string& rel, bool write) const {
    std::string p = path;
    for (char& c : p) if (c == '\\') c = '/';
    while (!p.empty() && (p.back() == ' ' || p.back() == '\n')) p.pop_back();
    while (!p.empty() && p.front() == ' ') p.erase(0, 1);
    while (p.compare(0, 2, "./") == 0) p.erase(0, 2);
    if (p == ".") p.clear();
    if (!p.empty() && p.back() == '/') p.pop_back();
    rel = p;
    if (p.empty()) return write ? "a file name is needed" : "";
    if (p[0] == '/' || (p.size() > 1 && p[1] == ':')) return path + " is outside the folder. Use a path relative to the folder, like src/main.py.";
    if (p.size() > 1000) return "this path is too long";
    if (tj::utf8_sanitize(p) != p) return "this path is not valid text";
    for (size_t a = 0; a <= p.size();) {
        const size_t e = std::min(p.find('/', a), p.size());
        const std::string g = p.substr(a, e - a);
        if (g == "..") return path + " is outside the folder. Use a path relative to the folder.";
        if (g.empty() || g == ".") return "\"" + path + "\" is not a path: empty parts and \".\" are not allowed";
        for (unsigned char c : g) if (c < 0x20 || strchr(":*?\"<>|", c)) return "\"" + g + "\" has a character that is not allowed in a file name";
        if (g.back() == '.' || g.back() == ' ') return "a name may not end with a dot or a space";
        if (winpath::device_name(widen(g))) return "\"" + g + "\" is a device name of Windows";
        a = e + 1;
    }
    if (!write) return "";
    if (const std::string e = forbidden_path(p); !e.empty()) return e + ": such files are not written in this mode";
    if (!here_.count(lower_path(p)) && !files_.count(lower_path(p)))              // "PROGRA~1" may be the short name of another file
        for (size_t i = p.find('~'); i != std::string::npos; i = p.find('~', i + 1)) if (i + 1 < p.size() && isdigit((unsigned char)p[i + 1])) return "a name with \"~\" and a digit is not accepted";
    return "";
}

ToolReply Work::tool(const std::string& id, const std::string& name, const std::string& arguments, const std::function<bool()>& stop) {
    if (std::none_of(std::begin(kTools), std::end(kTools), [&](const Tool& t) { return name == t.name; }))
        return error("there is no tool named " + tj::utf8_sanitize(name.substr(0, 60)) + ". The web, MCP servers and other tools are not available in this mode.");
    Value a = Value::object();
    std::string err;
    if (arguments.find_first_not_of(" \t\r\n") != std::string::npos && (!tj::parse(arguments, a, err) || !a.is_obj()))
        return error("the arguments are not a valid JSON object" + (err.empty() ? "" : " (" + err + ")") + ". Send the call again.");
    std::unique_lock<std::recursive_mutex> g(mu_);
    if (id != id_ || closed_) return error("this copy belongs to another task, or the task has ended");
    if (name == "finish" && !grant_ && a.str_or("status", "") == "cannot") return t_finish(a);      // said while planning: that is the answer, no plan is needed
    if (const std::string e = grant_error(name); !e.empty()) return error(e == "no permission" ? texts::kNotApproved : e);
    if (name == "list_files") return t_list(a);
    if (name == "search_files") return t_search(a);
    if (name == "read_file") return t_read(a);
    if (name == "replace_text") return t_replace(a);
    if (name == "write_file") return t_write(a);
    if (name == "delete_file") return t_delete(a);
    if (name == "finish") return t_finish(a);
    const bool test = name == "run_tests";
    const std::string command = test ? grant_->test : str(a, {"command", "cmd"});
    g.unlock();                                                // a program may run for minutes
    return t_program(command, test, stop);
}

// ------------------------------------------------------------------------------------------------ reading
std::string Work::listing(const std::string& sub, size_t max_lines) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    const std::string pre = sub.empty() ? "" : lower_path(sub) + "/";
    std::vector<const FileEntry*> v;
    for (auto& [k, f] : here_) if (k.compare(0, pre.size(), pre) == 0) v.push_back(&f);
    auto line = [](const FileEntry& f) { return f.rel + "  (" + std::to_string(f.size) + " bytes)\n"; };
    std::string o;
    if (v.size() <= max_lines) { for (auto* f : v) o += line(*f); return o; }
    std::map<std::string, std::pair<std::string, size_t>> dirs;                   // too many: the folders of this level, with their counts
    std::string here;
    size_t n = 0;
    for (auto* f : v) {
        const size_t e = f->rel.find('/', pre.size());
        if (e != std::string::npos) { auto& d = dirs[lower_path(f->rel.substr(0, e))]; d.first = f->rel.substr(0, e); d.second++; }
        else if (n++ < max_lines) here += line(*f);
    }
    for (auto& [k, d] : dirs) o += d.first + "/  (" + std::to_string(d.second) + " files)\n";
    return o + here + (n > max_lines ? "[" + std::to_string(n - max_lines) + " more files here]\n" : "");
}
ToolReply Work::t_list(const Value& a) {
    std::string rel;
    if (const std::string e = check_rel(str(a, {"path", "folder"}), rel, false); !e.empty()) return error(e);
    const std::string t = listing(rel, 400);
    if (t.empty()) return error(here_.count(lower_path(rel)) ? rel + " is a file: use read_file" : "there are no files in " + rel);
    return outside("file", rel.empty() ? "list of the folder" : "list of " + rel, "", t);
}
ToolReply Work::t_search(const Value& a) {
    std::string rel;
    if (const std::string e = check_rel(str(a, {"path", "folder"}), rel, false); !e.empty()) return error(e);
    const std::string text = str(a, {"text", "query", "pattern"});
    if (text.empty()) return error("the argument text is missing");
    // the folder tool of the chat, on a set of folders that holds only this copy
    tools::Settings s;
    s.folders = {{".", narrow(winpath::plain(dir(L"copy"))), false}};
    Value q = Value::object();
    q.set("query", Value::string(text));
    q.set("path", Value::string(rel.empty() ? "." : "./" + rel));
    q.set("glob", Value::string(str(a, {"files", "glob"})));
    q.set("regex", Value::boolean(a.bool_or("regex", false)));
    q.set("max_results", Value::integer(100));
    const tools::ToolOut o = tools::fs_search(s, q);
    std::string t = replace_all(o.content, "\n./", "\n");
    if (t.compare(0, 2, "./") == 0) t.erase(0, 2);
    if (o.is_error) return error(t);
    t = replace_all(replace_all(t, ": ./", ": "), ", ./", ", ");                  // the names of what was not searched
    if (t == "no match\n") return said("No line holds this text.");
    if (t.compare(0, 9, "no match\n") == 0) t = "No line that was searched holds this text.\n" + t.substr(9);
    return outside("file", "search in " + (rel.empty() ? "the folder" : rel), "", t);
}
ToolReply Work::t_read(const Value& a) {
    std::string rel, data;
    if (const std::string e = check_rel(str(a, {"path", "file"}), rel, false); !e.empty()) return error(e);
    const auto f = here_.find(lower_path(rel));
    if (f == here_.end()) {
        for (auto& l : left_) if (lower_path(l.path) == lower_path(rel)) return error(rel + " exists in the person's folder but was left out of the copy: " + l.why);
        return error(listing(rel, 1).empty() ? "there is no file " + rel : rel + " is a folder: use list_files");
    }
    if (f->second.size > (64u << 20)) return error(rel + " is too large to read (" + std::to_string(f->second.size) + " bytes)");
    if (!read_whole(at(L"copy", f->second.rel), data)) return error(rel + " could not be read");
    const size_t bytes = data.size();
    std::string enc;
    data = tools::text_utf8(std::move(data), enc);
    if (data.substr(0, 8192).find('\0') != std::string::npos) return error(rel + " is not a text file (" + std::to_string(bytes) + " bytes)");
    if (data.compare(0, 3, "\xEF\xBB\xBF") == 0) data.erase(0, 3);
    const std::string t = to_lf(data);
    const std::vector<std::string_view> l = split_lines(t);
    if (l.empty()) return said(rel + " is an empty file.");
    const long long first = std::max<int64_t>(1, a.int_or("first_line", 1)), want = a.int_or("last_line", (int64_t)l.size());
    if (first > (long long)l.size()) return error(rel + " has only " + std::to_string(l.size()) + " lines");
    std::string part;
    long long n = first - 1;
    for (; n < std::min<long long>(want, (long long)l.size()); n++) {
        if (part.size() + l[(size_t)n].size() > 24000 && !part.empty()) break;
        part += l[(size_t)n].size() > 24000 ? std::string(l[(size_t)n].substr(0, tj::utf8_prefix(l[(size_t)n], 20000))) + " [... this line is longer]\n" : std::string(l[(size_t)n]);
    }
    if (n < first) return error("last_line is before first_line");
    const std::string head = rel + ", lines " + std::to_string(first) + " to " + std::to_string(n) + " of " + std::to_string(l.size()) + ":\n";
    return outside("file", rel, head, part, std::string(n < (long long)l.size() && n < want ? "[The file goes on: call read_file with first_line " + std::to_string(n + 1) + ".]\n" : "") +
                   (enc.empty() ? std::string() : "[This file is not UTF-8. It was read as " + enc + ".]\n"));
}

// ------------------------------------------------------------------------------------------------ changing
namespace {
std::string squeeze(std::string_view s) {                      // white space does not count
    std::string o;
    for (char c : s) if (c != ' ' && c != '\t' && c != '\r' && c != '\n') o += c;
    return o;
}
// The lines of text that are closest to old: how many of its lines are the same but for white space. "" = nothing close.
std::string nearest(const std::string& text, const std::string& old, size_t& line) {
    std::vector<std::string_view> l = split_lines(text), w = split_lines(old);
    while (!w.empty() && squeeze(w.front()).empty()) w.erase(w.begin());
    while (!w.empty() && squeeze(w.back()).empty()) w.pop_back();
    if (w.empty() || w.size() > 400 || l.size() > 200000) return "";
    std::vector<std::string> a, b;
    for (auto x : l) a.push_back(squeeze(x));
    for (auto x : w) b.push_back(squeeze(x));
    size_t best = 0, where = 0;
    for (size_t i = 0; i < a.size(); i++) {
        size_t n = 0;
        for (size_t k = 0; k < b.size() && i + k < a.size(); k++) n += (a[i + k] == b[k] && !b[k].empty()) || (b.size() == 1 && b[k].size() > 5 && a[i + k].find(b[k]) != std::string::npos);
        if (n > best) { best = n; where = i; }
    }
    if (best == 0 || (best * 3 < b.size() && best < 3)) return "";
    std::string o;
    for (size_t k = 0; k < std::min(b.size(), (size_t)60) && where + k < l.size(); k++) o += l[where + k];
    line = where + 1;
    return o;
}
} // namespace

ToolReply Work::t_replace(const Value& a) {
    std::string rel, data;
    if (const std::string e = check_rel(str(a, {"path", "file"}), rel, true); !e.empty()) return error(e);
    if (!has_str(a, {"old_text", "old_string", "old_str"}) || !has_str(a, {"new_text", "new_string", "new_str"})) return error("replace_text needs path, old_text and new_text");
    const auto f = here_.find(lower_path(rel));
    if (f == here_.end()) return error("there is no file " + rel + ". Use write_file for a new file.");
    rel = f->second.rel;
    std::string old = to_lf(str(a, {"old_text", "old_string", "old_str"})), neu = to_lf(str(a, {"new_text", "new_string", "new_str"}));
    if (old.empty()) return error("old_text is empty. To write a whole file use write_file with overwrite.");
    if (old == neu) return error("old_text and new_text are the same.");
    if (!read_whole(at(L"copy", rel), data)) return error(rel + " could not be read");
    if (data.substr(0, 8192).find('\0') != std::string::npos) return error(rel + " is not a text file");
    if (!valid_utf8(data) && !(ascii(old) && ascii(neu))) return error(rel + " is not UTF-8: only passages without accents or special characters can be replaced in it");
    const auto ends = [&](char c) { return std::count(data.begin(), data.end(), c); };
    std::vector<size_t> at_;
    if (old.find('\n') != std::string::npos && data.find("\r\n") != std::string::npos && ends('\n') != ends('\r')) {
        // both kinds of line ends: they do not count in the search, and the new lines end as the first line of the passage does
        const std::string t = to_lf(data);
        size_t k = 0, n = 0, len = 0;                          // t[k] is data[n]
        const auto to = [&](size_t i) { for (; k < i; k++) n += data[n] == '\r' && n + 1 < data.size() && data[n + 1] == '\n' ? 2 : 1; return n; };
        for (size_t i = t.find(old); i != std::string::npos; i = t.find(old, i + 1)) {
            at_.push_back(to(i));
            if (at_.size() == 1) { size_t k0 = k, n0 = n; len = to(i + old.size()) - at_[0]; k = k0; n = n0; }
        }
        if (at_.size() == 1) {
            const std::string was = data.substr(at_[0], len);
            const size_t e = was.find('\n');
            if (e > 0 && was[e - 1] == '\r') neu = replace_all(neu, "\n", "\r\n");
            old = was;
        }
    } else {
        if (uses_crlf(data)) { old = replace_all(old, "\n", "\r\n"); neu = replace_all(neu, "\n", "\r\n"); }
        for (size_t i = data.find(old); i != std::string::npos; i = data.find(old, i + 1)) at_.push_back(i);
    }
    auto line_of = [&](size_t i) { return 1 + std::count(data.begin(), data.begin() + (long long)i, '\n'); };
    if (at_.empty()) {
        std::string m = "old_text does not occur in " + rel + ". ";
        if (neu.size() > 8 && data.find(neu) != std::string::npos) return error(m + "new_text is there already, at line " + std::to_string(line_of(data.find(neu))) + ": perhaps this change was made before.");
        size_t line = 0;
        const std::string close = nearest(to_lf(data), to_lf(old), line);
        if (close.empty()) return error(m + "Read the file again and copy the passage exactly.");
        ToolReply r = outside("file", rel, "Error: " + m + "The closest passage begins at line " + std::to_string(line) + ". Copy it exactly, spaces too:\n", close);
        r.is_error = true;
        return r;
    }
    if (at_.size() > 1) {
        std::string lines;
        for (size_t k = 0; k < at_.size() && k < 12; k++) lines += (k ? ", " : "") + std::to_string(line_of(at_[k]));
        return error("old_text occurs " + std::to_string(at_.size()) + " times in " + rel + " (lines " + lines + (at_.size() > 12 ? ", ..." : "") + "). Add lines around it so that it is unique.");
    }
    const long long first = line_of(at_[0]);
    data.replace(at_[0], old.size(), neu);
    if (const std::string e = put(rel, &data, "tool"); !e.empty()) return error(e + ".");
    return said("Replaced in " + rel + ", from line " + std::to_string(first) + " on. The file has " + std::to_string(split_lines(data).size()) + " lines now.");
}
ToolReply Work::t_write(const Value& a) {
    std::string rel, was;
    if (const std::string e = check_rel(str(a, {"path", "file"}), rel, true); !e.empty()) return error(e);
    if (!has_str(a, {"content", "text"})) return error("write_file needs path and content");
    std::string data = str(a, {"content", "text"});
    const auto f = here_.find(lower_path(rel));
    const bool exists = f != here_.end();
    if (exists && !a.bool_or("overwrite", false)) return error(rel + " exists already. Use replace_text, or give overwrite true to replace the whole file.");
    if (exists) {                                              // its line ends and its first bytes are kept
        rel = f->second.rel;
        if (f->second.size < (64u << 20) && read_whole(at(L"copy", rel), was)) {
            if (uses_crlf(was)) data = replace_all(to_lf(data), "\n", "\r\n");
            if (was.compare(0, 3, "\xEF\xBB\xBF") == 0 && data.compare(0, 3, "\xEF\xBB\xBF") != 0) data.insert(0, "\xEF\xBB\xBF");
        }
    } else {
        if (!listing(rel, 1).empty()) return error(rel + " is a folder");
        for (auto& l : left_)
            if (const std::string p = lower_path(l.path), r = lower_path(rel); p == r || (l.dir && r.compare(0, p.size() + 1, p + "/") == 0))
                return error(l.path + " exists in the person's folder but was left out of the copy (" + l.why + "): choose another name");
    }
    if (const std::string e = put(rel, &data, "tool"); !e.empty()) return error(e + ".");
    return said((exists ? "Replaced: " : "Written: ") + rel + ", " + std::to_string(split_lines(data).size()) + " lines.");
}
ToolReply Work::t_delete(const Value& a) {
    std::string rel;
    if (const std::string e = check_rel(str(a, {"path", "file"}), rel, true); !e.empty()) return error(e);
    const auto f = here_.find(lower_path(rel));
    if (f == here_.end()) return error(listing(rel, 1).empty() ? "there is no file " + rel : rel + " is a folder: delete its files one by one");
    rel = f->second.rel;
    if (const std::string e = put(rel, nullptr, "tool"); !e.empty()) return error(e + ".");
    return said("Deleted: " + rel + ".");
}
ToolReply Work::t_finish(const Value& a) {
    const std::string s = a.str_or("status", "");
    if (s != "done" && s != "cannot") return error("status must be done or cannot");
    ToolReply r = said("The work is over. The person reviews the changes now.");
    r.finished = true;
    return r;
}

// ------------------------------------------------------------------------------------------------ programs
std::vector<std::wstring> python_folders() {
    static const std::vector<std::wstring> v = [] {
        std::vector<std::wstring> o;
        auto add = [&](std::wstring d) {
            while (!d.empty() && d.back() == L'\\') d.pop_back();
            if (d.empty() || !file_there(d) || tools::personal_folder(d)) return false;
            o.push_back(d);
            return true;
        };
        std::wstring p = widen(tools::find_python());
        if (p.empty()) return o;
        p = backslashed(narrow(p));
        std::wstring d = p.substr(0, p.find_last_of(L'\\')), up = d.substr(0, d.find_last_of(L'\\'));
        std::string cfg;
        if (read_whole(up + L"\\pyvenv.cfg", cfg, 1 << 16)) {                     // a virtual environment: the real Python is elsewhere
            std::string home;
            for (std::string_view l : split_lines(cfg)) if (l.compare(0, 4, "home") == 0) if (const size_t e = l.find('='); e != std::string_view::npos) home = std::string(l.substr(e + 1));
            while (!home.empty() && isspace((unsigned char)home.back())) home.pop_back();
            while (!home.empty() && isspace((unsigned char)home.front())) home.erase(0, 1);
            if (!add(d) || !add(up) || !add(backslashed(home))) o.clear();
            return o;
        }
        add(d);
        return o;
    }();
    return v;
}
std::wstring readable_path() {
    static const std::wstring v = [] {
        std::wstring o, path(32768, L'\0');
        path.resize(GetEnvironmentVariableW(L"PATH", path.data(), (DWORD)path.size()));
        wchar_t win[MAX_PATH] = {};
        GetSystemWindowsDirectoryW(win, MAX_PATH);
        for (size_t a = 0; a < path.size();) {
            const size_t e = std::min(path.find(L';', a), path.size());
            const std::wstring d = path.substr(a, e - a);
            a = e + 1;
            if (d.size() < 4 || d.find_first_of(L"%\"^&|<>!") != std::wstring::npos || !tools::readable_by_app_packages(d) || winpath::within(d, win) || !file_there(d)) continue;
            if (o.size() + d.size() < 4000 && (";" + narrow(o) + ";").find(";" + narrow(d) + ";") == std::string::npos) o += (o.empty() ? L"" : L";") + d;
        }
        return o;
    }();
    return v;
}
// see batch_file(): takes a script of several lines out of the command
static std::string script_inside(std::string& c) {
    const size_t nl = c.find('\n');
    if (nl == std::string::npos) return "";
    if (const size_t p = c.rfind("<<", nl); p != std::string::npos) {               // command <<'X' ... X
        size_t a = p + 2;
        while (a < nl && strchr("- '\"", c[a])) a++;
        size_t e = a;
        while (e < nl && (isalnum((unsigned char)c[e]) || c[e] == '_')) e++;
        const std::string end = "\n" + c.substr(a, e - a);
        size_t z = c.find(end, nl);
        while (z != std::string::npos && z + end.size() < c.size() && c[z + end.size()] != '\n') z = c.find(end, z + 1);
        if (e == a || z == std::string::npos) return "";
        while (e < nl && strchr("'\"", c[e])) e++;
        const std::string body = z > nl ? c.substr(nl + 1, z - nl) : "\n";
        c = c.substr(0, p) + "< ..\\in.txt" + c.substr(e, nl - e) + c.substr(z + end.size());
        return body;
    }
    std::string l = c.substr(0, nl);
    for (char& x : l) x = (char)tolower((unsigned char)x);
    const size_t o = l.find(" -c \""), z = c.rfind('"');
    if (l.compare(0, 2, "py") != 0 || o == std::string::npos || z < nl || c.find('\n', z) != std::string::npos) return "";
    const std::string body = replace_all(c.substr(o + 5, z - o - 5), "\\\"", "\"") + "\n";
    c = c.substr(0, o) + " -" + c.substr(z + 1) + " < ..\\in.txt";
    return body;
}
// Would cmd run a batch file for this word? The first match counts, as for cmd: the folder, then the PATH, each with PATHEXT.
static bool runs_batch(std::string w, const std::wstring& folder, const std::wstring& more_path) {
    for (char& c : w) c = c == '/' ? '\\' : (char)tolower((unsigned char)c);
    auto ends = [&](const char* x) { return w.size() > 4 && w.compare(w.size() - 4, 4, x) == 0; };
    if (ends(".cmd") || ends(".bat")) return true;
    if (w.empty() || folder.empty() || w.find_first_of(":*?") != std::string::npos || !valid_utf8(w)) return false;
    static const char* const inside[] = {"assoc", "break", "call", "cd", "chdir", "cls", "color", "copy", "date", "del", "dir", "echo", "endlocal", "erase", "exit", "for", "ftype", "goto", "if", "md", "mkdir", "mklink", "move",
                                         "path", "pause", "popd", "prompt", "pushd", "rd", "rem", "ren", "rename", "rmdir", "set", "setlocal", "shift", "start", "time", "title", "type", "ver", "verify", "vol"};
    if (std::any_of(std::begin(inside), std::end(inside), [&](const char* x) { return w == x; })) return false;
    std::vector<std::wstring> dirs = {folder};
    const bool name = w.find('\\') == std::string::npos;
    while (w.compare(0, 2, ".\\") == 0) w.erase(0, 2);
    if (name) {
        wchar_t sys[MAX_PATH] = {};
        GetSystemDirectoryW(sys, MAX_PATH);
        dirs.push_back(sys);
        for (size_t a = 0; a < more_path.size();) { const size_t e = std::min(more_path.find(L';', a), more_path.size()); if (e > a) dirs.push_back(more_path.substr(a, e - a)); a = e + 1; }
    }
    for (const std::wstring& d : dirs) {
        const std::wstring p = d + L"\\" + widen(w);
        if (w.find('.', w.rfind('\\') + 1) != std::string::npos && file_there(p)) return false;          // "tool.exe", "x.py"
        for (const wchar_t* x : {L".com", L".exe", L".bat", L".cmd"}) if (file_there(p + x)) return x[1] == L'b' || x[2] == L'm';
    }
    return false;
}
// One line for a batch file. Without "call" a batch file does not come back to the next line; "call" reads each % once more.
static std::string batch_line(std::string_view x, const std::function<bool(const std::string&)>& batch) {
    std::string o;
    bool quoted = false, start = true, called = false;
    for (size_t i = 0; i < x.size(); i++) {
        const char c = x[i];
        if (start && !strchr(" \t@(", c)) {
            start = false;
            std::string w;
            bool q = false;
            for (size_t k = i; k < x.size() && (q || !strchr(" \t&|<>()", x[k])); k++) { if (x[k] == '"') q = !q; else w += x[k]; }
            if ((called = batch && batch(w))) o += "call ";
        }
        if (c == '"') quoted = !quoted;
        if (c == '%') o += called ? "%%%%" : "%%";
        else o += c;
        if (c == '^' && !quoted && i + 1 < x.size() && x[i + 1] != '%') o += x[++i];
        else if (!quoted && (c == '|' || (c == '&' && !(i && (x[i - 1] == '>' || x[i - 1] == '<'))))) { start = true; called = false; }       // not the & of 2>&1
    }
    return o;
}
// where the script of "powershell -Command "..." 2>&1" ends for cmd: the next | & < > or line end outside quotes, a digit before < or > with it
static size_t cmd_part(const std::string& s, size_t i) {
    bool q = false;
    for (; i < s.size(); i++) {
        if (s[i] == '"') q = !q;
        else if (!q && strchr("|&<>\n", s[i])) return (s[i] == '<' || s[i] == '>') && i >= 2 && isdigit((unsigned char)s[i - 1]) && strchr(" \"", s[i - 2]) ? i - 1 : i;
    }
    return i;
}
std::string batch_file(const std::string& command, const std::wstring& more_path, std::string& ps1, std::string& input, const std::wstring& folder) {
    std::string c = to_lf(command), rest;                      // rest: what stands behind a PowerShell script, for cmd
    input = script_inside(c);
    std::string l = c;
    for (char& x : l) x = (char)tolower((unsigned char)x);
    size_t n = 0;
    for (const char* p : {"powershell.exe", "powershell", "pwsh.exe", "pwsh"}) if (l.compare(0, strlen(p), p) == 0 && (l.size() == strlen(p) || l[strlen(p)] == ' ')) { n = strlen(p); break; }
    if (n) {
        std::string what = c.substr(std::min(n + 1, c.size()));
        bool file = false;
        size_t first = std::string::npos;                     // the first of these options: what follows it is the script
        for (const char* k : {"-file ", "-f ", "-command ", "-c "}) {
            const size_t at = (" " + l).find(std::string(" ") + k);
            if (at >= first) continue;
            first = at;
            what = c.substr(at + strlen(k));
            file = k[1] == 'f';
        }
        while (!what.empty() && what.front() == ' ') what.erase(0, 1);
        if (!file && what.size() > 1 && what.front() == '"') {
            size_t e = 1;                                      // the quote that ends the script: not \"
            while (e < what.size() && what[e] != '"') e += what[e] == '\\' && e + 1 < what.size() ? 2 : 1;
            const size_t next = what.find_first_not_of(' ', std::min(e + 1, what.size()));
            if (next != std::string::npos && cmd_part(what, e + 1) == next) { rest = what.substr(e + 1); what.erase(e + 1); }
        } else if (!file) {                                    // && and || mean nothing to Windows PowerShell; the rest may be its own pipe
            size_t e = what.find('\n') == std::string::npos ? cmd_part(what, 0) : what.size();
            while (e < what.size() && !(e + 1 < what.size() && what[e] == what[e + 1] && (what[e] == '&' || what[e] == '|'))) e = cmd_part(what, e + 1);
            rest = what.substr(e);
            what.erase(e);
        } else {
            const size_t e = cmd_part(what, 0);
            rest = what.substr(e);
            what.erase(e);
            while (!what.empty() && what.back() == ' ') what.pop_back();
        }
        const bool whole = what.size() > 1 && what.front() == '"' && what.back() == '"' && (!file || std::count(what.begin(), what.end(), '"') == 2);
        if (whole && !file) what = replace_all(what.substr(1, what.size() - 2), "\\\"", "\"");
        if (file) what = "& " + std::string(what.empty() || what[0] == '.' || what[0] == '"' ? "" : ".\\") + what;
        c = "powershell -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File ..\\run.ps1" + std::string(rest.empty() || rest[0] == ' ' || rest[0] == '\n' ? "" : " ") + rest;
        // the lines after it are ordinary ones
        if (const size_t k = c.find('\n'); k != std::string::npos) c.insert(k + 1, "set \"NoDefaultCurrentDirectoryInExePath=\"\n");
        ps1 = "\xEF\xBB\xBF$env:NoDefaultCurrentDirectoryInExePath=$null;$ProgressPreference='SilentlyContinue';[Console]::OutputEncoding=[Text.Encoding]::UTF8;[void](New-PSDrive -Name copy -PSProvider FileSystem -Root "
              "([IO.Directory]::GetCurrentDirectory()) -Scope Global);Set-Location copy:;\r\n" + what + ";if($null -ne $LASTEXITCODE){exit $LASTEXITCODE};if(-not $?){exit 1}\r\n";
    }
    std::string all;
    const bool several = c.find('\n') != std::string::npos;
    for (std::string_view x : split_lines(c)) {
        while (!x.empty() && isspace((unsigned char)x.back())) x.remove_suffix(1);
        all += (all.empty() ? "" : "\r\n") + batch_line(x, several ? [&](const std::string& w) { return runs_batch(w, folder, more_path); } : std::function<bool(const std::string&)>());
    }
    c = all;
    // cmd looks in the current folder first: a "chcp.cmd" or "powershell.cmd" of the copy would run in place of everything below. Not for the
    // words of the command itself, which mean what they mean in the folder of the person. (A full path does not work in the sandbox.)
    std::string o = "@echo off\r\nset \"NoDefaultCurrentDirectoryInExePath=1\"\r\nchcp 65001 >nul\r\n" + std::string(n ? "" : "set \"NoDefaultCurrentDirectoryInExePath=\"\r\n") + "set \"PYTHONUTF8=1\"\r\n";
    if (!more_path.empty()) o += "set \"PATH=%PATH%;" + narrow(more_path) + "\"\r\n";
    return o + c + "\r\nexit /b %errorlevel%\r\n";
}
std::string cut_middle(const std::string& s, size_t head, size_t tail) {
    const size_t n = tj::utf8_length(s);
    if (n <= head + tail + 200) return s;
    const size_t a = tj::utf8_prefix(s, head), b = tj::utf8_prefix(s, n - tail);
    return s.substr(0, a) + "\n[... " + std::to_string(n - head - tail) + " characters left out ...]\n" + s.substr(b);
}

// Takes a path out of the output of a program, also when PowerShell broke the line inside it.
static std::string drop_path(const std::string& t, const std::string& path, const char* by) {
    auto low = [](char c) { return tolower((unsigned char)c); };
    std::string o;
    for (size_t i = 0; i < t.size();) {
        size_t j = i, k = 0;
        while (j < t.size() && k < path.size() && (low(t[j]) == low(path[k]) || (k && t[j] == '\n'))) k += t[j++] != '\n';
        if (k == path.size()) { o += by; i = j; } else o += t[i++];
    }
    return o;
}
Work::RunOut Work::run(const std::string& command, const Limits& l, bool back, const std::function<bool()>& stop) {
    RunOut o;
    tools::sandbox_cleanup_once();
    const std::string cid = tools::random_id("ag-");
    const std::wstring base = agent_folder() + L"\\run", d = base + L"\\" + widen(cid);
    std::string why;
    // opening the folder of Python to the program takes seconds when many packages are installed: only when it can matter
    bool python = lower_path(command).find("py") != std::string::npos;
    {
        std::lock_guard<std::recursive_mutex> g(mu_);
        for (auto& [k, f] : here_) python |= k.size() > 3 && k.compare(k.size() - 3, 3, ".py") == 0;
        if (!make_folders(d + L"\\work")) why = "the folder of the run could not be made";
        for (auto& [k, f] : here_) {
            const std::wstring to = d + L"\\work\\" + backslashed(f.rel);
            if (!why.empty()) break;
            if (!make_folders(to.substr(0, to.find_last_of(L'\\'))) || !CopyFileW(at(L"copy", f.rel).c_str(), to.c_str(), TRUE)) why = "the copy for the run could not be made (is the drive full?)";
        }
    }
    std::string ps1, input;
    if (why.empty() && (!write_whole(d + L"\\run.cmd", batch_file(command, readable_path(), ps1, input, d + L"\\work")) || (!ps1.empty() && !write_whole(d + L"\\run.ps1", ps1)) ||
                        (!input.empty() && !write_whole(d + L"\\in.txt", input)))) why = "the folder of the run could not be written";
    if (!why.empty()) { delete_tree(d); o.text = why; return o; }
    wchar_t sys[MAX_PATH] = {};
    GetSystemDirectoryW(sys, MAX_PATH);
    sandbox::Request q;
    q.level = 1;                                               // no network; writes only in the folder of the run
    q.program = std::wstring(sys) + L"\\cmd.exe";
    q.args = {L"/d", L"/c", L"..\\run.cmd"};
    if (python) for (const std::wstring& p : python_folders()) {
        q.path_add.push_back(p);
        if (!tools::readable_by_app_packages(p)) { q.grants.push_back(p); q.allow_roots.push_back(p); }
    }
    q.path_add.erase(std::remove_if(q.path_add.begin(), q.path_add.end(), [](const std::wstring& p) { return tools::readable_by_app_packages(p); }), q.path_add.end());
    q.deny_roots = tools::sandbox_deny_roots();
    q.scratch_base = winpath::plain(base);
    q.scratch_ready = true;
    q.cwd = L"work";
    q.keep_scratch = back;
    q.call_id = widen(cid);
    q.log_file = widen(tools::data_dir() + "\\tools\\sandbox.jsonl");
    q.mem_mb = (unsigned)l.run_memory_mb;
    q.wall_s = (unsigned)l.run_seconds;
    q.cpu_s = (unsigned)l.run_seconds * 4;
    q.procs = (unsigned)l.run_processes;
    q.disk_mb = (unsigned)l.run_disk_mb;
    q.fallback = "no";                                         // the isolation of Windows, or nothing runs
    q.stop = stop;
    tools::make_dirs(tools::data_dir() + "\\tools");
    const ULONGLONG t0 = GetTickCount64();
    sandbox::Result r = sandbox::run(q);
    o.ms = (long long)(GetTickCount64() - t0);
    if (r.stopped) {
        sandbox::cleanup_stale(L"", L"");                      // the broker was ended: its programs ended with it, the access is removed here
        delete_tree(d);
        o.stopped = true;
        return o;
    }
    if (!r.ran) {
        delete_tree(d);
        o.text = "the sandbox refused to run the program (" + r.refused + ")";
        for (auto& [p, w] : r.denied) o.text += "; " + w;
        return o;
    }
    o.ran = true;
    o.exit_code = r.exit_code;
    auto hit = [&](const char* w) { return std::find(r.limits_hit.begin(), r.limits_hit.end(), w) != r.limits_hit.end(); };
    if (hit("wall_time") || hit("cpu_time")) o.limit = "stopped after " + std::to_string(l.run_seconds) + " seconds";
    else if (hit("disk")) o.limit = "stopped: it wrote more than " + std::to_string(l.run_disk_mb) + " MB";
    else if (r.exit_reason == "memory") o.limit = "stopped: it used more than " + std::to_string(l.run_memory_mb) + " MB of memory";
    std::string t = to_lf(r.out);
    if (!t.empty() && t.back() != '\n' && !r.err.empty()) t += "\n";
    t += to_lf(r.err);
    if (r.out_truncated || r.err_truncated) t += "\n[the output was longer than 1 MB]\n";
    // the folder of the run says nothing to the model: paths become relative
    const std::string w = narrow(winpath::plain(d)) + "\\work";
    t = replace_nocase(t, replace_all(w, "\\", "\\\\") + "\\\\", "");
    for (const std::string& x : {w, slashed(d) + "/work"}) { t = replace_nocase(t, x + x[2], ""); t = replace_nocase(t, x, "."); }
    t = drop_path(drop_path(t, w, "."), narrow(winpath::plain(d)), "..");
    o.text = t;
    if (back && o.limit.empty()) o.back = take_back(d + L"\\work");
    delete_tree(d);
    return o;
}

// What a command changed in its throwaway copy goes into the work copy: regular files only, within the limits.
std::string Work::take_back(const std::wstring& tree) {
    std::lock_guard<std::recursive_mutex> g(mu_);
    const Scan s = scan_folder(tree, include_, {(size_t)limits_.files, (unsigned long long)limits_.mb << 20}, false);
    if (!s.stopped.empty()) return "[Nothing it wrote was kept: the copy may hold at most " + std::to_string(limits_.files) + " files and " + std::to_string(limits_.mb) + " MB.]\n";
    std::vector<std::string> done, lost;
    batch_ = true;
    for (const FileEntry& f : s.files) {
        std::string rel, data;
        HANDLE h = CreateFileW((tree + L"\\" + backslashed(f.rel)).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | winpath::kAnonymous, nullptr);
        BY_HANDLE_FILE_INFORMATION bi{};
        const bool ok = h != INVALID_HANDLE_VALUE && GetFileInformationByHandle(h, &bi) && !(bi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
                        read_handle(h, data, (unsigned long long)limits_.mb << 20);
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        const std::string key = lower_path(f.rel);
        if (const auto k = here_.find(key); k != here_.end())
            if (const std::string n = f.rel.substr(f.rel.rfind('/') + 1), o = k->second.rel.substr(k->second.rel.rfind('/') + 1); n != o) lost.push_back(f.rel + " (its name stays " + o + ": only upper and lower case differ)");
        if (ok && here_.count(key) && sha(data) == now_hash(key)) continue;
        std::string e = ok && bi.nNumberOfLinks == 1 ? check_rel(f.rel, rel, true) : "a link";
        if (e.empty()) e = put(rel, &data, "program");
        if (e.empty()) done.push_back((here_.count(key) && files_.count(key) ? "changed " : "new ") + f.rel);
        else lost.push_back(f.rel);
    }
    // what is no longer there was deleted. No link is followed on the way: behind one, the answer would tell what exists elsewhere
    std::map<std::string, bool> folders;                       // of the tree; true = a plain folder
    std::function<bool(const std::string&, bool&)> plain_folder = [&](const std::string& d, bool& link) {
        if (const auto x = folders.find(d); x != folders.end()) return x->second;
        const size_t up = d.rfind('/');
        if (up != std::string::npos && !plain_folder(d.substr(0, up), link)) return link ? false : folders[d] = false;
        const DWORD at_ = GetFileAttributesW((tree + L"\\" + backslashed(d)).c_str());
        if (at_ != INVALID_FILE_ATTRIBUTES && (at_ & FILE_ATTRIBUTE_REPARSE_POINT)) { link = true; return false; }          // not noted in folders: asked again
        return folders[d] = at_ != INVALID_FILE_ATTRIBUTES;
    };
    std::vector<std::string> gone;
    for (auto& [k, f] : here_) {
        const size_t e = f.rel.rfind('/');
        bool link = false;
        if (e != std::string::npos && !plain_folder(f.rel.substr(0, e), link)) { if (!link) gone.push_back(f.rel); }
        else if (!file_there(tree + L"\\" + backslashed(f.rel))) gone.push_back(f.rel);
    }
    for (auto& r : gone) if (put(r, nullptr, "program").empty()) done.push_back("deleted " + r);
    for (auto& l : s.left) {
        if (l.why == "made by a tool") continue;               // __pycache__ and other caches: nobody misses them
        const std::string key = lower_path(l.path);
        const auto k = here_.lower_bound(key);                 // what the copy holds there already, from write_file: said only when it changed
        std::string data;
        if (!l.dir && k != here_.end() && k->first == key && read_whole(tree + L"\\" + backslashed(l.path), data, (unsigned long long)limits_.mb << 20) && sha(data) == now_hash(key)) continue;
        if (l.dir && k != here_.end() && k->first.compare(0, key.size() + 1, key + "/") == 0) {
            const Scan in = scan_folder(tree + L"\\" + backslashed(l.path), {"*"}, {(size_t)limits_.files, (unsigned long long)limits_.mb << 20}, false);
            if (std::all_of(in.files.begin(), in.files.end(), [&](const FileEntry& f) {
                    const auto h = here_.find(lower_path(l.path + "/" + f.rel));
                    return h != here_.end() && h->second.size == f.size;
                })) continue;
        }
        lost.push_back(l.path + (l.dir ? "/ (" : " (") + l.why + ")");
    }
    batch_ = false;
    save();
    auto some = [](const std::vector<std::string>& v) {
        std::string o;
        for (size_t k = 0; k < v.size() && k < 20; k++) o += (k ? ", " : "") + tj::utf8_sanitize(v[k]);
        return o + (v.size() > 20 ? " and " + std::to_string(v.size() - 20) + " more" : "");
    };
    return (done.empty() ? "" : "[In the copy now: " + some(done) + "]\n") + (lost.empty() ? "" : "[Not kept, so the next command does not see it: " + some(lost) + "]\n");
}

ToolReply Work::t_program(const std::string& command0, bool test, const std::function<bool()>& stop) {
    std::string command = command0;
    while (!command.empty() && isspace((unsigned char)command.back())) command.pop_back();
    while (!command.empty() && isspace((unsigned char)command.front())) command.erase(0, 1);
    if (command.empty()) return error(test ? "the person gave no test command. Check your work with run_command or by reading the files." : "the argument command is missing");
    if (command.find('\0') != std::string::npos) return error("the command holds a character that is not allowed");
    if (command.size() > 6000) return error("the command is too long. Write a script file with write_file and run it.");
    if (!valid_utf8(command)) return error("the command is not valid text");
    Limits l;
    {
        std::lock_guard<std::recursive_mutex> g(mu_);
        if (!grant_) return error("no permission");
        l = grant_->limits;
    }
    const RunOut o = run(command, l, !test, stop);
    ToolReply r;
    if (o.stopped) { r.stopped = true; return r; }
    if (!o.ran) return error(o.text + ".");
    if (test) {
        std::lock_guard<std::recursive_mutex> g(mu_);
        last_test_ = Value::object();
        last_test_.set("exit_code", Value::integer(o.exit_code));
        last_test_.set("ok", Value::boolean(o.exit_code == 0 && o.limit.empty()));
        last_test_.set("ms", Value::integer(o.ms));
        last_test_.set("at", Value::number(now_s()));
        last_test_.set("after_last_change", Value::boolean(true));
        save();
    }
    const std::string tail = (o.limit.empty() ? "" : "[" + o.limit + (test ? "" : "; nothing it wrote was kept") + "]\n") + "[exit code " + std::to_string(o.exit_code) + "]\n";
    std::string text = cut_middle(o.text, 3000, 9000);
    if (text.find_first_not_of(" \r\n\t") == std::string::npos) text.clear();
    if (!text.empty() && text.back() != '\n') text += "\n";
    text += o.back;                                            // with names that the program chose
    if (text.empty()) r = said("The program wrote nothing.\n" + tail);
    else r = outside("program", test ? "output of the test command" : "output of the command", "", text, tail);
    r.is_error = o.exit_code != 0 || !o.limit.empty();
    return r;
}

} // namespace nc::agent
