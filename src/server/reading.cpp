// reading.cpp - see reading.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "reading.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <set>

#include "../tools/settings.h"      // widen, atomic_write_file, make_dirs, random_id
#include "../tools/tjson.h"
#include "hooks.h"
#include "store.h"

namespace nc::reading {
namespace {

constexpr size_t kMaxBook = (size_t)16 << 20, kPart = (size_t)16 << 10;

struct Line { size_t start = 0; std::string_view text; bool blank_before = true, blank_after = true; };

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}
// lower case for ASCII and the accented capitals of Latin-1 (UTF-8 C3 80 .. C3 9E)
std::string lower(std::string_view s) {
    std::string r(s);
    for (size_t i = 0; i < r.size(); i++) {
        const unsigned char c = (unsigned char)r[i];
        if (c >= 'A' && c <= 'Z') r[i] = (char)(c + 32);
        else if (c == 0xC3 && i + 1 < r.size() && (unsigned char)r[i + 1] >= 0x80 && (unsigned char)r[i + 1] <= 0x9E) { r[i + 1] = (char)((unsigned char)r[i + 1] + 0x20); i++; }
    }
    return r;
}
std::vector<std::string> words_of(std::string_view s) {
    std::vector<std::string> w;
    std::string cur;
    for (char c : lower(s)) {
        const bool sep = c == ' ' || c == '\t' || c == '.' || c == ':' || c == ',' || c == '-' || c == '(' || c == ')' || c == '*' || c == '_' || c == '"';
        if (!sep) cur += c;
        else if (!cur.empty()) { w.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) w.push_back(cur);
    return w;
}
int roman(const std::string& s) {
    int v = 0, last = 1000;
    for (char c : s) {
        const int d = c == 'i' ? 1 : c == 'v' ? 5 : c == 'x' ? 10 : c == 'l' ? 50 : c == 'c' ? 100 : 0;
        if (!d) return 0;
        v += d > last ? d - 2 * last : d;
        last = d;
    }
    return s.size() <= 9 ? v : 0;
}
int number(const std::string& s) {      // 12, xii, twelve, douze, première; 0 = not a number
    if (s.empty()) return 0;
    if (std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; })) return s.size() <= 4 ? atoi(s.c_str()) : 0;
    if (const int r = roman(s)) return r;
    static const char* const en[] = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
                                     "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"};
    static const char* const fr[] = {"un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze",
                                     "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf", "vingt"};
    static const char* const ord[] = {"first", "second", "third", "fourth", "fifth", "sixth", "seventh"};
    static const char* const ofr[] = {"premier", "deuxi\xC3\xA8me", "troisi\xC3\xA8me", "quatri\xC3\xA8me", "cinqui\xC3\xA8me", "sixi\xC3\xA8me", "septi\xC3\xA8me"};
    for (int i = 0; i < 20; i++) if (s == en[i] || s == fr[i]) return i + 1;
    for (int i = 0; i < 7; i++) if (s == ord[i] || s == ofr[i]) return i + 1;
    if (s == "une" || s == "premi\xC3\xA8re") return 1;
    if (s == "seconde") return 2;
    if (s.compare(0, 6, "twenty") == 0 || s.compare(0, 6, "thirty") == 0 || s.compare(0, 5, "vingt") == 0 || s.compare(0, 6, "trente") == 0) return 21;
    return 0;
}
int markdown_level(std::string_view t) {
    size_t n = 0;
    while (n < t.size() && t[n] == '#') n++;
    return n >= 1 && n <= 3 && n + 1 < t.size() && t[n] == ' ' ? (int)n : 0;
}
// "Chapter 3", "CHAPITRE III. Le vent", "Prologue"
bool keyword_line(std::string_view t) {
    if (t.empty() || t.size() > 100 || t.back() == ',' || t.back() == ';') return false;
    static const std::set<std::string> numbered = {"chapter", "chapitre", "part", "partie", "book", "livre", "act", "acte", "canto", "chant", "volume", "tome", "letter",
                                                   "lettre", "lesson", "le\xC3\xA7on", "unit", "module", "section"};
    static const std::set<std::string> alone = {"prologue", "epilogue", "\xC3\xA9pilogue", "introduction", "preface", "pr\xC3\xA9" "face", "foreword",
                                                "avant-propos", "afterword", "postface", "conclusion", "appendix", "annexe", "interlude"};
    const std::vector<std::string> w = words_of(t);
    if (w.empty()) return false;
    if (numbered.count(w[0])) return w.size() >= 2 && number(w[1]) > 0;
    if (w.size() >= 2 && (w[1] == "partie" || w[1] == "part") && number(w[0]) > 0) return true;       // "Première partie"
    return (alone.count(w[0]) || (w[0] == "avant" && w.size() > 1 && w[1] == "propos")) && w.size() <= 6;
}
int number_line(std::string_view t) {     // "XII", "12.", "(3)"
    if (t.empty() || t.size() > 9) return 0;
    const std::vector<std::string> w = words_of(t);
    if (w.size() != 1) return 0;
    for (char c : w[0]) if (!((c >= '0' && c <= '9') || strchr("ivxlc", c))) return 0;
    return number(w[0]);
}

} // namespace

std::vector<Chapter> find_chapters(std::string_view t, bool& found) {
    std::vector<Line> ls;
    bool blank = true, fence = false;
    for (size_t p = 0; p < t.size();) {
        size_t e = std::min(t.find('\n', p), t.size());
        const std::string_view x = trim(t.substr(p, e - p));
        if (x.substr(0, 3) == "```") fence = !fence;
        if (x.empty()) { if (!ls.empty()) ls.back().blank_after = true; }
        else if (!fence) { if (!ls.empty() && !blank) ls.back().blank_after = false; ls.push_back({p, x, blank, true}); }
        blank = x.empty();
        p = e + 1;
    }
    struct Cand { size_t line; std::string key; };
    std::vector<Cand> c;
    // Markdown headings: every level down to the deepest whose sections are still long
    size_t n[4] = {0, 0, 0, 0};
    for (const Line& l : ls) n[markdown_level(l.text)]++;
    int lv = n[1] >= 2 ? 1 : n[1] + n[2] >= 2 ? 2 : n[1] + n[2] + n[3] >= 2 ? 3 : 0;
    for (int k = lv + 1; lv && k <= 3; k++) { size_t m = 0; for (int q = 1; q <= k; q++) m += n[q]; if (n[k] && t.size() / m >= 3000) lv = k; }
    const bool md = lv > 0;
    for (size_t i = 0; i < ls.size(); i++) {
        if (md) {
            const int k = markdown_level(ls[i].text);
            if (k && k <= lv) c.push_back({i, lower(ls[i].text)});
        } else if (keyword_line(ls[i].text) && (ls[i].blank_before || keyword_line(ls[i - 1].text))) {
            const std::vector<std::string> w = words_of(ls[i].text);
            const int num = w.size() > 1 ? number(w[1]) : 0;
            c.push_back({i, num ? w[0] + " " + std::to_string(num) : w[0]});
        }
    }
    if (c.size() < 2 && !md) {            // lines that hold only a number: the run 1, 2, 3, ...
        std::vector<Cand> run;
        for (size_t i = 0; i < ls.size(); i++)
            if (ls[i].blank_before && ls[i].blank_after)
                if (const int v = number_line(ls[i].text); v == (int)run.size() + 1) run.push_back({i, std::to_string(v)});
        if (run.size() >= 3) c = run;
    }
    // a table of contents: headings with almost nothing below them that come again later (its last one may stand before a
    // preface: it goes with the others)
    std::vector<Cand> kept;
    bool toc = false;
    for (size_t i = 0; i < c.size(); i++) {
        const bool again = std::any_of(c.begin() + (long long)i + 1, c.end(), [&](const Cand& x) { return x.key == c[i].key; });
        const bool empty = i + 1 < c.size() && ls[c[i + 1].line].start - ls[c[i].line].start < 300;
        toc = again && (empty || toc);
        if (!toc) kept.push_back(c[i]);
    }
    c.swap(kept);
    std::vector<Chapter> out;
    found = c.size() >= 2;
    if (found) {
        for (const Cand& x : c) {
            const Line& l = ls[x.line];
            std::string_view v = l.text;
            while (!v.empty() && (v.front() == '#' || v.front() == ' ' || v.front() == '*' || v.front() == '_')) v.remove_prefix(1);
            while (!v.empty() && (v.back() == '*' || v.back() == '_' || v.back() == ' ')) v.remove_suffix(1);
            std::string title(v);
            // "CHAPTER I." and its name on the next line
            if (!md && x.line + 1 < ls.size() && words_of(l.text).size() <= 2) {
                const Line& m = ls[x.line + 1];
                if (m.text.size() <= 80 && m.blank_after && !keyword_line(m.text) && strchr(".,;", m.text.back()) == nullptr) title += (title.back() == '.' ? " " : ". ") + std::string(m.text);
            }
            out.push_back({tj::utf8_sanitize(title.substr(0, 160)), l.start});
        }
        if (trim(t.substr(0, out[0].start)).size() >= 200) out.insert(out.begin(), Chapter{"", 0});       // what comes before the first one
        out[0].start = 0;
        return out;
    }
    for (size_t p = 0; p < t.size();) {
        out.push_back({"", p});
        if (t.size() - p <= kPart + kPart / 2) break;
        size_t e = t.find("\n\n", p + kPart);
        if (e == std::string_view::npos || e > p + 2 * kPart) e = t.find('\n', p + kPart);
        if (e == std::string_view::npos) break;
        while (e < t.size() && (t[e] == '\n' || t[e] == '\r')) e++;
        p = e;
    }
    if (out.empty()) out.push_back({"", 0});
    return out;
}

// letters in lower case, runs of white space as one space, curly quotes and dashes as plain ones, no Markdown emphasis
static std::string plain(std::string_view t, std::vector<u32>* at) {
    std::string o;
    o.reserve(t.size());
    for (size_t i = 0; i < t.size(); i++) {
        const unsigned char c = (unsigned char)t[i];
        char x = (char)c;
        size_t len = 1;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { x = ' '; if (o.empty() || o.back() == ' ') continue; }
        else if (c == '*' || c == '_') continue;
        else if (c >= 'A' && c <= 'Z') x = (char)(c + 32);
        else if (c == 0xC2 && i + 1 < t.size() && (unsigned char)t[i + 1] == 0xA0) { i++; if (o.empty() || o.back() == ' ') continue; x = ' '; }
        else if (c == 0xE2 && i + 2 < t.size() && (unsigned char)t[i + 1] == 0x80) {
            const unsigned char d = (unsigned char)t[i + 2];
            x = d == 0x98 || d == 0x99 ? '\'' : d == 0x9C || d == 0x9D ? '"' : d == 0x93 || d == 0x94 ? '-' : 0;
            if (!x) x = (char)c; else len = 3;
        }
        o += x;
        i += len - 1;
        if (at) at->push_back((u32)(i + 1));          // the end of this character in the text
    }
    return o;
}
size_t find_quote(std::string_view text, std::string_view quote, size_t from, bool& several) {
    several = false;
    std::string q = plain(quote, nullptr);
    while (!q.empty() && (q.back() == ' ' || q.back() == '.' || q.back() == '"')) q.pop_back();
    while (!q.empty() && (q.front() == ' ' || q.front() == '"')) q.erase(0, 1);
    if (q.size() < 4) return std::string_view::npos;
    std::vector<u32> at;
    const std::string t = plain(text, &at);
    size_t hit = std::string::npos, n = 0;
    for (size_t p = t.find(q); p != std::string::npos; p = t.find(q, p + 1)) {
        n++;
        const size_t end = at[p + q.size() - 1];
        if (hit == std::string::npos || (hit <= from && end > from)) hit = end;       // the first one after `from`, else the first
    }
    several = n > 1;
    if (hit == std::string::npos) return hit;
    while (hit < text.size() && strchr(".!?\"')\xE2\x80\x99\x9D\xBB\xC2", text[hit]) && text[hit]) hit++;       // the end of the sentence, closing quotes
    while (hit < text.size() && ((unsigned char)text[hit] & 0xC0) == 0x80) hit++;
    return hit;
}

// ------------------------------------------------------------------------------------------------ the books on the disk
namespace {

std::mutex g_mu;

struct Book {
    std::string id, title;
    size_t bytes = 0, position = 0;
    long long created = 0, updated = 0;
    bool found = false;
    std::vector<Chapter> ch;
    size_t end_of(size_t k) const { return k + 1 < ch.size() ? ch[k + 1].start : bytes; }
};
long long now_ms() { return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
std::string dir() { WorkspaceStore* st = hooks::workspace(); return st ? st->root() + "\\books" : std::string(); }
std::string path_of(const std::string& id, const char* ext) { return dir() + "\\" + id + ext; }

enum class Got { Ok, Missing, Busy, Damaged };
Got read_text(const std::string& path, std::string& out) {
    bool missing = false;
    if (tools::read_whole_file(path, out, missing)) return Got::Ok;
    return missing ? Got::Missing : Got::Busy;
}
Got load(const std::string& id, Book& b) {
    std::string t, err;
    tj::Value j;
    if (dir().empty() || !WorkspaceStore::valid_id(id)) return Got::Missing;
    if (const Got g = read_text(path_of(id, ".json"), t); g != Got::Ok) return g;
    if (!tj::parse(t, j, err) || !j.is_obj()) return Got::Damaged;
    b.id = id;
    b.title = j.str_or("title", id);
    b.bytes = (size_t)std::max<int64_t>(0, j.int_or("bytes", 0));
    b.position = std::min(b.bytes, (size_t)std::max<int64_t>(0, j.int_or("position", 0)));
    b.created = j.int_or("created", 0);
    b.updated = j.int_or("updated", 0);
    b.found = j.bool_or("chapters_found", false);
    if (const tj::Value* c = j.get("chapters"); c && c->is_arr())
        for (const tj::Value& x : c->a) b.ch.push_back({x.str_or("title", ""), (size_t)std::max<int64_t>(0, x.int_or("start", 0))});
    if (b.ch.empty()) b.ch.push_back({"", 0});
    return Got::Ok;
}
hooks::HttpReply no_book(Got g) {
    if (g == Got::Busy) return hooks::error_reply(503, "another program holds the file of this book: try again in a moment", "file_busy");
    if (g == Got::Damaged) return hooks::error_reply(500, "the file of this book is damaged");
    return hooks::error_reply(404, "no book has this id", "not_found");
}
// the text of a book that load() has found
bool text_of(const Book& b, std::string& t, hooks::HttpReply& r) {
    const Got g = read_text(path_of(b.id, ".txt"), t);
    if (g == Got::Ok) return true;
    r = g == Got::Busy ? no_book(g) : hooks::error_reply(500, "the text of the book cannot be read");
    return false;
}
bool save(const Book& b) {
    std::string o = "{\"id\":" + tj::quoted(b.id) + ",\"title\":" + tj::quoted(b.title) + ",\"bytes\":" + std::to_string(b.bytes) + ",\"position\":" +
                    std::to_string(b.position) + ",\"created\":" + std::to_string(b.created) + ",\"updated\":" + std::to_string(b.updated) +
                    ",\"chapters_found\":" + (b.found ? "true" : "false") + ",\"chapters\":[";
    for (size_t i = 0; i < b.ch.size(); i++) o += std::string(i ? "," : "") + "{\"title\":" + tj::quoted(b.ch[i].title) + ",\"start\":" + std::to_string(b.ch[i].start) + "}";
    return tools::atomic_write_file(path_of(b.id, ".json"), o + "]}\n");
}
std::string json_of(const Book& b, bool chapters, bool titles) {
    size_t done = 0;
    while (done < b.ch.size() && b.position > 0 && b.end_of(done) <= b.position) done++;
    std::string o = "{\"id\":" + tj::quoted(b.id) + ",\"title\":" + tj::quoted(b.title) + ",\"bytes\":" + std::to_string(b.bytes) + ",\"position\":" +
                    std::to_string(b.position) + ",\"created\":" + std::to_string(b.created) + ",\"updated\":" + std::to_string(b.updated) + ",\"chapters_found\":" +
                    (b.found ? "true" : "false") + ",\"chapter_count\":" + std::to_string(b.ch.size()) + ",\"chapters_read\":" + std::to_string(done) +
                    ",\"in_chapter\":" + (done < b.ch.size() && b.position > b.ch[done].start ? std::to_string(done + 1) : std::string("null"));
    if (chapters) {
        o += ",\"chapters\":[";
        for (size_t i = 0; i < b.ch.size(); i++) {
            const bool seen = titles || b.ch[i].start < b.position;
            o += std::string(i ? "," : "") + "{\"n\":" + std::to_string(i + 1) + ",\"title\":" + (seen ? tj::quoted(b.ch[i].title) : std::string("null")) + ",\"start\":" +
                 std::to_string(b.ch[i].start) + ",\"end\":" + std::to_string(b.end_of(i)) + "}";
        }
        o += "]";
    }
    return o + "}";
}
std::string query(const std::string& q, const std::string& key) {
    for (size_t p = 0; p <= q.size();) {
        const size_t e = std::min(q.find('&', p), q.size());
        const std::string kv = q.substr(p, e - p);
        const size_t eq = kv.find('=');
        if (kv.substr(0, eq) == key) return eq == std::string::npos ? "" : kv.substr(eq + 1);
        p = e + 1;
    }
    return "";
}
bool boundary(const std::string& t, size_t p) { return p >= t.size() || ((unsigned char)t[p] & 0xC0) != 0x80; }

hooks::HttpReply put(Book& b, const tj::Value& j) {
    size_t pos = b.position;
    bool several = false;
    if (const tj::Value* v = j.get("title"); v && v->is_str() && !v->s.empty()) b.title = v->s.substr(0, tj::utf8_prefix(v->s, 200));
    if (const tj::Value* v = j.get("finished"); v && !v->is_null()) {
        if (!v->is_int || v->i < 0 || v->i > (int64_t)b.ch.size()) return hooks::error_reply(400, "'finished' must be a number of chapters, 0 to " + std::to_string(b.ch.size()));
        pos = v->i == 0 ? 0 : b.end_of((size_t)v->i - 1);
    } else if (v = j.get("after_text"); v && !v->is_null()) {
        std::string t;
        if (!v->is_str() || v->s.empty() || v->s.size() > 4000) return hooks::error_reply(400, "'after_text' must be a text of at most 4000 bytes");
        if (hooks::HttpReply no; !text_of(b, t, no)) return no;
        pos = find_quote(t, v->s, b.position, several);
        if (pos == std::string::npos) return hooks::error_reply(404, "these words are not in the book", "not_found");
    } else if (v = j.get("position"); v && !v->is_null()) {
        std::string t;
        if (!v->is_int || v->i < 0 || v->i > (int64_t)b.bytes) return hooks::error_reply(400, "'position' must be a byte offset in the book");
        if (hooks::HttpReply no; !text_of(b, t, no)) return no;
        pos = (size_t)v->i;
        while (!boundary(t, pos)) pos++;
    }
    if (pos < b.position && !j.bool_or("restart", false))
        return hooks::error_reply(409, "that place is before the reader's position; send \"restart\": true to go back", "would_go_back");
    b.position = pos;
    b.updated = now_ms();
    if (!save(b)) return hooks::error_reply(500, "the book could not be saved");
    hooks::HttpReply r;
    r.body = json_of(b, true, false);
    if (several) r.body.insert(r.body.size() - 1, ",\"several\":true");
    return r;
}

bool route(const hooks::HttpCall& c, hooks::HttpReply& r) {
    if (dir().empty()) { r = hooks::error_reply(404, "the workspace store is off (--workspace-dir off)", "not_found"); return true; }
    const bool get = c.method == "GET" || c.method == "HEAD";
    auto not_allowed = [&](const char* a) { r = hooks::error_reply(405, std::string("method not allowed (allowed: ") + a + ")"); r.headers.push_back({"Allow", a}); return true; };
    tj::Value j;
    std::string err;
    if ((c.method == "POST" || c.method == "PUT") && (!tj::parse(c.body, j, err) || !j.is_obj())) { r = hooks::error_reply(400, "the body must be a JSON object", "invalid_json"); return true; }
    std::lock_guard<std::mutex> g(g_mu);
    if (c.path.size() <= 11) {                       // the collection
        if (get) {
            std::vector<Book> v;
            int unreadable = 0;
            WIN32_FIND_DATAW fd;
            HANDLE h = FindFirstFileW(tools::widen(dir() + "\\*.json").c_str(), &fd);
            if (h != INVALID_HANDLE_VALUE) {
                do {
                    const std::string n = tools::narrow(fd.cFileName);
                    Book b;
                    if (n.size() <= 5) continue;
                    const Got g = load(n.substr(0, n.size() - 5), b);
                    if (g == Got::Ok) v.push_back(std::move(b));
                    else if (g != Got::Missing) unreadable++;
                } while (FindNextFileW(h, &fd));
                FindClose(h);
            }
            std::sort(v.begin(), v.end(), [](const Book& a, const Book& b) { return a.updated > b.updated; });
            for (const Book& b : v) r.body += (r.body.empty() ? "" : ",") + json_of(b, false, false);
            r.body = "{\"object\":\"list\",\"data\":[" + r.body + "],\"unreadable\":" + std::to_string(unreadable) + "}";
            return true;
        }
        if (c.method != "POST") return not_allowed("GET, POST");
        const tj::Value* tx = j.get("text");
        if (!tx || !tx->is_str() || trim(tx->s).empty()) { r = hooks::error_reply(400, "'text' is required"); return true; }
        if (tx->s.size() > kMaxBook) { r = hooks::error_reply(413, "a book is limited to 16 MB of text"); return true; }
        std::string t;
        t.reserve(tx->s.size());
        for (size_t i = tx->s.compare(0, 3, "\xEF\xBB\xBF") == 0 ? 3 : 0; i < tx->s.size(); i++)
            if (tx->s[i] == '\r') { t += '\n'; if (i + 1 < tx->s.size() && tx->s[i + 1] == '\n') i++; }
            else t += tx->s[i] == '\f' ? '\n' : tx->s[i];
        Book b;
        b.id = tools::random_id("book_");
        b.title = j.str_or("title", "");
        if (b.title.empty()) b.title = "Book";
        b.title.resize(tj::utf8_prefix(b.title, 200));
        b.bytes = t.size();
        b.created = b.updated = now_ms();
        b.ch = find_chapters(t, b.found);
        if (!tools::make_dirs(dir()) || !tools::atomic_write_file(path_of(b.id, ".txt"), t) || !save(b)) {
            DeleteFileW(tools::widen(path_of(b.id, ".txt")).c_str());
            r = hooks::error_reply(500, "the book could not be written to the disk");
            return true;
        }
        r.status = 201;
        r.body = json_of(b, true, false);
        return true;
    }
    std::string id = c.path.substr(11);
    const bool text = id.size() > 5 && id.compare(id.size() - 5, 5, "/text") == 0;
    if (text) id.resize(id.size() - 5);
    Book b;
    if (const Got g = load(id, b); g != Got::Ok && !(g == Got::Damaged && c.method == "DELETE")) { r = no_book(g); return true; }
    if (text) {
        if (!get) return not_allowed("GET");
        const std::string qf = query(c.query, "from"), qt = query(c.query, "to");
        size_t from = strtoull(qf.c_str(), nullptr, 10), to = qt.empty() ? b.position : strtoull(qt.c_str(), nullptr, 10);
        if (to > b.position) { r = hooks::error_reply(403, "this part comes after the reader's position", "after_position"); return true; }
        std::string t;
        if (!text_of(b, t, r)) return true;
        to = std::min(to, t.size());
        while (from < to && !boundary(t, from)) from++;
        while (to > from && !boundary(t, to)) to--;
        r.content_type = "text/plain; charset=utf-8";
        r.body = from < to ? t.substr(from, to - from) : std::string();
        r.headers.push_back({"Cache-Control", "no-store"});
        return true;
    }
    if (get) { r.body = json_of(b, true, query(c.query, "titles") == "1"); return true; }
    if (c.method == "PUT") { r = put(b, j); return true; }
    if (c.method != "DELETE") return not_allowed("GET, PUT, DELETE");
    const bool a = DeleteFileW(tools::widen(path_of(id, ".txt")).c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND;
    if (!a || !DeleteFileW(tools::widen(path_of(id, ".json")).c_str())) { r = hooks::error_reply(500, "the book could not be deleted: a file is in use"); return true; }
    r.body = "{\"deleted\":true}";
    return true;
}

[[maybe_unused]] const bool reg = hooks::add_route("/api/books", route);
[[maybe_unused]] const bool reg_feature = hooks::add_feature("books", [] { return hooks::workspace() != nullptr; });

} // namespace

std::string book_title(const std::string& id, unsigned long long& bytes) {
    std::lock_guard<std::mutex> g(g_mu);
    Book b;
    if (load(id, b) != Got::Ok) return "";
    bytes = b.bytes;
    return b.title;
}
std::string book_delete(const std::string& id) {
    hooks::HttpCall c;
    c.method = "DELETE";
    c.path = std::string("/api/books/") + id;
    hooks::HttpReply r;
    route(c, r);
    return r.status == 200 || r.status == 404 ? "" : "a file is in use";
}

} // namespace nc::reading
