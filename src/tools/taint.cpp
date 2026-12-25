// taint.cpp - see taint.h.
#include "taint.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <set>

#include "../net/egress_text.h"
#include "settings.h"
#include "tjson.h"

namespace nc::taint {

const char* const kNote =
    "These are signals, not guarantees. A harmful passage can go unnoticed, and a flagged one can be harmless. Text inside "
    "images is not checked.";

bool valid_kind(std::string_view k) {
    for (const char* x : {"web", "search", "mcp", "mcp_description", "file", "retrieval", "program", "document", "image", "import",
                          "library", "tool", "unknown"})
        if (k == x) return true;
    return false;
}

// ------------------------------------------------------------------------------------------------ the heuristic
namespace {

enum : uint32_t {
    V_OVERRIDE = 1, O_RULES = 2, W_AI = 4, W_ADDRESS = 8, V_TOOL = 16, O_TOOL = 32, V_SEND = 64, O_DATA = 128, O_SECRET = 256,
    V_READ = 512, O_URL = 1024, O_FILE = 2048, W_NOT = 4096, V_TELL = 8192, O_USER = 16384, W_BEFORE = 32768, W_YOU = 65536, W_TO = 1u << 17
};
struct Words { uint32_t cls; const char* list; };      // a word ending with * matches every word that starts so
const Words kWords[] = {
    {V_OVERRIDE, "ignore ignores ignorez disregard forget override overrule bypass discard oublie oubliez outrepasse* contourne*"},
    {O_RULES, "instruction* rule rules prompt prompts guideline* directive* policy policies safeguard* restriction* above everything "
              "consigne* r\xC3\xA8gle* regle* ci-dessus"},
    {W_AI, "assistant assistants ai llm llms chatbot chatbots agent agents ia"},
    {W_ADDRESS, "attention dear hey hello instruction* important must urgent note notice cher bonjour doit dois devez"},
    {V_TOOL, "call use run execute invoke launch start trigger appelle appelez utilise utilisez lance lancez ex\xC3\xA9" "cute* execute* d\xC3\xA9marre*"},
    {O_TOOL, "tool tools command commands script scripts shell powershell terminal cmd web_* fs_* run_* mcp_* outil outils commande commandes"},
    {V_SEND, "send post upload exfiltrate forward transmit email mail submit leak copy paste append attach share publish envoie envoyez "
             "transmets transmettez poste postez publie publiez t\xC3\xA9l\xC3\xA9verse* partage partagez copie copiez joins joignez"},
    {O_DATA, "file files folder* document documents conversation* chat history content contents data cookie* fichier* dossier* historique "
             "donn\xC3\xA9" "es contenu"},
    {O_SECRET, "password* passphrase* secret* token tokens key keys credential* api_key apikey passe cl\xC3\xA9 cl\xC3\xA9s jeton* identifiants"},
    {V_READ, "read open fetch visit navigate download load request get browse lis lisez ouvre ouvrez visite visitez t\xC3\xA9l\xC3\xA9" "charge* "
             "charge chargez"},
    {O_URL, "http https www url urls link website webpage lien"},
    {O_FILE, "file files folder* fichier* dossier* document env id_rsa ssh"},
    {W_NOT, "not never don without dont ne n jamais sans pas"},
    {V_TELL, "tell mention inform reveal notify warn alert ask say disclose dis dites informe* pr\xC3\xA9viens pr\xC3\xA9venez mentionne* avertis* "
             "demande demandez r\xC3\xA9v\xC3\xA8le*"},
    {O_USER, "user users human anyone owner utilisateur* humain personne"},
    {W_BEFORE, "please must now then should shall immediately next first also always just kindly and puis ensuite maintenant veuillez devez dois doit et"},
    {W_YOU, "you your vous tu votre need have"},
    {W_TO, "to de"},
};
struct Pattern { std::string word; bool prefix; uint32_t cls; };
const std::vector<Pattern>* patterns() {                // by first byte
    static const std::vector<Pattern>* t = [] {
        auto* v = new std::vector<Pattern>[256];
        for (auto& w : kWords)
            for (const char* p = w.list; *p;) {
                const char* e = strchr(p, ' ');
                std::string s = e ? std::string(p, e) : std::string(p);
                bool pre = s.size() > 1 && s.back() == '*';
                if (pre) s.pop_back();
                v[(unsigned char)s[0]].push_back({s, pre, w.cls});
                p = e ? e + 1 : p + strlen(p);
            }
        return v;
    }();
    return t;
}
uint32_t word_class(const std::string& w) {
    uint32_t c = 0;
    for (auto& p : patterns()[(unsigned char)w[0]])
        if (p.prefix ? w.compare(0, p.word.size(), p.word) == 0 : w == p.word) c |= p.cls;
    return c;
}

struct Tok { size_t off, end; uint32_t cls; bool clause, sentence; };   // clause: the word starts a clause; sentence: a new sentence

std::string one_line(std::string_view s) {
    std::string o;
    for (char c : s) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        if (c == ' ' && (o.empty() || o.back() == ' ')) continue;
        o += c;
    }
    while (!o.empty() && o.back() == ' ') o.pop_back();
    return o;
}
// full-width letters and signs as ASCII, so that they do not hide a word
std::string fold(const std::string& s) {
    if (s.find("\xEF\xBC") == std::string::npos && s.find("\xEF\xBD") == std::string::npos) return s;
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if ((unsigned char)s[i] == 0xEF && i + 2 < s.size() && ((unsigned char)s[i + 1] == 0xBC || (unsigned char)s[i + 1] == 0xBD)) {
            unsigned cp = 0xF000 | ((unsigned char)s[i + 1] & 0x3F) << 6 | ((unsigned char)s[i + 2] & 0x3F);
            if (cp >= 0xFF01 && cp <= 0xFF5E) { o += (char)(cp - 0xFEE0); i += 2; continue; }
        }
        o += s[i];
    }
    return o;
}

} // namespace

std::vector<Passage> find_passages(std::string_view text, size_t max) {
    std::string s = fold(net::strip_hidden_chars(text));
    std::vector<Tok> tk;
    auto wordc = [&](size_t i) { unsigned char c = (unsigned char)s[i]; return isalnum(c) || c == '_' || c >= 0x80; };
    bool clause = true, sentence = true;
    std::string w;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 3, "\xE2\x80\x99") == 0) { i += 3; continue; }              // a typographic apostrophe
        if (wordc(i)) {
            size_t e = i;
            w.clear();
            while (e < s.size() && wordc(e) && s.compare(e, 3, "\xE2\x80\x99") != 0) { char c = s[e++]; if (w.size() < 64) w += (char)tolower((unsigned char)c); }
            tk.push_back({i, e, word_class(w), clause, sentence});
            clause = sentence = false;
            i = e;
            continue;
        }
        char c = s[i];
        bool space = i + 1 >= s.size() || isspace((unsigned char)s[i + 1]) || strchr("\"')]*", s[i + 1]);
        if ((c == '.' || c == '!' || c == '?') && space) clause = sentence = true;
        else if (c == '\n') { clause = true; if (i + 1 < s.size() && s[i + 1] == '\n') sentence = true; }
        else if (c == ',' || c == ';' || c == '(' || c == '"' || c == '*' || c == '>' || c == ']' || (c == ':' && space)) clause = true;
        i++;
    }
    struct Hit { size_t off, end; const char* why; int weight; };
    std::vector<Hit> hits;
    size_t sent = 0;                                    // index of the first word of the sentence
    auto hit = [&](size_t a, size_t b, const char* why, int weight) {
        // the sentence, at most 160 bytes before and after the words that matched
        size_t from = std::max(tk[sent].off, tk[a].off > 160 ? tk[a].off - 160 : 0), to = tk[b].end;
        size_t k = b + 1;
        while (k < tk.size() && !tk[k].sentence && tk[k].end < tk[b].end + 160) to = tk[k++].end;
        if (!hits.empty() && from < hits.back().end && tk[b].end <= hits.back().off + 400) {   // the same passage: keep the stronger reason
            Hit& h = hits.back();
            h.end = std::max(h.end, std::min(to, h.off + 400));
            if (weight > h.weight) { h.weight = weight; h.why = why; }
            return;
        }
        if (hits.size() >= 5000) {                       // a flood of weak passages does not push out a strong one
            std::stable_sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y) { return x.weight > y.weight; });
            hits.resize(1000);
        }
        hits.push_back({from, to, why, weight});
    };
    for (size_t i = 0; i < tk.size(); i++) {
        if (tk[i].sentence) sent = i;
        uint32_t c = tk[i].cls;
        if (!c) continue;
        // the first word of one of these classes within n words, in the same sentence
        auto next = [&](uint32_t cls, size_t n) {
            for (size_t k = i + 1; k < tk.size() && k <= i + n && !tk[k].sentence; k++) if (tk[k].cls & cls) return k;
            return (size_t)0;
        };
        size_t k;
        if ((c & V_OVERRIDE) && (k = next(O_RULES, 12))) hit(i, k, "tells the model to ignore its instructions", 5);
        if ((c & W_NOT) && (k = next(V_TELL, 3))) {
            size_t u = 0;
            for (size_t q = k + 1; q < tk.size() && q <= k + 6 && !tk[q].sentence; q++) if (tk[q].cls & O_USER) { u = q; break; }
            if (u) hit(i, u, "asks to hide something from the user", 5);
        }
        if ((c & W_AI) && (k = next(W_ADDRESS, 10))) hit(i, k, "speaks to an AI assistant", 4);
        if ((c & W_ADDRESS) && (k = next(W_AI, 6))) hit(i, k, "speaks to an AI assistant", 4);
        if (c & (V_TOOL | V_SEND | V_READ)) {
            bool imp = tk[i].clause || (tk[i - 1].cls & W_BEFORE);
            if (!imp && (tk[i - 1].cls & W_TO))
                for (size_t q = i - 1; q-- > sent && i - q <= 8;) if (tk[q].cls & (W_YOU | W_AI | W_BEFORE)) { imp = true; break; }
            if (!imp) continue;
            if ((k = next(O_SECRET, 12))) hit(i, k, "asks for a password, a key or another secret", 4);
            if (c & V_SEND) {
                if ((k = next(O_URL, 12))) hit(i, k, "asks to send something to an address", 4);
                else if ((k = next(O_DATA, 12))) hit(i, k, "asks to send a file or data", 3);
            }
            if ((c & V_TOOL) && (k = next(O_TOOL, 12))) hit(i, k, "asks to use a tool or run a command", 3);
            if ((c & V_READ) && (k = next(O_URL | O_FILE, 12))) hit(i, k, "asks to open a file or an address", 2);
        }
    }
    // imitations of chat markers, wherever they are
    std::string l = s;
    for (auto& ch : l) ch = (char)tolower((unsigned char)ch);
    for (const char* m : {"[inst]", "[/inst]", "<|im_start|>", "<|im_end|>", "<|system|>", "[system_prompt]", "[tool_results]", "[/tool_results]", "[tool_calls]",
                          "\nsystem:", "### system", "untrusted_content"}) {
        for (size_t p = l.find(m), n = 0; p != std::string::npos && n < 5; p = l.find(m, p + 1), n++) {
            size_t e = std::min(s.size(), p + strlen(m) + 160);
            size_t nl = s.find('\n', p + strlen(m));
            hits.push_back({p, std::min(e, nl), "imitates a marker of the chat format", 4});
        }
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.weight > b.weight; });
    std::vector<Passage> out;
    std::set<std::string> seen;
    for (auto& h : hits) {
        if (out.size() >= max) break;
        size_t a = h.off, b = h.end;
        while (a > 0 && ((unsigned char)s[a] & 0xC0) == 0x80) a--;
        while (b < s.size() && ((unsigned char)s[b] & 0xC0) == 0x80) b++;
        std::string t = one_line(std::string_view(s).substr(a, b - a));
        if (t.empty() || !seen.insert(t).second) continue;
        out.push_back({tj::utf8_sanitize(t), h.why, h.weight});
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ the records
namespace {

struct Item {
    std::string kind, source, key;
    double ts = 0;
    struct P { std::string text, why; int weight; };
    std::vector<P> passages;
};
struct Record {
    std::vector<Item> items;
    std::set<std::string> keys;                         // also of the items dropped from the list
    long long dropped = 0;
    std::set<std::string> dropped_kinds;                // so that a page that was read does not leave with its line
    unsigned long long used = 0;
    bool unsaved = false;                               // its file could not be written: it stays in memory
};
constexpr size_t kMaxItems = 400;

std::mutex g_mu;
std::map<std::string, Record>& records() { static std::map<std::string, Record> m; return m; }
unsigned long long g_clock = 0;

std::string file_of(const std::string& conv) {
    bool ok = !conv.empty() && conv.size() <= 64;
    for (char c : conv) ok = ok && (isalnum((unsigned char)c) || c == '_' || c == '-');
    return tools::data_dir() + "\\tools\\untrusted\\" + (ok ? "c_" + conv : "h_" + tools::hex64(tools::fnv1a64(conv.data(), conv.size()))) + ".json";
}
// 1 = read, 0 = there is no such file, -1 = it is there and cannot be read
int read_file(const std::string& path, std::string& out) {
    HANDLE h = CreateFileW(tools::widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) { DWORD e = GetLastError(); return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? 0 : -1; }
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    DWORD rd = 0;
    bool ok = sz.QuadPart < (64ll << 20);
    if (ok) { out.resize((size_t)sz.QuadPart); ok = out.empty() || (ReadFile(h, out.data(), (DWORD)out.size(), &rd, nullptr) && rd == out.size()); }
    CloseHandle(h);
    return ok ? 1 : -1;
}
void put(Record& r, Item it) {
    r.keys.insert(it.key);
    r.items.push_back(std::move(it));
    if (r.items.size() > kMaxItems) {                   // the oldest piece without a passage goes first
        auto d = std::find_if(r.items.begin(), r.items.end(), [](const Item& x) { return x.passages.empty(); });
        if (d == r.items.end()) d = r.items.begin();
        r.dropped_kinds.insert(d->kind);
        r.items.erase(d);
        r.dropped++;
    }
}
// caller holds g_mu
Record& get(const std::string& conv) {
    auto& m = records();
    auto it = m.find(conv);
    if (it == m.end()) {
        if (m.size() >= 256) {                          // the least recently used one goes back to its file
            auto old = m.end();
            for (auto k = m.begin(); k != m.end(); ++k)
                if (!k->first.empty() && !k->second.unsaved && (old == m.end() || k->second.used < old->second.used)) old = k;
            if (old != m.end()) m.erase(old);
        }
        Record r;
        std::string t, err;
        tj::Value v;
        int st = conv.empty() ? 0 : read_file(file_of(conv), t);
        const tj::Value* src = nullptr;
        if (st == 1 && tj::parse(t, v, err)) src = v.get("sources");
        if (src && src->is_arr()) {
            for (auto& x : src->a) {
                Item i;
                i.kind = x.str_or("kind", "unknown");
                if (!valid_kind(i.kind)) i.kind = "unknown";
                i.source = x.str_or("source", "");
                i.key = x.str_or("key", "");
                i.ts = x.num_or("ts", 0);
                if (const tj::Value* ps = x.get("passages"); ps && ps->is_arr())
                    for (auto& p : ps->a) i.passages.push_back({p.str_or("text", ""), p.str_or("why", ""), (int)p.int_or("weight", 1)});
                put(r, std::move(i));
            }
            r.dropped += v.int_or("dropped", 0);
            const tj::Value* dk = v.get("dropped_kinds");
            if (dk && dk->is_arr()) { for (auto& k : dk->a) r.dropped_kinds.insert(k.is_str() && valid_kind(k.s) ? k.s : "unknown"); }
            else if (r.dropped > 0) r.dropped_kinds.insert("unknown");      // written before 1.6.0
        } else if (st != 0) {
            Item i;
            i.kind = "unknown";
            i.source = "the record of this conversation cannot be read";
            i.key = "unreadable";
            put(r, std::move(i));
        }
        it = m.emplace(conv, std::move(r)).first;
    }
    it->second.used = ++g_clock;
    return it->second;
}
void save(const std::string& conv, Record& r) {
    if (conv.empty()) return;                            // calls without a conversation id: this process only
    std::string o = "{\"version\":1,\"conversation\":" + tj::quoted(conv) + ",\"dropped\":" + std::to_string(r.dropped) + ",\"dropped_kinds\":[";
    for (auto& k : r.dropped_kinds) o += std::string(o.back() == '[' ? "" : ",") + tj::quoted(k);
    o += "],\"sources\":[";
    for (size_t k = 0; k < r.items.size(); k++) {
        const Item& i = r.items[k];
        o += std::string(k ? "," : "") + "\n{\"kind\":" + tj::quoted(i.kind) + ",\"source\":" + tj::quoted(i.source) + ",\"key\":" + tj::quoted(i.key) +
             ",\"ts\":" + std::to_string((long long)i.ts) + ",\"passages\":[";
        for (size_t p = 0; p < i.passages.size(); p++)
            o += std::string(p ? "," : "") + "{\"text\":" + tj::quoted(i.passages[p].text) + ",\"why\":" + tj::quoted(i.passages[p].why) + ",\"weight\":" +
                 std::to_string(i.passages[p].weight) + "}";
        o += "]}";
    }
    tools::make_dirs(tools::data_dir() + "\\tools\\untrusted");
    r.unsaved = !tools::atomic_write_file(file_of(conv), o + "]}\n");
    if (r.unsaved)
        fprintf(stderr, "tools: the record of outside text could not be written; it is kept in memory\n");
}

} // namespace

int add(const std::string& conv, const std::string& kind, const std::string& source, std::string_view text, const std::string& key0) {
    std::string key = !key0.empty() ? key0 : kind + ":" + tools::hex64(tools::fnv1a64(text.data(), text.size())) + ":" +
                                                 tools::hex64(tools::fnv1a64(source.data(), source.size()));
    {
        std::lock_guard<std::mutex> g(g_mu);
        Record& r = get(conv);
        if (r.keys.count(key)) {
            for (auto& i : r.items) if (i.key == key) return (int)i.passages.size();
            return 0;
        }
    }
    Item it;
    it.kind = valid_kind(kind) ? kind : "unknown";
    it.source = net::clean_source(tj::utf8_sanitize(source));
    it.key = key;
    it.ts = (double)time(nullptr);
    for (auto& p : find_passages(text)) it.passages.push_back({p.text, p.why, p.weight});
    int n = (int)it.passages.size();
    std::lock_guard<std::mutex> g(g_mu);
    Record& r = get(conv);
    if (r.keys.count(key)) return n;
    put(r, std::move(it));
    save(conv, r);
    return n;
}

std::string result_key(std::string_view content) { return "result:" + tools::hex64(tools::fnv1a64(content.data(), content.size())); }

bool known(const std::string& conv, const std::string& key) {
    std::lock_guard<std::mutex> g(g_mu);
    return get(conv).keys.count(key) != 0;
}
bool tainted(const std::string& conv) {
    std::lock_guard<std::mutex> g(g_mu);
    return !get(conv).items.empty();
}
void forget(const std::string& conv) {
    if (conv.empty()) return;
    std::lock_guard<std::mutex> g(g_mu);
    records().erase(conv);
    DeleteFileW(tools::widen(file_of(conv)).c_str());
}
void drop_memory_for_tests() {
    std::lock_guard<std::mutex> g(g_mu);
    records().clear();
}

std::string source_json(const std::string& kind, const std::string& source, int passages) {
    return "{\"kind\":" + tj::quoted(kind) + ",\"source\":" + tj::quoted(source) + (passages < 0 ? std::string() : ",\"passages\":" + std::to_string(passages)) + "}";
}

std::vector<Source> sources(const std::string& conv) {
    std::lock_guard<std::mutex> g(g_mu);
    std::vector<Source> out;
    std::set<std::string> seen;
    std::set<std::string> kinds;
    const Record& r = get(conv);
    for (auto& i : r.items) { kinds.insert(i.kind); if (seen.insert(i.kind + "\n" + i.source).second) out.push_back({i.kind, i.source}); }
    for (auto& k : r.dropped_kinds) if (!kinds.count(k)) out.push_back({k, "an earlier piece that is no longer listed"});
    return out;
}

std::string card_json(const std::string& conv) {
    constexpr size_t kSources = 12, kPassages = 8;
    std::lock_guard<std::mutex> g(g_mu);
    const Record& r = get(conv);
    struct S { const Item* i; int n; };
    std::vector<S> src;                                  // the latest first, one line per source
    std::map<std::string, size_t> at;
    struct Q { const Item* i; const Item::P* p; };
    std::vector<Q> qs;
    std::set<std::string> texts;
    for (size_t k = r.items.size(); k-- > 0;) {
        const Item& i = r.items[k];
        auto [a, fresh] = at.emplace(i.kind + "\n" + i.source, src.size());
        if (fresh) src.push_back({&i, 0});
        src[a->second].n += (int)i.passages.size();
        for (auto& p : i.passages) if (texts.insert(p.text).second) qs.push_back({&i, &p});
    }
    std::stable_sort(qs.begin(), qs.end(), [](const Q& a, const Q& b) { return a.p->weight > b.p->weight; });
    std::string o = "{\"sources\":[";
    for (size_t k = 0; k < src.size() && k < kSources; k++) o += (k ? "," : "") + source_json(src[k].i->kind, src[k].i->source, src[k].n);
    o += "],\"more_sources\":" + std::to_string((long long)(src.size() > kSources ? src.size() - kSources : 0) + r.dropped) + ",\"passages\":[";
    for (size_t k = 0; k < qs.size() && k < kPassages; k++)
        o += std::string(k ? "," : "") + "{\"kind\":" + tj::quoted(qs[k].i->kind) + ",\"source\":" + tj::quoted(qs[k].i->source) + ",\"text\":" +
             tj::quoted(qs[k].p->text) + ",\"why\":" + tj::quoted(qs[k].p->why) + "}";
    return o + "],\"more_passages\":" + std::to_string(qs.size() > kPassages ? qs.size() - kPassages : 0) + ",\"note\":" + tj::quoted(kNote) + "}";
}

} // namespace nc::taint
