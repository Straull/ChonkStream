// remote.cpp - see remote.h.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "remote.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <set>

#include "../tools/settings.h"      // narrow
#include "hooks.h"

namespace nc::remote {
using guard::F_Backup; using guard::F_Chats; using guard::F_Folders; using guard::F_Jobs; using guard::F_Mcp;
using guard::F_Runs; using guard::F_Settings; using guard::F_Snapshots; using guard::F_Tools; using guard::F_Never;

const std::vector<Family>& families() {
    static const std::vector<Family> v = {
        {F_Chats, "chats", "projects, conversations, files, prompts, presets, books and search of this computer"},
        {F_Tools, "tools", "the model's tools, the answers to their questions, and their log"},
        {F_Mcp, "mcp", "MCP servers and their approval"},
        {F_Folders, "folders", "the folders of the tool settings: reading, writing, search indexes"},
        {F_Jobs, "jobs", "jobs"},
        {F_Runs, "runs", "recorded runs and replay"},
        {F_Snapshots, "snapshots", "snapshots, library documents and the prompt cache"},
        {F_Backup, "backup", "backup and restore of all chats"},
        {F_Settings, "settings", "tool settings, retention rules and game mode"},
    };
    return v;
}
std::string names(unsigned bits) {
    std::string s;
    for (const Family& f : families()) if (bits & f.bit) s += (s.empty() ? "" : ", ") + std::string(f.name);
    return s;
}

// ------------------------------------------------------------------------------------------------ the key
std::string new_key() {
    static const char abc[] = "abcdefghjkmnpqrstuvwxyz23456789";      // 31, without the ones that look alike
    std::string k;
    while (k.size() < 29) {
        const std::string h = guard::random_secret(32);
        for (size_t i = 0; i < h.size() && k.size() < 29; i += 2) {
            const int v = std::stoi(h.substr(i, 2), nullptr, 16);
            if (v >= 248) continue;                                   // 248 = 8 * 31: every letter is as likely
            if (k.size() % 6 == 5) k += '-';
            k += abc[v % 31];
        }
    }
    return k;
}

std::string key_problem(const std::string& key) {
    if (key.empty()) return "no key is set";
    for (unsigned char c : key) if (c <= 0x20 || c > 0x7e) return "the key may only have letters, digits and signs of a US keyboard, without spaces";
    if (key.size() < 20) return "the key has " + std::to_string(key.size()) + " characters, and it needs at least 20";
    std::string flat;                        // lower case, letters and digits only
    for (char c : http::to_lower(key)) if (isalnum((unsigned char)c)) flat += c;
    if (std::set<char>(flat.begin(), flat.end()).size() < 8) return "the key repeats a few characters";
    for (const char* w : {"example", "changeme", "yourkey", "yourapikey", "yoursecret", "apikey", "secretkey", "placeholder", "password", "passphrase", "motdepasse", "votrecle",
                          "1234567", "7654321", "abcdefg", "qwerty", "azerty", "chonkstream", "mistral", "localhost"})
        if (flat.find(w) != std::string::npos) return std::string("the key looks like an example or an easy guess (it has \"") + w + "\" in it)";
    // the same few characters again and again: abcd1234abcd1234...
    for (size_t p = 1; p <= key.size() / 2; p++) {
        size_t i = p;
        while (i < key.size() && key[i] == key[i - p]) i++;
        if (i == key.size()) return "the key repeats itself";
    }
    return "";
}

static std::string limits() {
    return "This is a first lock, over plain HTTP: whoever can listen on the network reads the key and the chats. It does not make the engine fit for the public internet.";
}

// the end of every refusal: what to type
static std::string how(const std::string& host, unsigned opened) {
    const bool here = http::is_loopback_address(host);
    wchar_t w[MAX_PATH] = L"";
    GetModuleFileNameW(nullptr, w, MAX_PATH);
    const std::string exe = "& \"" + tools::narrow(w) + "\"";
    std::string cmd = exe + " serve --allow-remote" + (here ? std::string() : " --host " + host);
    for (const Family& f : families()) if (opened & f.bit) cmd += std::string(" --remote-") + f.name;
    return "\n  Make a key and start again, in the same PowerShell window (it shows the key: type it on the other computer):\n"
           "    $env:NC_API_KEY = " + exe + " newkey ; $env:NC_API_KEY\n"
           "    " + cmd + "   (and your other options)\n" +
           (here ? "  This way a proxy or a tunnel on this computer can bring visitors. To listen on your network, add --host 0.0.0.0.\n" : "") + "  " + limits();
}

std::string configure(const std::map<std::string, std::string>& kv, const std::string& host, const std::string& key, Options& o) {
    o = Options();
    o.open = kv.count("allow-remote") > 0;
    for (const Family& f : families()) if (kv.count(std::string("remote-") + f.name)) o.opened |= f.bit;
    if (!o.open) {
        if (!http::is_loopback_address(host)) return "--host " + host + " would open this server to other computers. That needs --allow-remote and a key." + how(host, o.opened);
        if (o.opened) return "--remote-" + names(o.opened & (~o.opened + 1)) + " opens something to other computers. That needs --allow-remote and a key." + how(host, o.opened);
        return "";
    }
    if (const std::string why = key_problem(key); !why.empty())
        return "this server would be open to other computers, and " + why + ". It does not start like that." + how(host, o.opened);
    return "";
}

std::string notice(const std::map<std::string, std::string>& kv, const Options& o) {
    if (!o.open)
        return kv.count("allow-host") ? "--allow-host without --allow-remote: this server is for this computer only. If a proxy or a tunnel brings the requests of other computers, "
                                        "give it --allow-remote and a key, or they may be taken for you" : "";
    const std::string s = names(o.opened);
    return "OPEN to other computers. With the key they can use the model" + (s.empty() ? ". Closed to them: everything else" : ". Also open to them: " + s) + ". " + limits();
}

// ------------------------------------------------------------------------------------------------ who is it
static std::string bare(std::string_view a) {      // an address of a header, without port, brackets, quotes
    while (!a.empty() && (a.front() == ' ' || a.front() == '\t' || a.front() == '"')) a.remove_prefix(1);
    while (!a.empty() && (a.back() == ' ' || a.back() == '\t' || a.back() == '"')) a.remove_suffix(1);
    if (!a.empty() && a.front() == '[') { const size_t e = a.find(']'); return std::string(a.substr(1, e == std::string_view::npos ? a.npos : e - 1)); }
    if (std::count(a.begin(), a.end(), ':') == 1) a = a.substr(0, a.find(':'));
    return std::string(a);
}
static bool of_this_computer(std::string a) {
    if (a.compare(0, 7, "::ffff:") == 0) a.erase(0, 7);
    return http::is_loopback_address(a) || http::iequals(a, "localhost");
}

bool passed_on(const http::Request& rq) {
    auto list = [](std::string_view v, char sep, auto&& f) {
        while (true) {
            const size_t c = std::min(v.find(sep), v.size());
            if (f(v.substr(0, c))) return true;
            if (c == v.size()) return false;
            v.remove_prefix(c + 1);
        }
    };
    auto other = [](std::string_view a) { const std::string b = bare(a); return !b.empty() && !of_this_computer(b); };
    for (const http::Header& h : rq.headers) {
        if (h.name == "x-forwarded-for" || h.name == "x-real-ip" || h.name == "x-client-ip" || h.name == "x-original-forwarded-for" || h.name == "true-client-ip" ||
            h.name == "cf-connecting-ip" || h.name == "cf-connecting-ipv6" || h.name == "fly-client-ip" || h.name == "x-cluster-client-ip") {
            if (list(h.value, ',', other)) return true;
        } else if (h.name == "forwarded") {          // RFC 7239: for=192.0.2.1;proto=http, for="[2001:db8::1]:80", for=unknown
            if (list(h.value, ',', [&](std::string_view e) {
                    return list(e, ';', [&](std::string_view p) {
                        while (!p.empty() && p.front() == ' ') p.remove_prefix(1);
                        return p.size() > 4 && http::iequals(p.substr(0, 4), "for=") && other(p.substr(4));
                    });
                }))
                return true;
        }
    }
    return false;
}

Visitor visitor(const http::Request& rq, const std::string& bind, const Options& o, const std::string& token) {
    if (!o.open) return passed_on(rq) ? Visitor::PassedOn : Visitor::Local;
    if (passed_on(rq)) return Visitor::Remote;
    std::string a = rq.peer.substr(0, rq.peer.rfind(':'));
    if (a.compare(0, 7, "::ffff:") == 0) a.erase(0, 7);
    const bool here = o.test_network ? a == "127.0.0.1" : http::is_loopback_address(a);
    // a script of this Windows account: the token in the file is never in the page of a remote visitor
    const std::string* t = rq.header("x-nc-token");
    if ((here || a == bind) && t && guard::equal_secret(*t, token)) return Visitor::Local;
    if (!here || (http::is_loopback_address(bind) && !o.test_network)) return Visitor::Remote;      // a loopback --host: everybody comes from this address
    // a tunnel or a port proxy usually passes on the name that the visitor typed
    const std::string* h = rq.header("host");
    const std::string n = h ? bare(*h) : "localhost";
    return http::iequals(n, "localhost") || n == "127.0.0.1" || n == "::1" ? Visitor::Local : Visitor::Remote;
}

// ------------------------------------------------------------------------------------------------ /health
// A feature or member without a line here is not shown to a remote visitor.
bool feature_open(const std::string& name, unsigned closed) {
    static const std::map<std::string, unsigned> need = {
        {"tokenize", 0}, {"gpu_status", 0}, {"keep_awake", 0}, {"sessions", F_Snapshots}, {"prompt_cache", F_Snapshots}, {"tools", F_Tools}, {"tools_switch", F_Tools}, {"mcp", F_Tools | F_Mcp},
        {"retrieval", F_Folders}, {"pdf", F_Tools}, {"context_check", F_Folders}, {"recorder", F_Runs}, {"books", F_Chats}, {"backup", F_Backup}, {"game_mode", F_Settings},
        {"privacy", F_Chats | F_Jobs | F_Runs | F_Snapshots | F_Settings}, {"internals", F_Never}, {"agent", F_Never}};
    if (name == "runs") return (closed & (F_Runs | F_Jobs)) != (F_Runs | F_Jobs);      // one window for both
    const auto it = need.find(name);
    return !closed || (it != need.end() && !(it->second & closed));
}
bool health_member_open(const std::string& name, unsigned closed) {
    if (!closed || name == "gpu" || name == "vram" || name == "power") return true;
    return name == "jobs" ? !(closed & F_Jobs) : name == "mcp" && !(closed & F_Mcp);
}
std::string access_json(const Options& o, bool remote) {
    std::string s;
    for (const Family& f : families()) if (o.opened & f.bit) s += (s.empty() ? "\"" : ",\"") + std::string(f.name) + "\"";
    return std::string("{\"remote\":") + (remote ? "true" : "false") + ",\"opened\":[" + s + "]}";
}

// ------------------------------------------------------------------------------------------------ wrong keys
std::string Tries::address(const std::string& peer) {
    std::string a = peer.substr(0, peer.rfind(':'));
    if (a.compare(0, 7, "::ffff:") == 0) return a.substr(7);
    if (a.find(':') == std::string::npos) return a;
    // the first four of the eight groups, as Windows writes an address: "::" stands for the groups of zeros
    const size_t gap = std::min(a.find("::"), a.size());
    std::vector<std::string> g, tail;
    auto split = [](std::string_view s, std::vector<std::string>& v) {
        while (!s.empty()) { const size_t c = std::min(s.find(':'), s.size()); v.emplace_back(s.substr(0, c)); s.remove_prefix(std::min(c + 1, s.size())); }
    };
    split(std::string_view(a).substr(0, gap), g);
    if (gap < a.size()) split(std::string_view(a).substr(gap + 2), tail);
    while (g.size() + tail.size() < 8) g.push_back("0");
    g.insert(g.end(), tail.begin(), tail.end());
    return g[0] + ":" + g[1] + ":" + g[2] + ":" + g[3] + "::/64";
}
int Tries::pause(const std::string& peer, Clock::time_point now) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = m_.find(address(peer));
    if (it == m_.end() || it->second.until <= now) return 0;
    return (int)std::chrono::duration_cast<std::chrono::seconds>(it->second.until - now).count() + 1;
}
int Tries::wrong(const std::string& peer, std::string_view key, Clock::time_point now) {
    std::lock_guard<std::mutex> g(mu_);
    if (m_.size() >= 4096)
        for (auto it = m_.begin(); it != m_.end();) it = now - it->second.last > std::chrono::minutes(1) ? m_.erase(it) : std::next(it);
    Entry& e = m_[address(peer)];
    if (e.n && now - e.last > std::chrono::minutes(10)) e = Entry();
    e.last = now;
    const size_t h = std::hash<std::string_view>()(key);       // in memory only, never shown
    if (e.n && h == e.last_key) return 0;
    e.last_key = h;
    if (++e.n > 5) e.until = now + std::chrono::seconds(std::min(60, 1 << std::min(e.n - 6, 6)));
    return e.n;
}
[[maybe_unused]] static const bool reg = hooks::add_command("newkey", [](const std::map<std::string, std::string>&) { printf("%s\n", new_key().c_str()); return 0; });

} // namespace nc::remote
