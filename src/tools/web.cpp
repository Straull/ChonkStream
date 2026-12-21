// web.cpp - see web.h. No network code here: every request is an nc::net::Egress fetch.
#include "web.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

#include "../net/egress.h"
#include "../net/egress_text.h"
#include "taint.h"

namespace nc::tools {

static std::atomic<bool> g_allow_loopback{false};
static std::map<std::string, std::string> g_test_hosts;
void web_allow_loopback_for_tests(bool on, std::map<std::string, std::string> hosts) {
    g_test_hosts = std::move(hosts);
    g_allow_loopback.store(on);
}

namespace {

std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }

std::string pct_encode_unsafe(std::string_view s) {
    static const char* hx = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if (c <= 0x20 || c >= 0x7F || c == '"' || c == '<' || c == '>' || c == '\\' || c == '^' || c == '`' || c == '{' || c == '|' || c == '}') {
            o += '%'; o += hx[c >> 4]; o += hx[c & 15];
        } else o += (char)c;
    }
    return o;
}

// test mode only: 127.0.0.1 and the port of the URL are accepted
void apply_test_mode(net::Policy& p, const std::string& url) {
    if (!g_allow_loopback.load()) return;
    net::IpAddr a;
    net::parse_ipv4_literal("127.0.0.1", a);
    p.test_allow_addresses.push_back(a);
    net::Url u;
    std::string why;
    if (net::parse_url(url, u, why) && std::find(p.ports.begin(), p.ports.end(), u.port) == p.ports.end()) p.ports.push_back(u.port);
    if (!g_test_hosts.empty())
        p.resolve = [](const std::string& h, std::vector<net::IpAddr>& out, std::string& why2) {
            auto it = g_test_hosts.find(h);
            net::IpAddr x;
            if (it == g_test_hosts.end() || !net::parse_ipv4_literal(it->second, x)) { why2 = "cannot resolve " + h; return false; }
            out = {x};
            return true;
        };
}

// the approval callback of one tool run: the page's approval flow is asynchronous, so a question the user has not
// answered yet is recorded and refused; the tool then returns ToolOut::reask and toolbox asks the user.
struct Deferred {
    const CallCtx& c;
    bool have = false;
    net::EgressAsk ask;
    bool answer(const net::EgressAsk& a) {
        if (!a.warnings.empty()) {
            for (auto& u : c.approved_urls) if (u == a.url) return true;
        } else {
            for (auto& h : c.approved_hosts) if (h == a.host) return true;
            if (!c.approved_host.empty() && a.host == c.approved_host) return true;
        }
        if (!have) { have = true; ask = a; }
        return false;
    }
};

ToolOut reask_out(const Deferred& d, const std::string& what, const std::string& first_url) {
    ToolOut o;
    o.reask = true;
    const net::EgressAsk& a = d.ask;
    if (!a.warnings.empty()) {
        o.reask_url = a.url;
        o.reask_summary = what + " " + a.url + " (network)\n\nThis request may carry private data: " + [&] {
            std::string w;
            for (auto& x : a.warnings) w += (w.empty() ? "" : "; ") + x;
            return w;
        }() + ".\nAllow it only if you expect this data to leave your computer.";
        o.reask_warnings.push_back("The request may send private data (text from your files or this conversation) to " + a.host + ".");
        o.reask_warnings.insert(o.reask_warnings.end(), a.warnings.begin(), a.warnings.end());
    } else {
        o.reask_host = a.host;
        o.reask_summary = what + " " + a.url + " (network)\n\n" + first_url + " redirects to this other host.";
    }
    o.content = "waiting for the user's approval";
    return o;
}

std::mutex g_ctx_mu;
struct CtxEntry {
    std::shared_ptr<const net::PrivateContext> ctx;
    std::set<unsigned long long> seen;                  // hashes of the texts already added
    std::set<std::string> user_urls;
    unsigned long long used = 0;
};
std::map<std::string, CtxEntry>& contexts() { static std::map<std::string, CtxEntry> m; return m; }
unsigned long long g_ctx_clock = 0;
CtxEntry& ctx_entry(const std::string& conversation) {  // caller holds g_ctx_mu
    auto& m = contexts();
    if (!m.count(conversation) && m.size() >= 64)
        m.erase(std::min_element(m.begin(), m.end(), [](auto& x, auto& y) { return x.second.used < y.second.used; }));
    CtxEntry& e = m[conversation];
    e.used = ++g_ctx_clock;
    return e;
}

} // namespace

std::string url_encode_component(std::string_view s) {
    static const char* hx = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += (char)c;
        else { o += '%'; o += hx[c >> 4]; o += hx[c & 15]; }
    }
    return o;
}

std::string Url::str() const {
    std::string h = host.find(':') != std::string::npos ? "[" + host + "]" : host;
    bool dflt = (scheme == "http" && port == 80) || (scheme == "https" && port == 443);
    return scheme + "://" + h + (dflt ? "" : ":" + std::to_string(port)) + path_query;
}

bool parse_url(std::string_view s, Url& u, std::string& err) {
    u = Url();
    size_t a = s.find_first_not_of(" \t\r\n");
    size_t b = s.find_last_not_of(" \t\r\n");
    if (a == std::string_view::npos) { err = "empty URL"; return false; }
    s = s.substr(a, b - a + 1);
    if (s.size() > 8192) { err = "URL too long"; return false; }
    size_t c = s.find("://");
    if (c == std::string_view::npos) { err = "not an absolute URL"; return false; }
    u.scheme = lower(std::string(s.substr(0, c)));
    if (u.scheme != "http" && u.scheme != "https") { err = "only http and https URLs are fetched"; return false; }
    std::string_view rest = s.substr(c + 3);
    size_t e = rest.find_first_of("/?#");
    std::string_view auth = rest.substr(0, e);
    std::string_view tail = e == std::string_view::npos ? std::string_view() : rest.substr(e);
    if (auth.find('@') != std::string_view::npos) { err = "URLs with a user name or password are refused"; return false; }
    std::string_view hostp = auth, portp;
    if (!auth.empty() && auth[0] == '[') {
        size_t r = auth.find(']');
        if (r == std::string_view::npos) { err = "bad IPv6 address in URL"; return false; }
        hostp = auth.substr(1, r - 1);
        if (r + 1 < auth.size()) {
            if (auth[r + 1] != ':') { err = "bad URL authority"; return false; }
            portp = auth.substr(r + 2);
        }
    } else {
        size_t k = auth.rfind(':');
        if (k != std::string_view::npos) { hostp = auth.substr(0, k); portp = auth.substr(k + 1); }
    }
    u.host = lower(std::string(hostp));
    if (u.host.empty()) { err = "URL without a host"; return false; }
    for (char ch : u.host)
        if (!(isalnum((unsigned char)ch) || ch == '-' || ch == '.' || ch == ':' || ch == '_' || (unsigned char)ch >= 0x80)) {
            err = "bad character in host name"; return false;
        }
    u.port = u.scheme == "https" ? 443 : 80;
    if (!portp.empty()) {
        if (portp.size() > 5) { err = "bad port"; return false; }
        int p = 0;
        for (char ch : portp) { if (!isdigit((unsigned char)ch)) { err = "bad port"; return false; } p = p * 10 + (ch - '0'); }
        if (p < 1 || p > 65535) { err = "bad port"; return false; }
        u.port = p;
    }
    std::string t(tail.substr(0, tail.find('#')));
    if (t.empty() || t[0] != '/') t = "/" + t;
    u.path_query = pct_encode_unsafe(t);
    return true;
}

net::Ledger& egress_ledger() {
    // one ledger for the process; its path is fixed by the data folder at first use
    static std::mutex mu;
    static std::map<std::string, std::unique_ptr<net::Ledger>> by_dir;
    std::lock_guard<std::mutex> g(mu);
    std::string dir = data_dir() + "\\tools";
    auto& l = by_dir[dir];
    if (!l) { make_dirs(dir); l = std::make_unique<net::Ledger>(dir + "\\egress.jsonl"); }
    return *l;
}

void private_context_add(const std::string& conversation, std::string_view text) {
    if (text.size() < 24) return;
    while (!text.empty() && text.back() == '\n') text.remove_suffix(1);
    unsigned long long h = fnv1a64(text.data(), text.size());
    std::lock_guard<std::mutex> g(g_ctx_mu);
    CtxEntry& e = ctx_entry(conversation);
    if (!e.seen.insert(h).second) return;
    auto next = std::make_shared<net::PrivateContext>(e.ctx ? *e.ctx : net::PrivateContext());
    next->add(text);
    e.ctx = next;
}

bool private_file_seen(const std::string& conversation, const std::string& file_id) {
    std::lock_guard<std::mutex> g(g_ctx_mu);
    return !ctx_entry(conversation).seen.insert(fnv1a64(file_id.data(), file_id.size()) ^ 0x66696c65).second;
}

void private_context_forget(const std::string& conversation) {
    std::lock_guard<std::mutex> g(g_ctx_mu);
    contexts().erase(conversation);
}

void user_urls_add(const std::string& conversation, std::string_view text) {
    for (size_t p = 0; (p = text.find("://", p)) != std::string_view::npos; p += 3) {
        size_t a = p, e = p + 3;
        while (a > 0 && isalpha((unsigned char)text[a - 1])) a--;
        while (e < text.size() && (unsigned char)text[e] > ' ' && !strchr("\"<>`", text[e])) e++;
        while (e > p + 3 && strchr(".,;:!?)]}'*", text[e - 1])) e--;
        net::Url u;
        std::string why;
        if (!net::parse_url(text.substr(a, e - a), u, why)) continue;
        std::lock_guard<std::mutex> g(g_ctx_mu);
        CtxEntry& c = ctx_entry(conversation);
        if (c.user_urls.size() < 1000) c.user_urls.insert(u.str());
    }
}

bool user_typed_url(const std::string& conversation, const std::string& url) {
    std::lock_guard<std::mutex> g(g_ctx_mu);
    auto it = contexts().find(conversation);
    return it != contexts().end() && it->second.user_urls.count(url) != 0;
}

std::vector<std::string> url_signals(const std::string& conversation, const std::string& url) {
    net::Url u;
    std::string why;
    if (!net::parse_url(url, u, why)) return {};
    auto ctx = private_context(conversation);
    std::vector<std::string> w = net::exfil_signals(net::percent_decode(u.target()), ctx.get()), h = net::host_signals(u.host, ctx.get());
    w.insert(w.end(), h.begin(), h.end());
    return w;
}

std::shared_ptr<const net::PrivateContext> private_context(const std::string& conversation) {
    if (!taint::tainted(conversation)) return nullptr;
    std::lock_guard<std::mutex> g(g_ctx_mu);
    auto it = contexts().find(conversation);
    if (it == contexts().end()) return nullptr;
    it->second.used = ++g_ctx_clock;
    return it->second.ctx;
}

std::string web_check_url(const std::string& url, std::string& host, std::string& shown) {
    net::Url u;
    std::string why;
    if (!net::parse_url(url, u, why)) return "URL refused: " + why;
    net::Policy p;
    apply_test_mode(p, url);
    if (std::find(p.ports.begin(), p.ports.end(), u.port) == p.ports.end()) return "URL refused: port " + std::to_string(u.port) + " is not allowed (80 and 443 only)";
    if (u.host_is_ip) {
        const char* cls = net::refused_address_class(u.ip);
        if (cls && std::find(p.test_allow_addresses.begin(), p.test_allow_addresses.end(), u.ip) == p.test_allow_addresses.end())
            return std::string("URL refused: address refused (") + cls + ")";
    }
    host = u.host;
    shown = u.str();
    return "";
}

ToolOut web_fetch(const Settings& s, const tj::Value& args, const CallCtx& c) {
    if (!s.web_fetch) return ToolOut::error("web_fetch is turned off in the tool settings");
    std::string url = args.str_or("url", "");
    int64_t max_chars = std::clamp<int64_t>(args.int_or("max_chars", 40000), 100, 100000);
    net::Url nu;
    std::string why;
    if (!net::parse_url(url, nu, why)) return ToolOut::error("URL refused: " + why);
    net::Policy p;
    p.allowed_hosts = s.allowed_hosts;
    p.ask_other_hosts = true;
    Deferred d{c};
    p.approve = [&d](const net::EgressAsk& a) { return d.answer(a); };
    apply_test_mode(p, url);
    net::Egress eg(p, net::Limits{}, &egress_ledger());
    net::FetchRequest rq;
    rq.url = nu.str();
    rq.client = "web_fetch";
    rq.project = c.project;
    rq.conversation = c.conversation_id;
    auto ctx = private_context(c.conversation_id);
    rq.private_ctx = ctx.get();
    net::FetchResult r = eg.fetch(rq);
    if (!r.ok) {
        if (d.have) return reask_out(d, "Fetch", nu.str());
        ToolOut e = ToolOut::error("fetch failed: " + r.error);
        e.source = nu.str();
        return e;
    }
    net::PageText pt = net::page_text(r, (size_t)max_chars);
    if (!pt.ok) return ToolOut::error("the page could not be read as text: " + pt.why);
    std::string out = pt.inner;
    if (r.status >= 400) out = "HTTP status: " + std::to_string(r.status) + "\n" + out;
    ToolOut t = ToolOut::ok(out);
    t.source = r.final_url;
    t.is_error = r.status >= 400;
    return t;
}

ToolOut web_search(const Settings& s, const tj::Value& args, const CallCtx& c) {
    std::string q = args.str_or("query", "");
    if (q.empty() || q.size() > 500) return ToolOut::error("\"query\" must be 1..500 characters");
    int count = (int)std::clamp<int64_t>(args.int_or("count", 8), 1, 20);
    if (s.search_provider != "searxng") return ToolOut::error("no web search provider is configured");
    net::Policy p;
    std::string base, why;
    if (!net::configured_endpoint(s.search_url, p, why, &base)) return ToolOut::error("the search provider URL is refused: " + why);
    while (!base.empty() && base.back() == '/') base.pop_back();
    std::string url = base + "/search?q=" + url_encode_component(q) + "&format=json";
    Deferred d{c};
    p.approve = [&d, &c](const net::EgressAsk& a) { return c.signals_approved || d.answer(a); };   // one request, no redirect
    net::Limits lim;
    lim.max_redirects = 0;
    lim.max_wire_bytes = 4u << 20;
    net::Egress eg(p, lim, &egress_ledger());
    net::FetchRequest rq;
    rq.url = url;
    rq.client = "web_search";
    rq.project = c.project;
    rq.conversation = c.conversation_id;
    auto ctx = private_context(c.conversation_id);
    rq.private_ctx = ctx.get();
    net::FetchResult r = eg.fetch(rq);
    if (!r.ok) {
        if (d.have) return reask_out(d, "Search through", url);
        return ToolOut::error("search failed: " + r.error);
    }
    if (r.status != 200) return ToolOut::error("search failed: HTTP status " + std::to_string(r.status));
    tj::Value j;
    std::string err;
    if (!tj::parse(r.body, j, err)) return ToolOut::error("the search provider did not answer JSON: " + err);
    const tj::Value* res = j.get("results");
    if (!res || !res->is_arr()) return ToolOut::error("the search provider answered without \"results\"");
    std::string out;
    int k = 0;
    for (auto& it : res->a) {
        if (k >= count) break;
        if (!it.is_obj()) continue;
        std::string title = tj::utf8_sanitize(it.str_or("title", "")), link = tj::utf8_sanitize(it.str_or("url", ""));
        std::string snip = tj::utf8_sanitize(it.str_or("content", ""));
        for (auto& ch : snip) if (ch == '\n' || ch == '\r') ch = ' ';
        for (auto& ch : title) if (ch == '\n' || ch == '\r') ch = ' ';
        if (link.empty()) continue;
        k++;
        out += std::to_string(k) + ". " + title + "\n   " + link + "\n   " + snip.substr(0, tj::utf8_prefix(snip, 400)) + "\n";
    }
    if (out.empty()) out = "no results\n";
    ToolOut t = ToolOut::ok(out);                         // marked as untrusted by toolbox.cpp, like every tool result
    t.source = "web search: " + q;
    return t;
}

} // namespace nc::tools
