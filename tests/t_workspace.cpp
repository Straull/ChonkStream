// t_workspace.cpp — self-checking test of the workspace disk persistence API (/api/projects, /api/conversations,
// /api/files) and multimodal image_url support in /v1/chat/completions. No GPU required.
// Prints "ALL: PASS" and returns 0 on success.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "load/json.h"
#include "mcp/pin.h"
#include "server/api.h"
#include "server/backup.h"
#include "server/hooks.h"
#include "server/store.h"
#include "tools/settings.h"
#include "tools/taint.h"

using namespace nc;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                              \
    do {                                                                           \
        g_checks++;                                                                \
        if (!(c)) {                                                                \
            g_fail++;                                                              \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c);                 \
            printf(__VA_ARGS__);                                                   \
            printf("\n");                                                          \
        }                                                                          \
    } while (0)

struct VisionMock : Generator {
    std::mutex mu;
    ChatRequest last;
    GeneratorInfo info() const override {
        GeneratorInfo g;
        g.model_id = "mock-vision";
        g.context_length = 4096;
        g.default_max_tokens = 32;
        g.vision = true;
        return g;
    }
    void chat(const ChatRequest& r, TokenSink& s) override {
        {
            std::lock_guard<std::mutex> lk(mu);
            last = r;
        }
        int n_img = 0;
        for (const auto& m : r.messages)
            for (const auto& p : m.parts)
                if (p.kind == ContentPart::IMAGE) n_img++;
        s.content(strf("images=%d text=%s", n_img, r.messages.back().content.c_str()));
        Usage u;
        u.prompt_tokens = 10;
        u.completion_tokens = 2;
        s.finish(FinishReason::Stop, u);
    }
};

struct Resp {
    int status = 0;
    std::string headers;
    std::string body;
};

// extra_hdr has the headers of the body too
static Resp http_raw(int port, const std::string& method, const std::string& path, const std::string& body, const std::string& extra_hdr) {
    Resp out;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return out;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(s, (sockaddr*)&a, sizeof a) != 0) { closesocket(s); return out; }

    std::string rq = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n";
    if (!extra_hdr.empty()) rq += extra_hdr;
    rq += "\r\n" + body;
    for (size_t p = 0; p < rq.size();) {
        const int n = send(s, rq.data() + p, (int)(rq.size() - p), 0);
        if (n <= 0) break;
        p += (size_t)n;
    }

    std::string raw;
    char buf[16384];
    int n;
    while ((n = recv(s, buf, sizeof buf, 0)) > 0) raw.append(buf, (size_t)n);
    closesocket(s);

    size_t sp = raw.find(' ');
    if (sp != std::string::npos) out.status = atoi(raw.c_str() + sp + 1);
    size_t sep = raw.find("\r\n\r\n");
    if (sep != std::string::npos) {
        out.headers = raw.substr(0, sep);
        out.body = raw.substr(sep + 4);
    }
    return out;
}

static Resp http_call(int port, const std::string& method, const std::string& path, const std::string& body = "", const std::string& extra_hdr = "") {
    std::string h = extra_hdr;
    if (!body.empty() || method == "POST" || method == "PUT") h += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    return http_raw(port, method, path, body, h);
}

static bool pjson(const std::string& s, Json& out) {
    if (!json_validate(s).empty()) return false;
    out = Json::parse(s.data(), s.size());
    return true;
}

static void rm_tree(const std::wstring& dir) {
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            std::wstring p = dir + L"\\" + fd.cFileName;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) rm_tree(p);
            else DeleteFileW(p.c_str());
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(dir.c_str());
}

// ---------------------------------------------------------------------------------------------- backup and restore
static std::string utf8(const std::wstring& w) {
    std::string s((size_t)WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), (int)s.size(), nullptr, nullptr);
    return s;
}
static std::string slurp(const std::wstring& p) {
    std::string t;
    if (FILE* f = _wfopen(p.c_str(), L"rb")) { char b[65536]; for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) t.append(b, n); fclose(f); }
    return t;
}
// every file below a folder with its contents
static std::map<std::wstring, std::string> tree(const std::wstring& dir, const std::wstring& rel = L"") {
    std::map<std::wstring, std::string> m;
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return m;
    do {
        const std::wstring n = fd.cFileName;
        if (n == L"." || n == L"..") continue;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) m.merge(tree(dir + L"\\" + n, rel + n + L"\\"));
        else m[rel + n] = slurp(dir + L"\\" + n);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return m;
}
static Json J(const std::string& s) { return Json::parse(s.data(), s.size()); }
static StoreResult restore(WorkspaceBackup& b, const std::string& file, size_t step = 1000) {
    StoreResult r = b.begin(J(strf("{\"bytes\":%zu}", file.size())));
    if (r.status != 201) return r;
    const std::string id = J(r.body).string_or("id", "");
    for (size_t p = 0; p < file.size(); p += step)
        if (r = b.part(id, p, std::string_view(file).substr(p, step)); r.status != 200) return r;
    return b.finish(id);
}
// a conversation without what a restore changes: file ids become the hash of the contents, other ids the name of the object
static std::string canon(WorkspaceStore& st, const std::string& id) {
    std::string t = st.get_conversation(id).body;
    auto put = [&](const std::string& a, const std::string& b) { if (!a.empty()) for (size_t p = 0; (p = t.find("\"" + a + "\"", p)) != std::string::npos;) t.replace(p, a.size() + 2, "\"" + b + "\""); };
    const Json files = J(st.list_files().body), convs = J(st.list_conversations().body), projs = J(st.list_projects().body);
    for (size_t i = 0; i < files.at("files").size(); i++) { const Json& f = files.at("files").at(i); put(f.string_or("id", ""), "file " + f.string_or("hash", "") + " " + f.string_or("name", "")); }
    for (size_t i = 0; i < convs.at("conversations").size(); i++) { const Json& f = convs.at("conversations").at(i); put(f.string_or("id", ""), "chat " + f.string_or("title", "")); }
    for (size_t i = 0; i < projs.at("projects").size(); i++) { const Json& f = projs.at("projects").at(i); put(f.string_or("id", ""), "project " + f.string_or("name", "")); }
    const Json c = J(t);
    std::string o;
    for (size_t i = 0; i < c.size(); i++) if (c.key(i) != "rev" && c.key(i) != "untrusted") o += c.key(i) + "=" + WorkspaceStore::json_text(c.at(i)) + "\n";
    return o;
}
static void test_backup(const std::wstring& base) {
    printf("[6] backup and restore\n");
    const std::wstring wa = base + L"_bk_a", wb = base + L"_bk_b", wc = base + L"_bk_c";
    for (auto& w : {wa, wb, wc}) rm_tree(w);
    WorkspaceStore a(utf8(wa)), b(utf8(wb));
    // ---- a workspace: branches, a tool result, shared attachments, a fork, a project, an unused upload, a deleted attachment
    std::string bin;
    for (int k = 0; k < 70000; k++) bin += (char)(k * 7 + k / 256);
    auto id_of = [](const StoreResult& r) { CHECK(r.status == 201, "made: %d %s", r.status, r.body.substr(0, 200).c_str()); return J(r.body).string_or("id", ""); };
    const std::string text = id_of(a.upload_file(J("{\"name\":\"notes \\u00e9t\\u00e9.txt\",\"text\":\"caf\\u00e9 \\n<b>&\"}")));
    const std::string img = id_of(a.upload_file(J("{\"name\":\"dot.png\",\"mime_type\":\"image/png\",\"data_base64\":\"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC\"}")));
    static const char* kB = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    for (size_t i = 0; i + 2 < bin.size(); i += 3) { const u32 v = (u32)(u8)bin[i] << 16 | (u32)(u8)bin[i + 1] << 8 | (u8)bin[i + 2]; for (int k = 18; k >= 0; k -= 6) b64 += kB[v >> k & 63]; }
    const std::string raw = id_of(a.upload_file(J("{\"name\":\"data.bin\",\"mime_type\":\"application/x-thing\",\"data_base64\":\"" + b64 + "\"}")));
    const std::string empty = id_of(a.upload_file(J("{\"name\":\"empty.txt\",\"text\":\"\"}")));
    id_of(a.upload_file(J("{\"name\":\"never sent.txt\",\"text\":\"unused\"}")));
    const std::string proj = id_of(a.create_project(J("{\"name\":\"Lab\",\"description\":\"d\",\"system_prompt\":\"Be brief.\",\"color\":\"#16a34a\",\"file_ids\":[\"" + text + "\"]}")));
    const std::string gone = id_of(a.upload_file(J("{\"name\":\"gone.txt\",\"text\":\"gone\"}")));
    const std::string n1 = "{\"id\":\"n_1\",\"role\":\"user\",\"content\":\"look\",\"parent\":null,\"created\":1.5,\"attachments\":[{\"id\":\"" + img + "\",\"name\":\"dot.png\",\"is_image\":true},{\"id\":\"" + raw +
                           "\",\"name\":\"data.bin\"},{\"id\":\"" + gone + "\",\"name\":\"gone.txt\"},{\"id\":\"" + empty + "\",\"name\":\"empty.txt\"}]}";
    const std::string n2 = "{\"id\":\"n_2\",\"role\":\"assistant\",\"content\":\"\",\"reasoning\":\"r\",\"parent\":\"n_1\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"fs_read\",\"arguments\":\"{}\"}}]}";
    const std::string n3 = "{\"id\":\"n_3\",\"role\":\"tool\",\"name\":\"fs_read\",\"tool_call_id\":\"c1\",\"content\":\"the \\\"result\\\"\\n<tag> \\u0001\",\"parent\":\"n_2\",\"untrusted\":[{\"kind\":\"file\",\"source\":\"a.txt\"}]}";
    const std::string n4 = "{\"id\":\"n_4\",\"role\":\"assistant\",\"content\":\"other branch\",\"parent\":\"n_1\",\"recipe\":{\"seed\":9007199254740991,\"temperature\":0.7}}";
    const std::string c1 = id_of(a.create_conversation(J("{\"title\":\"Tree\",\"project_id\":\"" + proj + "\",\"system_prompt\":\"s\",\"pinned\":true,\"active_leaf\":\"n_3\",\"settings\":{\"effort\":\"low\"},\"messages\":[" +
                                                         n1 + "," + n2 + "," + n3 + "],\"nodes\":[" + n1 + "," + n2 + "," + n3 + "," + n4 + "]}")));
    const std::string c2 = id_of(a.create_conversation(J("{\"title\":\"Fork: Tree\",\"messages\":[{\"role\":\"user\",\"content\":\"no ids, as in 1.1\",\"attachments\":[{\"id\":\"" + raw +
                                                         "\"}]}],\"settings\":{\"copy_of\":\"" + c1 + "\"}}")));
    id_of(a.create_conversation(J("{\"title\":\"Copy of a deleted chat\",\"settings\":{\"copy_of\":\"conv_not_there\"}}")));
    CHECK(a.delete_file(gone).status == 200, "an attachment deleted by hand");
    WorkspaceBackup ba(a), bb(b);
    std::string file;
    auto sink = [&](std::string_view s) { file += s; return true; };
    const auto before_a = tree(wa);
    CHECK(ba.write(sink) && file.size() > 90000, "written: %zu bytes", file.size());
    CHECK(tree(wa) == before_a, "a backup changes nothing");
    std::vector<std::string> lines;
    for (size_t p = 0, e; p < file.size() && (e = file.find('\n', p)) != std::string::npos; p = e + 1) lines.push_back(file.substr(p, e - p));
    const Json end = J(lines.back());
    CHECK(end.i64_or("projects", 0) == 1 && end.i64_or("conversations", 0) == 3 && end.i64_or("files", 0) == 4 && end.at("left_out").size() == 0, "%s", lines.back().c_str());
    CHECK(file.find("never sent") == std::string::npos, "an upload that no chat uses is not in it");

    // ---- into an empty folder: the same trees, tool results and attachments, under new ids
    StoreResult r = restore(bb, file);
    CHECK(r.status == 200 && r.body == "{\"projects\":1,\"conversations\":3,\"files\":4}", "restore: %d %s", r.status, r.body.c_str());
    auto titles = [](WorkspaceStore& st) { std::map<std::string, std::vector<std::string>> m; const Json l = J(st.list_conversations().body); for (size_t i = 0; i < l.at("conversations").size(); i++) m[l.at("conversations").at(i).string_or("title", "")].push_back(l.at("conversations").at(i).string_or("id", "")); return m; };
    auto tb = titles(b);
    CHECK(tb.size() == 3 && tb["Tree"].size() == 1, "%zu chats", tb.size());
    const std::string r1 = tb["Tree"].empty() ? "" : tb["Tree"][0], r2 = tb["Fork: Tree"].empty() ? "" : tb["Fork: Tree"][0];
    std::string ca = canon(a, c1), cb = canon(b, r1);
    for (size_t p; (p = ca.find("\"" + gone + "\"")) != std::string::npos;) ca.replace(p, gone.size() + 2, "\"file_missing\"");
    CHECK(!ca.empty() && ca == cb, "the tree is the same:\n%s\n---\n%s", ca.c_str(), cb.c_str());
    CHECK(canon(a, c2) == canon(b, r2), "and the fork, which names its original:\n%s\n---\n%s", canon(a, c2).c_str(), canon(b, r2).c_str());
    CHECK(r1 != c1 && r2 != c2, "new ids");
    CHECK(J(b.get_conversation(tb["Copy of a deleted chat"][0]).body).at("settings").string_or("copy_of", "x").empty(), "a copy of an unknown chat names none");
    const Json pb = J(b.list_projects().body), pa = J(a.list_projects().body);
    CHECK(pb.at("projects").size() == 1 && pb.at("projects").at(0).string_or("system_prompt", "") == "Be brief." && pb.at("projects").at(0).at("file_ids").size() == 1 &&
              pb.at("projects").at(0).i64_or("created_at", 0) == pa.at("projects").at(0).i64_or("created_at", 1), "the project: %s", b.list_projects().body.c_str());
    {
        std::map<std::string, std::string> ha, hb;
        for (auto [st, h] : {std::pair{&a, &ha}, std::pair{&b, &hb}}) {
            const Json l = J(st->list_files().body);
            for (size_t i = 0; i < l.at("files").size(); i++) { const Json& f = l.at("files").at(i); (*h)[f.string_or("name", "")] = f.string_or("hash", "") + f.string_or("mime_type", "") + st->get_file_data(f.string_or("id", "")).body; }
        }
        CHECK(ha.erase("never sent.txt") == 1 && ha == hb && hb.size() == 4, "the attachments, byte for byte (%zu)", hb.size());
    }
    CHECK(taint::tainted(r1) && b.get_conversation(r2).body.find("\"source\":\"backup file\"") != std::string::npos, "a restored chat counts as text from outside");

    // ---- again into the same folder: added, nothing changed
    const auto before = tree(wb);
    r = restore(bb, file, 7777);
    CHECK(r.status == 200, "second restore: %d %s", r.status, r.body.c_str());
    auto after = tree(wb);
    CHECK(after.size() == before.size() + 1 + 3 + 2 * 4, "%zu files, then %zu", before.size(), after.size());
    for (auto& [n, t] : before) CHECK(after.count(n) && after[n] == t, "%s is as it was", utf8(n).c_str());

    // ---- refused, with nothing written
    auto refused = [&](const std::string& name, const std::string& f, const char* says) {
        const auto t0 = tree(wb);
        const StoreResult x = restore(bb, f, 50000);
        CHECK(x.status == 400 && x.body.find(says) != std::string::npos, "%s: %d %s", name.c_str(), x.status, x.body.substr(0, 300).c_str());
        CHECK(tree(wb) == t0, "%s: nothing was written", name.c_str());
    };
    for (size_t cut : {(size_t)1, file.size() / 3, file.size() / 2, file.size() - lines.back().size() - 1, file.size() - 1}) refused(strf("cut at %zu", cut), file.substr(0, cut), "nothing was restored");
    {
        std::string f = file;
        const size_t p = f.find("other branch");
        f[p] = 'O';
        refused("one letter changed", f, "checksum");
        f = file;
        f.erase(0, lines[0].size() + 1);
        refused("without its first line", f, "not a backup");
    }
    refused("a chat export", "{\"format\":\"chonkstream-chat\",\"version\":1,\"messages\":[]}\n", "not a backup");
    refused("any text", "hello\n", "not a backup");
    refused("binary", std::string("PK\x03\x04\0\0\xff\xfe", 8), "not a backup");
    refused("a newer format", "{\"format\":\"chonkstream-backup\",\"version\":2}\n", "another version");
    refused("something after the end", file + "{}\n", "after its end");
    // made on purpose, with a right checksum
    const std::string head = lines[0] + "\n";
    auto seal = [&](const std::string& body, int p, int c, int f) {
        const std::string t = head + body;
        return t + strf("{\"kind\":\"end\",\"projects\":%d,\"conversations\":%d,\"files\":%d,\"left_out\":[],\"sha256\":\"", p, c, f) + mcp::sha256_hex(t.data(), t.size()) + "\"}\n";
    };
    auto conv = [](const std::string& id, const std::string& more) { return "{\"kind\":\"conversation\",\"data\":{\"id\":\"" + id + "\",\"title\":\"t\"" + more + "}}\n"; };
    auto att = [](const std::string& id, const std::string& name, const std::string& b) { return "{\"kind\":\"file\",\"data\":{\"id\":\"" + id + "\",\"name\":\"" + name + "\"},\"base64\":\"" + b + "\"}\n"; };
    refused("counts that do not match", seal(conv("c1", ""), 0, 2, 0), "incomplete");
    refused("an id that is a path", seal(conv("..\\\\..\\\\evil", ""), 0, 1, 0), "bad id");
    refused("a file id that is a path", seal(att("../../evil", "x", ""), 0, 0, 1), "bad id");
    refused("the same id twice", seal(conv("c1", "") + conv("c1", ""), 0, 2, 0), "twice");
    refused("the same file twice", seal(att("f1", "x", "") + att("f1", "x", ""), 0, 0, 2), "twice");
    refused("an unknown entry", seal("{\"kind\":\"program\",\"data\":{\"id\":\"x\"}}\n", 0, 0, 0), "unknown kind");
    refused("an entry without data", seal("{\"kind\":\"conversation\"}\n", 0, 1, 0), "bad id");
    refused("contents that are not base64", seal(att("f1", "x", "!!!!"), 0, 0, 1), "contents");
    refused("a deep nesting", seal(conv("c1", ",\"settings\":" + std::string(100, '[') + std::string(100, ']')), 0, 1, 0), "damaged");
    for (const char* m : {",\"title2\":1,\"messages\":5", ",\"messages\":[5]", ",\"messages\":[{\"content\":5}]", ",\"messages\":[{\"role\":[]}]", ",\"messages\":[{\"attachments\":\"x\"}]",
                          ",\"messages\":[{\"attachments\":[{\"id\":\"..\\\\x\"}]}]", ",\"messages\":[{\"attachments\":[{\"id\":\"a\",\"name\":7}]}]", ",\"messages\":[{\"untrusted\":[{\"kind\":1}]}]", ",\"messages\":[{\"book\":{\"title\":3}}]",
                          ",\"messages\":[{\"retrieval\":{\"index\":3}}]", ",\"messages\":[{\"retrieval\":{\"results\":[null]}}]", ",\"messages\":[{\"review\":{\"content\":5}}]",
                          ",\"messages\":[{\"book\":{\"slices\":[null]}}]", ",\"messages\":[{\"logprobs\":[null]}]", ",\"messages\":[{\"id\":\"a\\\"b\"}]", ",\"project_id\":3", ",\"project_id\":\"../x\"", ",\"system_prompt\":{}", ",\"settings\":[]", ",\"settings\":{\"copy_of\":3}", ",\"pinned\":1",
                          ",\"file_ids\":[3]", ",\"file_ids\":\"x\"", ",\"created_at\":\"x\"", ",\"created_at\":1e30", ",\"updated_at\":-1", ",\"session\":1", ",\"active_leaf\":1", ",\"untrusted\":{}", ",\"nodes\":{}", ",\"nodes\":[{}]",
                          ",\"nodes\":[{\"id\":\"a\",\"parent\":\"b\"},{\"id\":\"b\",\"parent\":\"a\"}]", ",\"nodes\":[{\"id\":\"a\",\"parent\":\"a\"}]", ",\"nodes\":[{\"id\":\"a\"},{\"id\":\"a\"}]"})
        refused(std::string("wrong types ") + m, seal(conv("c1", m), 0, 1, 0), "line 2");
    refused("a project without a name", seal("{\"kind\":\"project\",\"data\":{\"id\":\"p1\"}}\n", 1, 0, 0), "no name");
    // limits
    CHECK(bb.begin(J("{\"bytes\":17179869185}")).status == 413, "over 16 GB");
    for (const char* n : {"{}", "{\"bytes\":0}", "{\"bytes\":-4}", "{\"bytes\":\"9\"}", "{\"bytes\":1.5}"}) CHECK(bb.begin(J(n)).status == 400, "%s", n);
    bb.limits.conversations = 5;
    bb.limits.line = 2000;
    std::string many;
    for (int k = 0; k < 6; k++) many += conv(strf("c%d", k), "");
    refused("too many chats", seal(many, 0, 6, 0), "more than 5");
    refused("a line that is too long", seal(conv("c1", ",\"system_prompt\":\"" + std::string(3000, 'x') + "\""), 0, 1, 0), "too long");
    refused("no line at all", std::string(5000, 'x'), "too long");
    bb.limits = BackupLimits();
    // a failure while writing: what was written before it goes
    {
        std::string ids = "\"f1\"";
        for (int k = 0; k < 300; k++) ids += ",\"f1\"";
        const auto t0 = tree(wb);
        const StoreResult x = restore(bb, seal(att("f1", "x", "QUJD") + conv("c1", "") + "{\"kind\":\"project\",\"data\":{\"id\":\"p1\",\"name\":\"n\",\"file_ids\":[" + ids + "]}}\n", 1, 1, 1));
        CHECK(x.status == 500 && x.body.find("nothing was restored") != std::string::npos && tree(wb) == t0, "taken back: %d %s", x.status, x.body.c_str());
    }
    // a name that is a path is only a name; a chat of the file cannot point at an attachment that is already here
    {
        const std::string mine = J(b.list_files().body).at("files").at(0).string_or("id", "");
        r = restore(bb, seal(att("f1", "..\\\\..\\\\evil.exe", "QUJD") + conv("c1", ",\"messages\":[{\"content\":\"x\",\"attachments\":[{\"id\":\"" + mine + "\"},{\"id\":\"f1\"}]}]"), 0, 1, 1));
        const std::string t = b.get_conversation(titles(b)["t"][0]).body;
        CHECK(r.status == 200 && t.find(mine) == std::string::npos && t.find("file_missing") != std::string::npos, "%d %s", r.status, t.c_str());
        CHECK(b.list_files().body.find("\"name\":\"_..") != std::string::npos && GetFileAttributesW((base + L"\\..\\evil.exe").c_str()) == INVALID_FILE_ATTRIBUTES, "%s", b.list_files().body.substr(0, 300).c_str());
    }

    // ---- a damaged chat does not spoil the backup of the others: it is left out, and the file says so
    {
        const std::string bad = "{\"id\":\"conv_bad\",\"title\":";
        if (FILE* f = _wfopen((wa + L"\\conversations\\conv_bad.json").c_str(), L"wb")) { fwrite(bad.data(), 1, bad.size(), f); fclose(f); }
        file.clear();
        CHECK(ba.write(sink), "written");
        CHECK(file.find("\"left_out\":[{\"kind\":\"conversation\",\"id\":\"conv_bad\",\"reason\":\"the file is damaged\"}]") != std::string::npos, "%s", file.substr(file.rfind("{\"kind\":\"end\"")).c_str());
        WorkspaceStore c(utf8(wc));
        WorkspaceBackup bc(c);
        CHECK(restore(bc, file).status == 200 && titles(c).size() == 3, "and can be restored");
        size_t sent = 0;
        CHECK(!ba.write([&](std::string_view s) { sent += s.size(); return false; }) && sent < 200, "a client that leaves stops it");
        // an unfinished restore leaves nothing once it is dropped, replaced or the server ends
        const auto t0 = tree(wc);
        std::string id = J(bc.begin(J("{\"bytes\":10}")).body).string_or("id", "");
        CHECK(bc.part(id, 0, "12345").status == 200 && tree(wc).size() == t0.size() + 1, "collected");
        CHECK(bc.part(id, 0, "12345").status == 400 && bc.part(id, 5, "123456").status == 400 && bc.part("x", 5, "1").status == 404, "wrong parts");
        CHECK(bc.drop("x").status == 404 && bc.drop(id).status == 200 && tree(wc) == t0 && bc.finish(id).status == 404, "dropped");
        id = J(bc.begin(J("{\"bytes\":10}")).body).string_or("id", "");
        CHECK(bc.part(id, 0, "12345").status == 200 && bc.finish(id).status == 400 && tree(wc) == t0, "finished too early");
        { WorkspaceBackup x(c); CHECK(x.begin(J("{\"bytes\":10}")).status == 201, "begun"); }
        CHECK(tree(wc) == t0, "the server ends");
    }
    for (auto& w : {wa, wb, wc}) rm_tree(w);
}

// ---------------------------------------------------------------------------------------------- large chats, held files, long names
static HANDLE hold(const std::wstring& p) { return CreateFileW(p.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr); }      // shares nothing
static void test_files(const std::wstring& base) {
    printf("[7] chats with very many values, files that another program holds, long names\n");
    const std::wstring w = base + L"_files";
    rm_tree(w);
    WorkspaceStore st(utf8(w));
    WorkspaceBackup bk(st);
    auto id_of = [](const StoreResult& r) { CHECK(r.status == 201, "made: %d %s", r.status, r.body.substr(0, 200).c_str()); return J(r.body).string_or("id", ""); };
    auto parse = [](const std::string& s) { return Json::parse(s.data(), s.size()); };
    const std::string file = id_of(st.upload_file(J("{\"name\":\"a.txt\",\"text\":\"A\"}")));
    const std::string with = "{\"role\":\"user\",\"content\":\"q\",\"attachments\":[{\"id\":\"" + file + "\",\"name\":\"a.txt\"}]}";
    auto there = [&] { return st.get_file_meta(file).status == 200; };

    // just under the limit of 1.3.0: the lists that the server adds made its own file unreadable
    std::string big = "{\"title\":\"big\",\"messages\":[" + with;
    for (int k = 0; k < 20; k++) big += ",{\"role\":\"tool\",\"name\":\"t\",\"content\":\"r\"}";
    big += "],\"settings\":{\"x\":[0";
    for (int k = 0; k < 199900; k++) big += ",1";
    const std::string c1 = id_of(st.create_conversation(parse(big + "]}}")));
    CHECK(J(st.list_conversations().body).at("conversations").size() == 1, "it is in the list");
    CHECK(st.update_conversation(c1, J("{\"title\":\"renamed\"}")).status == 200, "and can be renamed");
    std::string out;
    CHECK(bk.write([&](std::string_view s) { out += s; return true; }) && out.find("\"left_out\":[]") != std::string::npos, "and is in the backup");
    {
        WorkspaceStore other(utf8(w + L"2"));
        WorkspaceBackup bo(other);
        CHECK(restore(bo, out, (size_t)1 << 20).status == 200 && J(other.list_conversations().body).at("conversations").size() == 1, "which can be restored");
        rm_tree(w + L"2");
    }
    // what cannot be read again is not written
    const StoreResult no = st.update_conversation(c1, parse("{\"settings\":{\"x\":" + std::string(70, '[') + std::string(70, ']') + "}}"));
    CHECK(no.status == 413 && no.body.find("too_large") != std::string::npos && J(st.get_conversation(c1).body).string_or("title", "") == "renamed", "a file that could not be read: %d %s", no.status, no.body.substr(0, 200).c_str());

    // a fork is deleted while another program holds the original: the shared attachment stays
    auto fork = [&] { return id_of(st.create_conversation(parse("{\"title\":\"fork\",\"messages\":[" + with + "]}"))); };
    std::string f = fork();
    HANDLE h = hold(w + L"\\conversations\\" + std::wstring(c1.begin(), c1.end()) + L".json");
    CHECK(h != INVALID_HANDLE_VALUE, "held");
    StoreResult r = st.update_conversation(c1, J("{\"title\":\"x\"}"));
    CHECK(r.status == 503 && r.body.find("file_busy") != std::string::npos && st.get_conversation(c1).status == 503, "held is not deleted: %d %s", r.status, r.body.c_str());
    bool all = true;
    CHECK(st.unused_files(INT64_MAX, all).empty() && !all, "nobody knows what is unused");
    out.clear();
    CHECK(bk.write([&](std::string_view s) { out += s; return true; }) && out.find("another program holds the file") != std::string::npos, "the backup says what it left out");
    CHECK(st.delete_conversation(f).body.find("\"files_deleted\":0") != std::string::npos && there(), "the attachment stays");
    CloseHandle(h);
    CHECK(st.update_conversation("conv_none", J("{\"title\":\"x\"}")).status == 404, "a chat that is not there");
    // held for a moment only: nobody notices
    h = hold(w + L"\\conversations\\" + std::wstring(c1.begin(), c1.end()) + L".json");
    std::thread t([&] { Sleep(100); CloseHandle(h); });
    r = st.update_conversation(c1, J("{\"title\":\"after a moment\"}"));
    t.join();
    CHECK(r.status == 200, "after a moment: %d %s", r.status, r.body.substr(0, 200).c_str());
    // the same with a chat whose file is damaged
    f = fork();
    const std::wstring bad = w + L"\\conversations\\conv_bad.json";
    if (FILE* x = _wfopen(bad.c_str(), L"wb")) { fputs("{\"id\":", x); fclose(x); }
    CHECK(st.delete_conversation(f).status == 200 && st.delete_conversation(c1).status == 200 && there(), "a damaged chat: nothing is deleted");
    DeleteFileW(bad.c_str());
    CHECK(st.delete_conversation(fork()).body.find("\"files_deleted\":1") != std::string::npos && !there(), "else the attachment goes with its last chat");

    // names are cut between two characters, and keep their extension
    std::string e, ja;
    for (int k = 0; k < 100; k++) { e += "\xC3\xA9"; ja += "\xE6\x97\xA5"; }
    auto name_of = [&](const std::string& n) { return J(st.upload_file(parse("{\"text\":\"x\",\"name\":\"" + n + "\"}")).body).string_or("name", ""); };
    for (const std::string& n : {name_of(e + ".txt"), name_of(ja + ".docx"), name_of(ja)}) CHECK(n.size() <= 180 && n.size() > 170 && n.find("\xEF\xBF\xBD") == std::string::npos && utf8_valid(n), "%s", n.c_str());
    CHECK(name_of(e + ".txt").ends_with("\xA9.txt") && name_of(ja + ".docx").ends_with("\xA5.docx") && name_of("short.txt") == "short.txt", "extensions");
    const Json c = J(st.create_conversation(parse("{\"title\":\"a" + e + "\",\"messages\":[{\"role\":\"user\",\"content\":\"a" + e + "\"}]}")).body), p = J(st.create_project(parse("{\"name\":\"" + ja + "\"}")).body);
    CHECK(c.string_or("title", "").size() == 199 && p.string_or("name", "").size() == 159 && (c.string_or("title", "") + p.string_or("name", "") + st.list_conversations().body).find("\xEF\xBF\xBD") == std::string::npos,
          "%s %s", c.string_or("title", "").c_str(), p.string_or("name", "").c_str());
    rm_tree(w);
}

int main() {
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    wchar_t tmp[MAX_PATH];
    GetTempPathW(MAX_PATH, tmp);
    std::wstring wdir = std::wstring(tmp) + L"nc_ws_test_" + std::to_wstring(GetCurrentProcessId());
    int n_u8 = WideCharToMultiByte(CP_UTF8, 0, wdir.data(), (int)wdir.size(), nullptr, 0, nullptr, nullptr);
    std::string u8dir((size_t)n_u8, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wdir.data(), (int)wdir.size(), u8dir.data(), n_u8, nullptr, nullptr);
    rm_tree(wdir);

    tools::set_data_dir(u8dir + "\\data");         // the records of text from outside

    VisionMock mock;
    ApiOptions opt;
    opt.http.bind = "127.0.0.1";
    opt.http.port = 0;
    opt.workspace_dir = u8dir;
    opt.api_key = "secret-key";
    opt.token = "token-of-the-test";

    ApiServer srv(mock, opt);
    std::string err = srv.start();
    CHECK(err.empty(), "server start: %s", err.c_str());
    const int P = srv.port();
    std::thread runner([&] { srv.run(); });

    const std::string auth = "Authorization: Bearer secret-key\r\nX-NC-Token: token-of-the-test\r\n";
    Json j;

    // 1. Health & Models advertise vision + workspace; /api/* enforces api_key
    printf("[1] health, models, auth on /api/*\n");
    Resp r = http_call(P, "GET", "/health");
    CHECK(r.status == 200 && pjson(r.body, j) && j.bool_or("vision", false) && j.bool_or("workspace", false),
          "health: %d %s", r.status, r.body.c_str());
    r = http_call(P, "GET", "/api/projects");
    CHECK(r.status == 401, "/api/projects without key -> %d", r.status);
    r = http_call(P, "GET", "/v1/models", "", auth);
    CHECK(r.status == 200 && pjson(r.body, j) && j.at("data").at(0).bool_or("vision", false),
          "/v1/models vision flag: %d %s", r.status, r.body.c_str());

    // 2. Files CRUD + security
    printf("[2] files upload, serve, meta, delete, traversal rejection\n");
    static const char kRedPngB64[] =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    r = http_call(P, "POST", "/api/files",
                  std::string("{\"name\":\"dot.png\",\"mime_type\":\"image/png\",\"data_base64\":\"") + kRedPngB64 + "\"}", auth);
    CHECK(r.status == 201 && pjson(r.body, j) && j.bool_or("is_image", false), "upload png: %d %s", r.status, r.body.c_str());
    std::string img_id = j.string_or("id", "");

    r = http_call(P, "GET", "/api/files/" + img_id, "", auth);
    CHECK(r.status == 200 && r.headers.find("Content-Type: image/png") != std::string::npos &&
          r.headers.find("X-Content-Type-Options: nosniff") != std::string::npos && r.body.size() > 20,
          "get png: %d len=%zu", r.status, r.body.size());

    r = http_call(P, "POST", "/api/files", "{\"name\":\"notes.md\",\"mime_type\":\"text/markdown\",\"text\":\"hello world\"}", auth);
    CHECK(r.status == 201 && pjson(r.body, j) && j.bool_or("is_text", false), "upload text: %d %s", r.status, r.body.c_str());
    std::string txt_id = j.string_or("id", "");

    r = http_call(P, "GET", "/api/files/" + txt_id, "", auth);
    CHECK(r.status == 200 && r.body == "hello world", "get text body: %d '%s'", r.status, r.body.c_str());

    // Path traversal rejected
    r = http_call(P, "GET", "/api/files/..%2Fsecret", "", auth);
    CHECK(r.status == 400 || r.status == 404, "traversal rejected: %d", r.status);
    r = http_call(P, "GET", "/api/projects/..", "", auth);
    CHECK(r.status == 400 || r.status == 404, "project traversal rejected: %d", r.status);

    // 3. Projects CRUD
    printf("[3] projects CRUD & conversation linkage\n");
    r = http_call(P, "POST", "/api/projects",
                  "{\"name\":\"Vision Lab\",\"system_prompt\":\"Be concise.\",\"file_ids\":[\"" + txt_id + "\"]}", auth);
    CHECK(r.status == 201 && pjson(r.body, j), "create project: %d %s", r.status, r.body.c_str());
    std::string proj_id = j.string_or("id", "");

    r = http_call(P, "PUT", "/api/projects/" + proj_id, "{\"name\":\"Vision Lab v2\"}", auth);
    CHECK(r.status == 200 && pjson(r.body, j) && j.string_or("name", "") == "Vision Lab v2" &&
          j.string_or("system_prompt", "") == "Be concise.", "update project: %d %s", r.status, r.body.c_str());

    // 4. Conversations CRUD + project filtering + project delete unassigns
    printf("[4] conversations CRUD & filtering\n");
    r = http_call(P, "POST", "/api/conversations",
                  "{\"title\":\"First chat\",\"project_id\":\"" + proj_id + "\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", auth);
    CHECK(r.status == 201 && pjson(r.body, j), "create conv: %d %s", r.status, r.body.c_str());
    std::string conv_id = j.string_or("id", "");

    r = http_call(P, "GET", "/api/conversations?project_id=" + proj_id, "", auth);
    CHECK(r.status == 200 && pjson(r.body, j) && j.at("conversations").size() == 1, "filter convs: %d %s", r.status, r.body.c_str());

    r = http_call(P, "PUT", "/api/conversations/" + conv_id,
                  "{\"title\":\"Renamed\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello\"}]}", auth);
    CHECK(r.status == 200 && pjson(r.body, j) && j.string_or("title", "") == "Renamed" && j.at("messages").size() == 2,
          "update conv: %d %s", r.status, r.body.c_str());

    // the revision number: a save made from an old version is refused and the file stays as it was
    {
        const std::string path = "/api/conversations/" + conv_id, file = u8dir + "\\conversations\\" + conv_id + ".json";
        auto bytes = [&](const std::string& p) {
            std::string t;
            if (FILE* f = fopen(p.c_str(), "rb")) { char b[4096]; for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) t.append(b, n); fclose(f); }
            return t;
        };
        CHECK(j.i64_or("rev", 0) == 2, "made 1, saved 2: %lld", (long long)j.i64_or("rev", 0));
        r = http_call(P, "PUT", path, "{\"rev\":2,\"messages\":[{\"role\":\"user\",\"content\":\"tab one\"}]}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 3, "save from the current revision: %d %s", r.status, r.body.c_str());
        const std::string before = bytes(file);
        r = http_call(P, "PUT", path, "{\"rev\":2,\"messages\":[{\"role\":\"user\",\"content\":\"tab two\"}]}", auth);
        CHECK(r.status == 409 && r.body.find("\"revision_conflict\"") != std::string::npos, "stale save: %d %s", r.status, r.body.c_str());
        CHECK(!before.empty() && bytes(file) == before, "the file is byte for byte as it was");
        for (const char* bad : {"\"2\"", "-1", "1.5", "true"})
            CHECK(http_call(P, "PUT", path, std::string("{\"rev\":") + bad + ",\"title\":\"x\"}", auth).status == 400, "rev %s", bad);
        // a name, a star or a project from another tab is no conflict
        r = http_call(P, "PUT", path, "{\"title\":\"Renamed\",\"pinned\":true}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 3 && j.bool_or("pinned", false), "labels keep the revision: %s", r.body.c_str());
        // without a number (a script, a page of 1.2) the last save wins, and the others see it
        r = http_call(P, "PUT", path, "{\"messages\":[]}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 4, "no number: %s", r.body.c_str());
        // two saves at the same moment: one of them
        int ok = 0, conflict = 0;
        std::mutex mu;
        std::vector<std::thread> ts;
        for (int k = 0; k < 6; k++)
            ts.emplace_back([&, k] {
                const int st = http_call(P, "PUT", path, strf("{\"rev\":4,\"system_prompt\":\"%d\"}", k), auth).status;
                std::lock_guard<std::mutex> g(mu);
                (st == 200 ? ok : conflict) += st == 200 || st == 409;
            });
        for (auto& t : ts) t.join();
        CHECK(ok == 1 && conflict == 5, "%d saved, %d refused", ok, conflict);
        // a chat written by 1.2 has no number: it opens, and saves from 0
        const std::string old = "{\"id\":\"conv_old\",\"title\":\"Old\",\"project_id\":\"\",\"system_prompt\":\"\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                "\"file_ids\":[],\"settings\":{},\"created_at\":1,\"updated_at\":1}";
        if (FILE* f = fopen((u8dir + "\\conversations\\conv_old.json").c_str(), "wb")) { fwrite(old.data(), 1, old.size(), f); fclose(f); }
        r = http_call(P, "GET", "/api/conversations/conv_old", "", auth);
        CHECK(r.status == 200 && r.body == old, "1.2 file: %d %s", r.status, r.body.c_str());
        r = http_call(P, "PUT", "/api/conversations/conv_old", "{\"rev\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"user\",\"content\":\"2\"}]}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 1 && j.at("messages").size() == 2 && j.i64_or("created_at", 0) == 1, "1.2 file saved: %d %s", r.status, r.body.c_str());
        CHECK(http_call(P, "PUT", "/api/conversations/conv_old", "{\"rev\":0,\"messages\":[]}", auth).status == 409, "and is numbered from there");
        CHECK(http_call(P, "DELETE", "/api/conversations/conv_old", "", auth).status == 200, "delete it");
    }

    // the same for a project and for a prompt: a page that read them earlier cannot bring its old text back, nor delete a file added since
    {
        r = http_call(P, "POST", "/api/files", "{\"name\":\"added.txt\",\"text\":\"added elsewhere\"}", auth);
        CHECK(r.status == 201 && pjson(r.body, j), "file for the project: %d", r.status);
        const std::string fid = j.string_or("id", "");
        r = http_call(P, "POST", "/api/projects", "{\"name\":\"Shared\",\"system_prompt\":\"old\"}", auth);
        CHECK(r.status == 201 && pjson(r.body, j) && j.i64_or("rev", 0) == 1, "a new project has a number: %s", r.body.c_str());
        const std::string path = "/api/projects/" + j.string_or("id", "");
        r = http_call(P, "PUT", path, "{\"rev\":1,\"system_prompt\":\"new\",\"file_ids\":[\"" + fid + "\"]}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 2, "one more: %s", r.body.c_str());
        r = http_call(P, "PUT", path, "{\"rev\":1,\"name\":\"Shared\",\"description\":\"d\",\"system_prompt\":\"old\",\"file_ids\":[]}", auth);
        CHECK(r.status == 409 && r.body.find("\"revision_conflict\"") != std::string::npos, "a stale save of a project: %d %s", r.status, r.body.c_str());
        r = http_call(P, "GET", path, "", auth);
        CHECK(pjson(r.body, j) && j.string_or("system_prompt", "") == "new" && j.at("file_ids").size() == 1, "nothing changed: %s", r.body.c_str());
        CHECK(http_call(P, "GET", "/api/files/" + fid, "", auth).status == 200, "the file is still there");
        CHECK(http_call(P, "PUT", path, "{\"rev\":\"2\"}", auth).status == 400, "a number that is none");
        r = http_call(P, "PUT", path, "{\"description\":\"a script\"}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 3, "without a number: %s", r.body.c_str());
        CHECK(http_call(P, "DELETE", path, "", auth).status == 200, "delete the project");
        r = http_call(P, "POST", "/api/prompts", "{\"name\":\"p\",\"text\":\"old\"}", auth);
        CHECK(r.status == 201 && pjson(r.body, j) && j.i64_or("rev", 0) == 1, "a new prompt: %d %s", r.status, r.body.c_str());
        const std::string pp = "/api/prompts/" + j.string_or("id", "");
        r = http_call(P, "PUT", pp, "{\"rev\":1,\"text\":\"new\"}", auth);
        CHECK(r.status == 200 && pjson(r.body, j) && j.i64_or("rev", 0) == 2, "one more: %s", r.body.c_str());
        CHECK(http_call(P, "PUT", pp, "{\"rev\":1,\"text\":\"old\"}", auth).status == 409, "a stale save of a prompt");
        r = http_call(P, "GET", pp, "", auth);
        CHECK(pjson(r.body, j) && j.string_or("text", "") == "new", "the prompt is as it was: %s", r.body.c_str());
        CHECK(http_call(P, "DELETE", pp, "", auth).status == 200, "delete the prompt");
    }

    r = http_call(P, "DELETE", "/api/projects/" + proj_id, "", auth);
    CHECK(r.status == 200, "delete project: %d", r.status);
    r = http_call(P, "GET", "/api/conversations/" + conv_id, "", auth);
    CHECK(r.status == 200 && pjson(r.body, j) && j.string_or("project_id", "x").empty(),
          "conv unassigned after project delete: %d %s", r.status, r.body.c_str());

    r = http_call(P, "DELETE", "/api/conversations/" + conv_id, "", auth);
    CHECK(r.status == 200, "delete conv: %d", r.status);
    r = http_call(P, "DELETE", "/api/files/" + img_id, "", auth);
    CHECK(r.status == 200, "delete img: %d", r.status);
    // the text file was only used by the deleted project: the store removed it with the project
    r = http_call(P, "DELETE", "/api/files/" + txt_id, "", auth);
    CHECK(r.status == 404, "txt deleted with its project: %d", r.status);

    // 5. Multimodal chat completions (image_url data URL)
    printf("[5] /v1/chat/completions multimodal image_url\n");
    std::string mm_body = std::string("{\"messages\":[{\"role\":\"user\",\"content\":[") +
                          "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + kRedPngB64 + "\"}}," +
                          "{\"type\":\"text\",\"text\":\"describe\"}]}]}";
    r = http_call(P, "POST", "/v1/chat/completions", mm_body, auth);
    CHECK(r.status == 200 && pjson(r.body, j) &&
          j.at("choices").at(0).at("message").at("content").as_string() == "images=1 text=describe",
          "multimodal chat: %d %s", r.status, r.body.c_str());
    {
        std::lock_guard<std::mutex> lk(mock.mu);
        CHECK(mock.last.messages.size() == 1 && mock.last.messages[0].parts.size() == 2 &&
              mock.last.messages[0].parts[0].kind == ContentPart::IMAGE &&
              mock.last.messages[0].parts[0].mime == "image/png" &&
              mock.last.messages[0].parts[0].hash != 0 &&
              mock.last.messages[0].parts[1].kind == ContentPart::TEXT &&
              mock.last.messages[0].parts[1].text == "describe",
              "parsed multimodal ContentParts");
    }

    // Remote URL rejected
    r = http_call(P, "POST", "/v1/chat/completions",
                  "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"http://example.com/x.png\"}}]}]}", auth);
    CHECK(r.status == 400, "remote image URL rejected: %d %s", r.status, r.body.c_str());
    // ---- the interface lane's store additions, called directly (pass-through fields, orphan files, presets, search)
    {
        std::wstring wdir2 = wdir + L"_b";
        rm_tree(wdir2);
        int n2 = WideCharToMultiByte(CP_UTF8, 0, wdir2.data(), (int)wdir2.size(), nullptr, 0, nullptr, nullptr);
        std::string d2((size_t)n2, '\0');
        WideCharToMultiByte(CP_UTF8, 0, wdir2.data(), (int)wdir2.size(), d2.data(), n2, nullptr, nullptr);
        WorkspaceStore st(d2);
        auto J = [](const std::string& s) { return Json::parse(s.data(), s.size()); };
        StoreResult f1 = st.upload_file(J("{\"name\":\"a.txt\",\"text\":\"needle in a haystack\"}"));
        StoreResult f2 = st.upload_file(J("{\"name\":\"b.txt\",\"text\":\"shared\"}"));
        Json jf1, jf2;
        CHECK(f1.status == 201 && pjson(f1.body, jf1) && f2.status == 201 && pjson(f2.body, jf2), "uploads %d %d", f1.status, f2.status);
        const std::string id1 = jf1.string_or("id", ""), id2 = jf2.string_or("id", "");
        std::string cb = "{\"title\":\"T\",\"messages\":[{\"id\":\"n_1\",\"role\":\"user\",\"content\":\"Find the Zebra here\",\"attachments\":[{\"id\":\"" + id1 +
                         "\"},{\"id\":\"" + id2 + "\"}]}],\"nodes\":[{\"id\":\"n_1\",\"parent\":null}],\"active_leaf\":\"n_1\",\"pinned\":true}";
        StoreResult c1 = st.create_conversation(J(cb));
        Json jc;
        CHECK(c1.status == 201 && pjson(c1.body, jc) && jc.bool_or("pinned", false) && jc.string_or("active_leaf", "") == "n_1" &&
                  jc.find("nodes") && jc.find("nodes")->size() == 1, "pass-through fields: %d %s", c1.status, c1.body.c_str());
        const std::string cid = jc.string_or("id", "");
        StoreResult c2 = st.update_conversation(cid, J("{\"title\":\"T2\"}"));
        CHECK(c2.status == 200 && pjson(c2.body, jc) && jc.bool_or("pinned", false) && jc.find("nodes"), "fields kept on update: %s", c2.body.c_str());
        StoreResult c3 = st.update_conversation(cid, J("{\"pinned\":\"yes\"}"));
        CHECK(c3.status == 400, "pinned must be a bool: %d", c3.status);
        // a project keeps b.txt alive
        StoreResult pr = st.create_project(J("{\"name\":\"P\",\"file_ids\":[\"" + id2 + "\"]}"));
        CHECK(pr.status == 201, "project: %d", pr.status);
        StoreResult s1 = st.search("zebra", 50);
        Json js;
        CHECK(s1.status == 200 && pjson(s1.body, js) && js.find("data") && js.find("data")->size() == 1 &&
                  js.find("data")->at(0).string_or("node", "") == "n_1" &&
                  js.find("data")->at(0).string_or("snippet", "").find("<mark>Zebra</mark>") != std::string::npos,
              "search conversation: %s", s1.body.c_str());
        StoreResult s2 = st.search("NEEDLE", 50);
        CHECK(s2.status == 200 && pjson(s2.body, js) && js.find("data")->size() == 1 && js.find("data")->at(0).string_or("kind", "") == "file",
              "search file: %s", s2.body.c_str());
        // accents, letter case and word order do not matter; every word must be there; the marks fall on whole characters
        StoreResult f3 = st.upload_file(J("{\"name\":\"c.txt\",\"text\":\"Le premier \u00c9t\u00e9 : l\u2019\u0153uvre <b>finie</b>, e\u0301t\u00e9\"}"));
        CHECK(f3.status == 201, "upload c.txt %d", f3.status);
        const auto snip = [&](const char* q) {
            Json j;
            const StoreResult s = st.search(q, 50);
            return s.status == 200 && pjson(s.body, j) && j.find("data")->size() == 1 ? j.find("data")->at(0).string_or("snippet", "") : "none: " + s.body;
        };
        const std::string all = snip("ETE premier");
        CHECK(all == "Le <mark>premier</mark> <mark>\u00c9t\u00e9</mark> : l\u2019\u0153uvre &lt;b&gt;finie&lt;/b&gt;, <mark>e\u0301t\u00e9</mark>", "words in any order: %s", all.c_str());
        CHECK(snip("l'oeuvre").find("<mark>l\u2019\u0153uvre</mark>") != std::string::npos, "ligature and apostrophe: %s", snip("l'oeuvre").c_str());
        CHECK(snip("premier \u00e9t\u00e9").find("<mark>premier \u00c9t\u00e9</mark>") != std::string::npos, "the words as typed: %s", snip("premier \u00e9t\u00e9").c_str());
        CHECK(snip("<B> finie").find("<mark>&lt;b&gt;</mark><mark>finie</mark>") != std::string::npos || snip("<B> finie").find("<mark>&lt;b&gt;finie</mark>") != std::string::npos, "markup: %s", snip("<B> finie").c_str());
        CHECK(snip("premier hiver").compare(0, 5, "none:") == 0 && st.search(" ", 50).status == 400, "a missing word, no word");
        CHECK(snip("here z\u00c9bra").find("<mark>Zebra</mark> <mark>here</mark>") != std::string::npos, "conversation: %s", snip("here z\u00c9bra").c_str());
        StoreResult dc = st.delete_conversation(cid);
        CHECK(dc.status == 200 && pjson(dc.body, js) && js.i64_or("files_deleted", -1) == 1, "orphan delete: %s", dc.body.c_str());
        CHECK(st.get_file_meta(id1).status == 404 && st.get_file_meta(id2).status == 200, "a.txt gone, b.txt kept");
        // presets
        StoreResult p1 = st.create_item("presets", J("{\"name\":\"Det\",\"temperature\":0,\"top_p\":1,\"min_p\":0.005,\"top_k\":0,\"seed\":42,\"reasoning_effort\":\"high\",\"max_tokens\":2048,\"max_reasoning_tokens\":null}"));
        Json jp;
        CHECK(p1.status == 201 && pjson(p1.body, jp) && jp.i64_or("seed", 0) == 42, "preset create: %d %s", p1.status, p1.body.c_str());
        StoreResult p2 = st.update_item("presets", jp.string_or("id", ""), J("{\"seed\":null}"));
        CHECK(p2.status == 200 && pjson(p2.body, jp) && jp.find("seed") && jp.find("seed")->is_null() && jp.string_or("name", "") == "Det",
              "preset update: %s", p2.body.c_str());
        CHECK(st.create_item("presets", J("{\"name\":\"x\",\"temperature\":5}")).status == 400, "preset range check");
        // the mark of a limit that the user chose stays with it, and goes with a limit from somebody who does not know the mark
        const std::string pid = jp.string_or("id", "");
        CHECK(st.update_item("presets", pid, J("{\"max_tokens\":2048,\"own_limit\":true}")).body.find("\"own_limit\":true") != std::string::npos &&
              st.update_item("presets", pid, J("{\"seed\":1}")).body.find("\"own_limit\":true") != std::string::npos &&
              st.update_item("presets", pid, J("{\"max_tokens\":2048}")).body.find("own_limit") == std::string::npos, "own_limit");
        CHECK(st.create_item("prompts", J("{\"name\":\"Explain\",\"command\":\"explain-code\",\"text\":\"Explain {{code}}\"}")).status == 201, "prompt create");
        StoreResult pl = st.list_items("presets");
        CHECK(pl.status == 200 && pjson(pl.body, js) && js.find("data")->size() == 1, "preset list: %s", pl.body.c_str());
        CHECK(st.delete_item("presets", jp.string_or("id", "")).status == 200, "preset delete");
        // the hook route is registered and answers through the store pointer
        hooks::workspace() = &st;
        bool found = false;
        for (const hooks::Route& rt : hooks::routes()) {
            if (rt.prefix != "/api/prompts") continue;
            hooks::HttpCall hc;
            hc.method = "GET";
            hc.path = "/api/prompts";
            hooks::HttpReply hr;
            found = rt.fn(hc, hr) && hr.status == 200 && hr.body.find("explain-code") != std::string::npos;
        }
        CHECK(found, "hook route /api/prompts");
        hooks::workspace() = nullptr;
        rm_tree(wdir2);
    }

    test_backup(wdir);
    test_files(wdir);
    {   // the size of a chat with the Uncertainty view on: more than the 200,000 values of the other routes
        std::string v = "{\"title\":\"many\",\"messages\":[],\"settings\":{\"x\":[0";
        for (int k = 0; k < 600000; k++) v += ",1";
        r = http_call(P, "POST", "/api/conversations", v + "]}}", auth);
        CHECK(r.status == 201, "600,000 values: %d %s", r.status, r.body.substr(0, 200).c_str());
        const std::string id = J(r.body).string_or("id", "");
        r = http_call(P, "PUT", "/api/conversations/" + id, v + ",2]}}", auth);
        CHECK(r.status == 200 && http_call(P, "DELETE", "/api/conversations/" + id, "", auth).status == 200, "saved again: %d %s", r.status, r.body.substr(0, 200).c_str());
        for (int k = 0; k < 3500000; k++) v += ",1";
        r = http_call(P, "POST", "/api/conversations", v + "]}}", auth);
        CHECK(r.status == 413 && r.body.find("too_large") != std::string::npos && r.body.find("malformed") == std::string::npos, "too many: %d %s", r.status, r.body.substr(0, 200).c_str());
    }
    // the same through the routes
    {
        r = http_call(P, "POST", "/api/files", "{\"name\":\"big.txt\",\"text\":\"" + std::string(3000000, 'q') + "\"}", auth);
        CHECK(r.status == 201 && pjson(r.body, j), "upload: %d", r.status);
        r = http_call(P, "POST", "/api/conversations", "{\"title\":\"Kept\",\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"attachments\":[{\"id\":\"" + j.string_or("id", "") + "\"}]}]}", auth);
        CHECK(r.status == 201, "chat: %d", r.status);
        const std::string key = "Authorization: Bearer secret-key\r\n";
        CHECK(http_call(P, "GET", "/api/backup", "", key).status == 403 && http_call(P, "POST", "/api/backup/restore", "{\"bytes\":5}", key).status == 403 &&
                  http_call(P, "PUT", "/api/backup/restore/x?offset=0", "", key).status == 403, "the routes are private");
        CHECK(http_call(P, "GET", "/api/backup", "", auth + "Origin: http://example.com\r\n").status == 403 && http_call(P, "POST", "/api/backup", "{}", auth).status == 405, "another site, another method");
        r = http_call(P, "GET", "/api/backup", "", auth);
        CHECK(r.status == 200 && r.headers.find("chunked") != std::string::npos && r.headers.find("attachment; filename=") != std::string::npos, "%d %s", r.status, r.headers.c_str());
        std::string f;                                   // the chunks put together
        for (size_t p = 0; p < r.body.size();) {
            const size_t n = strtoull(r.body.c_str() + p, nullptr, 16), at = r.body.find("\r\n", p) + 2;
            if (!n) break;
            f.append(r.body, at, n);
            p = at + n + 2;
        }
        CHECK(f.size() > 4000000 && f.find("\"kind\":\"end\"") != std::string::npos, "%zu bytes", f.size());
        r = http_call(P, "POST", "/api/backup/restore", strf("{\"bytes\":%zu}", f.size()), auth);
        CHECK(r.status == 201 && pjson(r.body, j), "begin: %d %s", r.status, r.body.c_str());
        const std::string at = "/api/backup/restore/" + j.string_or("id", "");
        auto put = [&](size_t offset, const std::string& data) {
            std::string h = auth + "Content-Type: application/octet-stream\r\nContent-Length: " + std::to_string(data.size()) + "\r\n";
            return http_raw(P, "PUT", at + "?offset=" + std::to_string(offset), data, h);
        };
        CHECK(http_call(P, "PUT", at + "?offset=0", "{}", auth).status == 415, "a part is not JSON");
        CHECK(put(0, f.substr(0, 2500000)).status == 200 && put(1, "x").status == 400 && put(2500000, f.substr(2500000)).status == 200, "parts");
        r = http_call(P, "POST", at, "{}", auth);
        CHECK(r.status == 200 && r.body == "{\"projects\":0,\"conversations\":1,\"files\":1}", "%d %s", r.status, r.body.c_str());
        r = http_call(P, "GET", "/api/conversations", "", auth);
        CHECK(pjson(r.body, j) && j.at("conversations").size() == 2, "two now: %s", r.body.c_str());
        CHECK(http_call(P, "DELETE", at, "", auth).status == 404, "it is over");
        r = http_call(P, "GET", "/health");
        CHECK(r.body.find("\"backup\":") != std::string::npos, "the feature (false here: the store of the hooks was cleared above): %s", r.body.c_str());
    }

    srv.stop();
    runner.join();
    rm_tree(wdir);
    WSACleanup();

    printf("t_workspace: %d checks, %d failed\n", g_checks, g_fail);
    printf("ALL: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
