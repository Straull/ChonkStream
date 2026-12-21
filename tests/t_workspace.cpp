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
#include <mutex>
#include <string>
#include <thread>

#include "load/json.h"
#include "server/api.h"
#include "server/hooks.h"
#include "server/store.h"
#include "tools/settings.h"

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

static Resp http_call(int port, const std::string& method, const std::string& path,
                      const std::string& body = "", const std::string& extra_hdr = "") {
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
    if (!body.empty() || method == "POST" || method == "PUT") {
        rq += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    rq += "\r\n" + body;
    send(s, rq.data(), (int)rq.size(), 0);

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

    srv.stop();
    runner.join();
    rm_tree(wdir);
    WSACleanup();

    printf("t_workspace: %d checks, %d failed\n", g_checks, g_fail);
    printf("ALL: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
