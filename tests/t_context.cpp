// t_context.cpp - self-checking test of the reading companion (src/server/reading.*), of the changed-file check
// (freshness.*), and of "forget this" and retention (privacy.*). No GPU, no model. Usage: t_context [scratch folder]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>
#include <string>

#include "common/jsonl.h"
#include "load/json.h"
#include "mcp/pin.h"
#include "runs/jobs.h"
#include "runs/recorder.h"
#include "server/freshness.h"
#include "server/hooks.h"
#include "server/internals.h"
#include "server/privacy.h"
#include "server/reading.h"
#include "server/reqlog.h"
#include "server/sessions.h"
#include "server/store.h"
#include "tools/settings.h"
#include "tools/taint.h"
#include "tools/tjson.h"

using namespace nc;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                              \
    do {                                                           \
        g_checks++;                                                \
        if (!(c)) {                                                \
            g_fail++;                                              \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c); \
            printf(__VA_ARGS__);                                   \
            printf("\n");                                          \
        }                                                          \
    } while (0)

static hooks::HttpReply call(const char* method, const std::string& target, const std::string& body = "{}") {
    hooks::HttpCall c;
    c.method = method;
    const size_t q = target.find('?');
    c.path = target.substr(0, q);
    if (q != std::string::npos) c.query = target.substr(q + 1);
    c.body = body;
    hooks::HttpReply r;
    for (const hooks::Route& rt : hooks::routes())
        if (c.path.compare(0, rt.prefix.size(), rt.prefix) == 0 && (c.path.size() == rt.prefix.size() || c.path[rt.prefix.size()] == '/') && rt.fn(c, r)) return r;
    r.status = 404;
    return r;
}
static bool has(const std::string& s, const char* x) { return s.find(x) != std::string::npos; }
static std::string field(const std::string& json, const char* k) {
    tj::Value v;
    std::string e;
    return tj::parse(json, v, e) ? v.str_or(k, "") : "";
}
static void put_file(const std::string& path, const std::string& text) { tools::atomic_write_file(path, text); }
static std::string sha(const std::string& s) { return mcp::sha256_hex(s.data(), s.size()); }

static HANDLE hold(const std::string& path) { return CreateFileW(tools::widen(path).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr); }

static void test_reading() {
    printf("[reading] chapters, position, the text after it\n");
    std::string body;
    for (int i = 0; i < 40; i++) body += "The road went on through the pines and nobody spoke for a while. ";
    std::string t = "THE LONG ROAD\n\nCONTENTS\n\nChapter 1 ... 3\nChapter 2 ... 9\nChapter 3 ... 14\n\n";
    for (int i = 1; i <= 3; i++) t += "CHAPTER " + std::to_string(i) + "\n\nA Place " + std::to_string(i) + "\n\n" + body + "SECRET" + std::to_string(i) + ".\n\n";
    bool found = false;
    auto ch = reading::find_chapters(t, found);
    CHECK(found && ch.size() == 3 && ch[0].start == 0 && ch[2].title == "CHAPTER 3. A Place 3", "%zu chapters, last \"%s\"", ch.size(), ch.empty() ? "" : ch.back().title.c_str());
    ch = reading::find_chapters("# T\n\n## One\n\n" + body + "\n\n## Two\n\n" + body, found);
    CHECK(found && ch.size() >= 2 && ch.back().title == "Two", "Markdown headings: %zu", ch.size());
    ch = reading::find_chapters("CHAPITRE PREMIER\n\n" + body + "\n\nCHAPITRE II\n\n" + body + "\n\n\xC3\x89pilogue\n\n" + body, found);
    CHECK(found && ch.size() == 3, "French headings: %zu", ch.size());
    std::string plain;
    for (int i = 0; i < 30; i++) plain += body + "\n\n";
    ch = reading::find_chapters(plain, found);
    CHECK(!found && ch.size() >= 4, "no headings: %zu parts", ch.size());
    bool several = false;
    CHECK(reading::find_quote("He said, \xE2\x80\x9CGo  home.\xE2\x80\x9D Then he left.", "said, \"go home", 0, several) == 24 && !several, "a quote with other quotation marks");

    hooks::HttpReply r = call("POST", "/api/books", "{\"title\":\"Road\",\"text\":" + tj::quoted(t) + "}");
    CHECK(r.status == 201 && has(r.body, "\"chapter_count\":3") && has(r.body, "\"title\":null") && !has(r.body, "A Place"), "new book: %d %.300s", r.status, r.body.c_str());
    const std::string id = field(r.body, "id"), b = std::string("/api/books/") + id;
    CHECK(call("GET", b + "/text").body.empty(), "nothing before the reader begins");
    r = call("PUT", b, "{\"finished\":2}");
    CHECK(r.status == 200 && has(r.body, "\"chapters_read\":2") && has(r.body, "A Place 2") && !has(r.body, "A Place 3"), "position: %.300s", r.body.c_str());
    r = call("GET", b + "/text");
    CHECK(has(r.body, "SECRET2") && !has(r.body, "SECRET3") && !has(r.body, "CHAPTER 3"), "the text up to the position");
    r = call("GET", b + "/text?from=0&to=" + std::to_string(t.size()));
    CHECK(r.status == 403 && has(r.body, "after_position") && !has(r.body, "SECRET3"), "the text after it: %d", r.status);
    CHECK(call("PUT", b, "{\"finished\":1}").status == 409 && call("PUT", b, "{\"finished\":1,\"restart\":true}").status == 200, "going back is asked");
    CHECK(call("PUT", b, "{\"after_text\":\"a place 3\"}").status == 200 && has(call("GET", b).body, "\"in_chapter\":3"), "the last words read");
    CHECK(call("PUT", b, "{\"after_text\":\"not in this book\"}").status == 404, "words that are not there");
    {   // another program holds the file: "later", not "there is no such book"
        const HANDLE h = hold(tools::data_dir() + "\\workspace\\books\\" + id + ".json");
        r = call("GET", b);
        CHECK(h != INVALID_HANDLE_VALUE && r.status == 503 && has(r.body, "file_busy") && call("PUT", b, "{\"finished\":3}").status == 503, "a held book: %d %s", r.status, r.body.c_str());
        CHECK(has(call("GET", "/api/books").body, "\"unreadable\":1"), "the list says that one is missing");
        CloseHandle(h);
    }
    CHECK(has(call("GET", "/api/books").body, "\"title\":\"Road\"") && call("DELETE", b).status == 200 && call("GET", b).status == 404, "list, delete");
}

static void test_freshness(const std::string& dir) {
    printf("[freshness] locate, check, read\n");
    const std::string root = dir + "\\docs", inner = root + "\\deep\\proj";
    tools::make_dirs(inner + "\\src");
    put_file(inner + "\\src\\a.c", "int a;\n");
    put_file(inner + "\\src\\b.c", "int b;\n");
    put_file(dir + "\\outside.txt", "private");
    tj::Value s;
    std::string e;
    tj::parse("{\"version\":1,\"enabled\":true,\"folders\":[{\"name\":\"docs\",\"path\":" + tj::quoted(root) + ",\"write\":false}]}", s, e);
    tools::Settings st;
    CHECK(tools::settings_put(s, st, e), "settings: %s", e.c_str());
    const std::string files = "\"files\":[{\"path\":\"src/a.c\",\"sha256\":\"" + sha("int a;\n") + "\",\"size\":7},{\"path\":\"src/b.c\",\"sha256\":\"" + sha("int b;\n") + "\",\"size\":7}]";
    hooks::HttpReply r = call("POST", "/api/context/locate", "{" + files + "}");
    CHECK(has(r.body, "\"folder\":\"docs\",\"sub\":\"deep/proj\""), "locate: %s", r.body.c_str());
    const std::string at = "\"folder\":\"docs\",\"sub\":\"deep/proj\",";
    CHECK(has(call("POST", "/api/context/check", "{" + at + files + "}").body, "\"files\":[]"), "nothing changed");
    put_file(inner + "\\src\\a.c", "int a2;\n");
    DeleteFileA((inner + "\\src\\b.c").c_str());
    r = call("POST", "/api/context/check", "{" + at + files + "}");
    CHECK(has(r.body, "\"path\":\"src/a.c\",\"state\":\"changed\"") && has(r.body, "\"path\":\"src/b.c\",\"state\":\"missing\""), "check: %s", r.body.c_str());
    r = call("POST", "/api/context/read", "{" + at + "\"paths\":[\"src/a.c\",\"../../../outside.txt\"]}");
    CHECK(has(r.body, "int a2;") && !has(r.body, "private"), "read stays in the folder: %s", r.body.c_str());
    CHECK(!has(r.body, "\"bytes\""), "UTF-8 needs no bytes: %s", r.body.c_str());
    put_file(inner + "\\src\\old.txt", "\xE9t\xE9\n");
    r = call("POST", "/api/context/read", "{" + at + "\"paths\":[\"src/old.txt\"]}");
    CHECK(has(r.body, "\"bytes\":\"\xC3\xA9t\xC3\xA9\\n\""), "an older text file comes with its bytes: %s", r.body.c_str());
    CHECK(call("POST", "/api/context/check", "{\"folder\":\"other\"," + files + "}").status == 403, "a folder that is not listed");
}

static void test_forget(const std::string& data) {
    printf("[privacy] forget this, retention\n");
    WorkspaceStore* st = hooks::workspace();
    const std::string CANARY = "The canary sang about lithium at the third window on Tuesday";
    auto parse = [](const std::string& s) { return Json::parse(s.data(), s.size()); };
    const std::string file = field(st->upload_file(parse("{\"name\":\"letter.txt\",\"text\":" + tj::quoted("canary letter: " + CANARY) + "}")).body, "id");
    const std::string msgs = "\"messages\":[{\"id\":\"n_canary01\",\"role\":\"user\",\"content\":" + tj::quoted(CANARY) + ",\"attachments\":[{\"id\":\"" + file +
                             "\",\"name\":\"letter.txt\"}]},{\"id\":\"n_canary02\",\"role\":\"assistant\",\"content\":" + tj::quoted("Answer: " + CANARY) +
                             ",\"recipe\":{\"output_ids_hash\":\"00112233445566aa\"},\"tool_calls\":[{\"id\":\"call_canary\",\"function\":{\"name\":\"fs_read\",\"arguments\":\"{}\"}}]}]";
    const std::string id = field(st->create_conversation(parse("{\"title\":\"Canary\"," + msgs + "}")).body, "id");
    const std::string other = field(st->create_conversation(parse("{\"title\":\"Other\",\"messages\":[{\"id\":\"n_other001\",\"role\":\"user\",\"content\":\"an unrelated question that is long enough to count\"}]}")).body, "id");
    const std::string fork = field(st->create_conversation(parse("{\"title\":\"Fork: Canary\"," + msgs + "}")).body, "id");
    // what the other stores hold: a snapshot with the id, an old one without it, one of another conversation, a cache entry
    SnapshotStore snaps;
    snaps.open(data + "\\sessions", (u64)1 << 30);
    snaps.make_dir();
    PromptCache cache;
    cache.open(data + "\\prompt-cache", (u64)1 << 30, 2);
    auto side = [&](const std::string& path, const std::string& conv, const std::string& answer) {
        SideInfo s;
        s.title = "t";
        s.created = 1000;
        s.conv.conv_id = conv;
        s.conv.msgs.push_back({"user", "q", "", {}});
        s.conv.content = answer;
        s.conv.eos = true;
        put_file(path, "state");
        write_file_atomic(path + ".json", side_json(s, true));
    };
    side(snaps.path("with-id"), id, "x");
    side(snaps.path("old-one"), "", "Answer: " + CANARY);
    side(snaps.path("foreign"), other, "y");
    make_dirs(data + "\\prompt-cache");
    side(cache.path("0123456789abcdef"), id, "z");
    CacheEntry ce;
    ce.key = "0123456789abcdef";
    ce.tokens = 9;
    cache.add(ce);
    RequestLog log;
    CHECK(log.open(data + "\\logs\\requests.jsonl").empty(), "request log");
    log.write("{\"ts\":100.5,\"id\":\"a\",\"conversation\":\"" + id + "\",\"messages\":" + tj::quoted(CANARY) + "}");
    log.write("{\"ts\":100.5,\"id\":\"b\",\"output_ids_hash\":\"00112233445566aa\"}");
    log.write("{\"ts\":4000000000.5,\"id\":\"c\",\"output_ids_hash\":\"ffffffffffffffff\"}");
    put_file(data + "\\tools\\audit.jsonl", "{\"ts\":100.0,\"call_id\":\"call_canary2\",\"conversation_id\":\"" + id + "\",\"arguments\":" + tj::quoted(CANARY) + "}\n{\"ts\":4000000000.0,\"call_id\":\"k\",\"conversation_id\":\"" + other + "\"}\n");
    put_file(data + "\\tools\\egress.jsonl", "{\"ts\":\"2020-01-01T00:00:00.000Z\",\"conversation\":\"" + id + "\",\"host\":\"example.org\"}\n");
    put_file(data + "\\tools\\sandbox.jsonl", "{\"ts\":\"2020-01-01T00:00:00Z\",\"call_id\":\"call_canary2\"}\n{\"call_id\":\"call_other\"}\n");
    // recorded runs: one of the conversation, one of another conversation that begins with the same messages
    runs::open(data, true, 1);
    auto record = [&](const std::string& conv, const std::string& answer, size_t n) {
        ChatRequest q;
        q.conversation = conv;
        q.messages.push_back({"user", "What does the file say?", "", {}});
        if (n > 1) { q.messages.push_back({"assistant", CANARY, "", {}}); q.messages.push_back({"user", "And now?", "", {}}); }
        Usage u;
        u.trace = std::make_shared<RunTrace>();
        runs::recorder().step({q, &u, "chatcmpl-1", "", "chat", "completed", answer, "", "stop", "", {}, "{}", "{}"});
    };
    record(id, CANARY, 1);
    record(id, "Again " + CANARY, 3);
    record(other, "Another answer.", 1);
    std::vector<runs::RunBrief> rb = runs::recorder().briefs();
    CHECK(rb.size() == 2, "%zu runs", rb.size());
    internals::Store rec;                    // recordings of the internals API: of this conversation, and of none
    rec.open(data + "\\internals", (u64)2 << 30);
    rec.add_keeper();
    for (const char* n : {"chatcmpl-0a", "chatcmpl-0b"}) {
        int st_ = 0;
        std::string m;
        auto w = rec.create(n, st_, m);
        CHECK(w != nullptr, "recording: %s", m.c_str());
        if (w) { w->header(internals::header_json({}, n, 5, "m", "", std::string(n) == "chatcmpl-0a" ? id : "")); w->finish(); }
    }
    Sleep(200);                              // the log has a writer thread
    privacy::start(&snaps, &cache, &log);

    {   // the rules of the person are held at the first read: unknown is not "none", and nothing is written over them
        const std::string p = data + "\\retention.json", rules = "\xEF\xBB\xBF{\"days\":{\"snapshot\":3000},\"keep_pinned\":true}";
        put_file(p, rules);
        const HANDLE h = hold(p);
        CHECK(h != INVALID_HANDLE_VALUE && call("GET", "/api/privacy/retention").status == 503 && call("POST", "/api/privacy/retention/run").status == 503 &&
              call("PUT", "/api/privacy/retention", "{\"days\":{\"snapshot\":1}}").status == 503, "held rules");
        CloseHandle(h);
        CHECK(has(call("GET", "/api/privacy/retention").body, "\"snapshot\":3000"), "read when it is free again, with its byte order mark");
        CHECK(call("PUT", "/api/privacy/retention", "{\"days\":{}}").status == 200, "no rules");
    }

    // ---- retention: nothing without rules; a dry run touches nothing
    CHECK(has(call("POST", "/api/privacy/retention/run").body, "\"kinds\":[]"), "no rule, nothing to do");
    hooks::HttpReply r = call("POST", "/api/privacy/retention/run", "{\"dry_run\":true,\"days\":{\"tool_log\":30,\"request_log\":30,\"snapshot\":30}}");
    CHECK(has(r.body, "\"kind\":\"tool_log\",\"count\":3") && has(r.body, "\"kind\":\"request_log\",\"count\":2") && has(r.body, "\"kind\":\"snapshot\",\"count\":3"), "dry run: %s", r.body.c_str());
    CHECK(call("PUT", "/api/privacy/retention", "{\"days\":{\"nonsense\":3}}").status == 400, "an unknown kind");
    for (const char* b : {"{\"dry_run\":\"true\"}", "{\"dry_run\":1}", "{\"dry_run\":null}"}) CHECK(call("POST", "/api/privacy/retention/run", b).status == 400, "a dry run of the wrong type must not delete: %s", b);
    for (const char* b : {"\"delete\":\"no\"", "\"delete\":1", "\"delete\":true,\"skip\":\"snapshot\"", "\"delete\":true,\"skip\":[1]", "\"also\":{}"})
        CHECK(call("POST", "/api/privacy/forget", "{\"conversation\":\"" + id + "\"," + b + "}").status == 400, "%s", b);

    {   // a rule for conversations: the library document that a starred chat started from stays, the one that nobody else needs is named and goes
        const std::string old = "\"updated_at\":1000,\"messages\":[{\"id\":\"n_reader01\",\"role\":\"user\",\"content\":\"a long document to read and to keep in the library\"}]";
        auto make = [&](const std::string& body) {
            const std::string c = field(st->create_conversation(parse("{" + body + "," + old + "}")).body, "id"), p = data + "\\workspace\\conversations\\" + c + ".json";
            std::vector<char> b;                 // the store writes the time of now
            if (!read_file(p, b)) return std::string();
            std::string t(b.begin(), b.end());
            const size_t k = t.find("\"updated_at\":");
            if (k != std::string::npos) t.replace(k + 13, t.find_first_not_of(" 0123456789", k + 13) - k - 13, "1000");
            put_file(p, t);
            return c;
        };
        const std::string reader = make("\"title\":\"Reader\"");
        const std::string starred = make("\"title\":\"Starred\",\"pinned\":true,\"session\":\"shared-book\"");
        side(snaps.path("shared-book"), reader, "x");
        side(snaps.path("own-book"), reader, "y");
        const char* rule = "\"days\":{\"conversation\":30}";
        r = call("POST", "/api/privacy/retention/run", std::string("{\"dry_run\":true,") + rule + "}");
        CHECK(has(r.body, "{\"kind\":\"conversation\",\"count\":1,") && has(r.body, "[\"Reader\"]") && has(r.body, "{\"kind\":\"snapshot\",\"count\":1,"), "the preview names the snapshot: %s", r.body.c_str());
        call("PUT", "/api/privacy/retention", std::string("{") + rule + "}");
        r = call("POST", "/api/privacy/retention/run");
        CHECK(st->get_conversation(reader).status == 404 && st->get_conversation(starred).status == 200 && snaps.exists("shared-book") && !snaps.exists("own-book"), "applied: %s", r.body.c_str());
        call("PUT", "/api/privacy/retention", "{\"days\":{}}");
        bool was = false;
        snaps.remove("shared-book", was);
        st->delete_conversation(starred);
    }

    // ---- the list, then the deletion
    r = call("POST", "/api/privacy/forget", "{\"conversation\":\"" + id + "\"}");
    for (const char* k : {"\"key\":\"snapshot:with-id\"", "\"key\":\"snapshot:old-one\"", "\"key\":\"prompt_cache:0123456789abcdef\"", "\"key\":\"tool_log:lines\"", "\"key\":\"request_log:lines\"",
                          "\"kind\":\"recorder\"", "\"key\":\"internals:chatcmpl-0a\"", "\"kind\":\"outside_text\"", "\"kind\":\"copy\"", "\"kind\":\"conversation\"", "\"detail\":\"letter.txt\""})
        CHECK(has(r.body, k), "the list lacks %s: %s", k, r.body.c_str());
    CHECK(!has(r.body, "foreign") && has(r.body, "\"kind\":\"tool_log\",\"label\":\"\",\"count\":3"), "only its own data: %s", r.body.c_str());
    CHECK(st->get_conversation(id).status == 200, "listing deletes nothing");
    r = call("POST", "/api/privacy/forget", "{\"conversation\":\"" + id + "\",\"delete\":true,\"also\":[\"copy:" + fork + "\"]}");
    CHECK(has(r.body, "\"failed\":[],\"left\":[]"), "deleted: %s", r.body.c_str());
    CHECK(st->get_conversation(id).status == 404 && st->get_conversation(fork).status == 404 && st->get_conversation(other).status == 200, "conversations");
    rb = runs::recorder().briefs();
    CHECK(rb.size() == 1 && rb[0].conversation == other, "recorded runs");
    CHECK(!file_exists(data + "\\internals\\chatcmpl-0a.nci") && file_exists(data + "\\internals\\chatcmpl-0b.nci"), "recordings of the internals API");
    CHECK(!snaps.exists("with-id") && !snaps.exists("old-one") && snaps.exists("foreign") && cache.entries().empty(), "snapshots and cache");
    log.write("{\"ts\":4000000000.5,\"id\":\"j\",\"conversation\":\"job_1\",\"messages\":" + tj::quoted(CANARY) + "}");       // of a fork
    Sleep(200);
    CHECK(privacy::erase_log_lines("job_1").empty(), "the log lines of a job");
    log.write("{\"ts\":4000000000.5,\"id\":\"d\"}");
    Sleep(200);
    log.close();
    // ---- the canary is nowhere in the data folder
    int hits = 0, files = 0;
    std::function<void(const std::string&)> walk = [&](const std::string& d) {
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA((d + "\\*").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) return;
        do {
            const std::string n = fd.cFileName, p = d + "\\" + n;
            if (n == "." || n == "..") continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) { walk(p); continue; }
            std::vector<char> b;
            files++;
            if (read_file(p, b) && std::string(b.begin(), b.end()).find("canary") != std::string::npos) { hits++; printf("  still there: %s\n", p.c_str()); }
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    };
    walk(data);
    CHECK(hits == 0 && files > 3, "%d of %d files hold the canary", hits, files);
    std::vector<char> b;
    CHECK(read_file(data + "\\logs\\requests.jsonl", b) && has(std::string(b.begin(), b.end()), "\"id\":\"c\"") && has(std::string(b.begin(), b.end()), "\"id\":\"d\""), "the other lines of the log stay, and it goes on");
    // ---- rules that are stored
    CHECK(has(call("PUT", "/api/privacy/retention", "{\"days\":{\"snapshot\":30}}").body, "\"snapshot\":30") && has(call("POST", "/api/privacy/retention/run").body, "\"count\":1") && !snaps.exists("foreign"),
          "an applied rule");
    privacy::stop();
}

int main(int argc, char** argv) {
    char tmp[MAX_PATH] = "";
    GetTempPathA(MAX_PATH, tmp);
    const std::string dir = (argc > 1 ? std::string(argv[1]) : std::string(tmp)) + "\\t_context_" + std::to_string(GetCurrentProcessId());
    make_dirs(dir + "\\data");
    tools::set_data_dir(dir + "\\data");
    WorkspaceStore store(dir + "\\data\\workspace");
    hooks::workspace() = &store;
    test_reading();
    test_freshness(dir);
    test_forget(dir + "\\data");
    hooks::workspace() = nullptr;
    printf(g_fail ? "FAILED: %d of %d checks (files in %s)\n" : "ALL: PASS (%d checks failed of %d)\n", g_fail, g_checks, dir.c_str());
    if (!g_fail) system(("rmdir /s /q \"" + dir + "\"").c_str());
    return g_fail ? 1 : 0;
}
