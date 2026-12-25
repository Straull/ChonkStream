// Unit test of nc.toml (src/common/config.h): the TOML subset, precedence of the layers, and the errors; and of the data
// folder that `nc config show` and the tools name when none is given (src/common/program_dir.h).
#include <cstdio>
#include <filesystem>

#include "../src/common/config.h"
#include "../src/common/program_dir.h"
#include "../src/tools/settings.h"
using namespace nc;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static config::Options opts() {
    config::Options o;
    o.valued = {"ram-gb", "page", "port", "allow-dir", "rlogs", "pack12", "temp", "data-dir", "config", "profile"};
    o.flags = {"quiet", "show-thinking"};
    return o;
}

static std::string err_of(const std::string& text, const std::string& cmd = "serve", const std::string& prof = "") {
    config::Doc d;
    std::string e = config::parse(text, d);
    if (!e.empty()) return e;
    std::map<std::string, config::Entry> out;
    std::string used;
    return config::resolve(d, "nc.toml", cmd, prof, {}, opts(), out, used);
}

// A copy of this program in a folder named "build" whose path is longer than 1,024 characters: started as "--folders", it answers
// 0 when both rules name the folder above "build".
static int folders_of_this_program() {
    const std::wstring w = program_root();
    return w.size() > 1024 && w.size() < 32000 && w.back() == L'x' && config::root_dir() == tools::narrow(w) &&
           tools::default_data_dir() == config::root_dir() + "\\data" ? 0 : 1;
}
static void test_long_path() {
    namespace fs = std::filesystem;
    wchar_t self[32768];
    self[GetModuleFileNameW(nullptr, self, 32767)] = 0;
    std::error_code ec;
    const fs::path top = L"\\\\?\\" + (fs::temp_directory_path() / (L"nc_long_" + std::to_wstring(GetCurrentProcessId()))).make_preferred().wstring();
    fs::path dir = top;
    for (int i = 0; i < 6; i++) dir /= std::wstring(200, L'x');
    dir /= L"build";
    fs::create_directories(dir, ec);
    const fs::path exe = dir / "t.exe";
    EXPECT(CopyFileW(self, exe.c_str(), FALSE));
    std::wstring line = L"t.exe --folders";
    STARTUPINFOW si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    DWORD code = 99;
    if (CreateProcessW(exe.c_str(), line.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        WaitForSingleObject(pi.hProcess, 60000);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    EXPECT(code == 0);
    fs::remove_all(top, ec);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "--folders")) return folders_of_this_program();
    test_long_path();
    {   // what the command line gave, for options that only the file may give to every command
        std::map<std::string, std::string> kv = {{"config", "off"}, {"temp", "1"}};
        EXPECT(config::apply("serve", kv, opts()) == "" && config::on_command_line("temp") && !config::on_command_line("port"));
    }
    const std::string text =
        "\xEF\xBB\xBF# comment\n"
        "default-profile = \"daily\"\r\n"
        "ram-gb = 12          # top level\n"
        "page = 'web\\chat.html'\n"
        "quiet = true\n"
        "allow-dir = [\"D:/a\", 'D:/b',]\n"
        "rlogs = [\"x\", \"y\"]\n"
        "[serve]\n"
        "port = 8090\n"
        "pack12 = false\n"
        "[profile.daily]\n"
        "ram-gb = 17\n"
        "temp = 0.7\n"
        "[profile.daily.serve]\n"
        "port = +8095\n"
        "quiet = false\n"
        "[profile.small]\n"
        "ram-gb = 8\n";
    config::Doc d;
    EXPECT(config::parse(text, d) == "");
    std::map<std::string, config::Entry> out;
    std::string used;
    // serve with the default profile; the command line wins
    EXPECT(config::resolve(d, "nc.toml", "serve", "", {{"temp", "1.0"}}, opts(), out, used) == "");
    EXPECT(used == "daily");
    EXPECT(out["ram-gb"].value == "17" && out["ram-gb"].source == "profile:daily");
    EXPECT(out["port"].value == "8095" && out["port"].source == "profile:daily");
    EXPECT(out["pack12"].value == "off" && out["pack12"].source == "file");
    EXPECT(out["page"].value == "web\\chat.html");
    EXPECT(out["allow-dir"].value == "D:/a;D:/b");
    EXPECT(out["rlogs"].value == "x,y");
    EXPECT(out["temp"].value == "1.0" && out["temp"].source == "cli");
    EXPECT(!out.count("quiet"));                        // switched off by the profile's serve table
    EXPECT(!out.count("default-profile"));
    // run: no command table; another profile chosen
    EXPECT(config::resolve(d, "nc.toml", "run", "small", {}, opts(), out, used) == "");
    EXPECT(used == "small" && out["ram-gb"].value == "8" && !out.count("port") && out["quiet"].value == "1" && out["quiet"].source == "file");
    // errors
    EXPECT(config::resolve(d, "nc.toml", "run", "nope", {}, opts(), out, used).find("profile \"nope\" is not defined") != std::string::npos);
    EXPECT(err_of("ram-gb = 1\nramgb = 2\n").find("line 2: unknown option \"ramgb\"") != std::string::npos);
    EXPECT(err_of("[serve]\nport = 1\n[serve]\n").find("line 3") != std::string::npos);
    EXPECT(err_of("[server]\nport = 1\n").find("unknown table [server]") != std::string::npos);
    EXPECT(err_of("[profile.a.chat]\n").find("unknown table") != std::string::npos);
    EXPECT(err_of("quiet = 1\n").find("is a switch") != std::string::npos);
    EXPECT(err_of("page = web\n").find("line 1: unsupported value") != std::string::npos);
    EXPECT(err_of("page = \"abc\n").find("unterminated") != std::string::npos);
    EXPECT(err_of("allow-dir = [\"a\",\n").find("close on the line") != std::string::npos);
    EXPECT(err_of("port = 1 2\n").find("unexpected text") != std::string::npos);
    EXPECT(err_of("port = 1\nport = 2\n").find("set twice") != std::string::npos);
    EXPECT(err_of("profile = \"a\"\n").find("command line only") != std::string::npos);
    EXPECT(err_of("[serve]\ndefault-profile = \"a\"\n").find("top level only") != std::string::npos);
    EXPECT(err_of("page = \"C:\\x\"\n").find("unknown escape") != std::string::npos);
    EXPECT(err_of("[[serve]]\n").find("not supported") != std::string::npos);
    EXPECT(err_of("a.b = 1\n").find("dotted keys") != std::string::npos);
    EXPECT(err_of("page = \"\\u00e9\"\n") == "");
    EXPECT(err_of("") == "");
    if (fails) { printf("t_ops_config: %d FAILED\n", fails); return 1; }
    printf("t_ops_config: all passed\n");
    return 0;
}
