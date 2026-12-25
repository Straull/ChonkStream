// program_input.cpp - see program_input.h.
#include "program_input.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>

#include "../net/egress_text.h"
#include "settings.h"

namespace nc::tools {

namespace {

bool good_name(const std::string& n) {
    if (n == "question.txt") return true;
    if (n.size() < 9 || n.size() > 10 || n.compare(0, 4, "file") || n.compare(n.size() - 4, 4, ".txt") || n[4] == '0') return false;
    int k = 0;
    for (size_t i = 4; i < n.size() - 4; i++) { if (n[i] < '0' || n[i] > '9') return false; k = k * 10 + (n[i] - '0'); }
    return k >= 1 && k <= (int)kProgramFiles;
}
std::string thousands(size_t n) {
    std::string s = std::to_string(n);
    for (size_t k = s.size(); k > 3;) s.insert(k -= 3, ",");
    return s;
}
unsigned long long started(HANDLE p) {
    FILETIME c, e, k, u;
    return GetProcessTimes(p, &c, &e, &k, &u) ? ((unsigned long long)c.dwHighDateTime << 32) | c.dwLowDateTime : 0;
}
std::wstring hex_w(unsigned v) { wchar_t b[16]; swprintf(b, 16, L"%08x", v); return b; }

} // namespace

bool program_input_parse(const tj::Value& v, ProgramInput& out, std::string& err) {
    out = ProgramInput();
    auto bad = [&](const std::string& e) { err = "\"program\": " + e; return false; };
    if (!v.is_obj()) return bad("must be an object");
    auto integer = [&](const char* k, int64_t lo, int64_t hi, int64_t& to) {
        const tj::Value* x = v.get(k);
        if (!x) return true;
        if (!x->is_num() || !x->is_int || x->i < lo || x->i > hi) return bad(std::string("\"") + k + "\" must be " + std::to_string(lo) + " to " + std::to_string(hi));
        to = x->i;
        return true;
    };
    int64_t left = 0, chars = 4000;
    if (!integer("left", 0, kProgramRuns - 1, left) || !integer("max_chars", 100, 100000, chars)) return false;
    out.left = (int)left;
    out.max_chars = (size_t)chars;
    if (const tj::Value* q = v.get("question")) {
        bool ok = q->is_str() && !q->s.empty() && q->s.size() <= 64;
        if (ok) for (char c : q->s) ok = ok && (isalnum((unsigned char)c) || c == '_' || c == '-');
        if (!ok) return bad("\"question\" must match ^[A-Za-z0-9_-]{1,64}$");
        out.question = q->s;
    }
    const tj::Value* fs = v.get("files");
    if (!fs) return true;
    if (!fs->is_arr()) return bad("\"files\" must be an array");
    if (fs->a.size() > kProgramFiles) return bad("at most " + std::to_string(kProgramFiles) + " files");
    size_t total = 0;
    for (const tj::Value& x : fs->a) {
        const tj::Value* n = x.is_obj() ? x.get("name") : nullptr, * t = x.is_obj() ? x.get("text") : nullptr, * l = x.is_obj() ? x.get("label") : nullptr;
        if (!n || !n->is_str() || !good_name(n->s)) return bad("a file name must be question.txt or file1.txt to file50.txt");
        if (!t || !t->is_str()) return bad(n->s + " needs a \"text\"");
        if (l && (!l->is_str() || tj::utf8_length(l->s) > 200)) return bad("the \"label\" of " + n->s + " must be a string of at most 200 characters");
        for (auto& f : out.files) if (f.name == n->s) return bad(n->s + " is given twice");
        total += t->s.size();
        if (total > kProgramBytes) return bad("the files hold more than 4 MB");
        out.files.push_back({n->s, l ? l->s : "", tj::utf8_sanitize(t->s)});
    }
    return true;
}

std::string program_input_note(const ProgramInput& in) {
    std::string o;
    for (auto& f : in.files) {
        o += o.empty() ? "The program also gets these texts of the chat, read only: " : ", ";
        o += f.name;
        if (!f.label.empty()) o += " = \"" + net::clean_source(f.label) + "\"";
        o += " (" + thousands(tj::utf8_length(f.text)) + " characters)";
    }
    return o.empty() ? o : o + ".";
}

bool program_input_write(const ProgramInput& in, const std::wstring& folder, std::string& err) {
    for (auto& f : in.files) {
        HANDLE h = good_name(f.name) ? CreateFileW((folder + L"\\" + widen(f.name)).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr) : INVALID_HANDLE_VALUE;
        DWORD w = 0;
        bool ok = h != INVALID_HANDLE_VALUE && (f.text.empty() || (WriteFile(h, f.text.data(), (DWORD)f.text.size(), &w, nullptr) && w == f.text.size()));
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        if (!ok) { err = f.name + " could not be written for the program (is the drive full?)"; return false; }
    }
    return true;
}

std::string program_runs_left(int left) {
    return left > 0 ? "[Program runs left for this question: " + std::to_string(left) + ".]" : "[No program runs left for this question: give your answer now.]";
}

std::string program_output_cut(const std::string& s, size_t max_chars) {
    const size_t n = tj::utf8_length(s);
    if (n <= max_chars) return s;
    const size_t head = max_chars * 2 / 3, tail = max_chars - head;
    return s.substr(0, tj::utf8_prefix(s, head)) + "\n[... " + std::to_string(n - max_chars) + " characters left out ...]\n" + s.substr(tj::utf8_prefix(s, n - tail));
}

std::wstring program_run_id(const std::string& call_id) {
    std::wstring tail;
    for (char c : call_id) if (isalnum((unsigned char)c) || c == '_' || c == '-') tail += (wchar_t)c;
    if (tail.size() > 11) tail = tail.substr(tail.size() - 11);
    // at most 40 characters: the broker takes no more
    return L"p-" + hex_w(GetCurrentProcessId()) + L"-" + hex_w((unsigned)started(GetCurrentProcess())) + L"-" + widen(random_id("").substr(0, 8)) + (tail.empty() ? L"" : L"-" + tail);
}

void delete_run_folder(const std::wstring& dir) {
    const DWORD at = GetFileAttributesW(dir.c_str());
    if (dir.size() < 8 || at == INVALID_FILE_ATTRIBUTES) return;
    if (!(at & FILE_ATTRIBUTE_REPARSE_POINT)) {
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileW((dir + L"\\*").c_str(), &fd);
        if (f != INVALID_HANDLE_VALUE) {
            do {
                if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
                const std::wstring p = dir + L"\\" + fd.cFileName;
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(p.c_str(), fd.dwFileAttributes & ~FILE_ATTRIBUTE_READONLY);
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) delete_run_folder(p);
                else for (int k = 0; !DeleteFileW(p.c_str()) && GetLastError() == ERROR_SHARING_VIOLATION && k < 20; k++) Sleep(50);      // a virus scan
            } while (FindNextFileW(f, &fd));
            FindClose(f);
        }
    }
    RemoveDirectoryW(dir.c_str());
}

void program_leftovers_remove(const std::wstring& runs) {
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileW((runs + L"\\p-*").c_str(), &fd);
    if (f == INVALID_HANDLE_VALUE) return;
    do {
        const std::wstring n = fd.cFileName;                // p-<process, 8 hex>-<its start, 8 hex>-...
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || n.size() < 28 || n[10] != L'-' || n[19] != L'-') continue;
        const DWORD pid = (DWORD)wcstoul(n.substr(2, 8).c_str(), nullptr, 16);
        HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        DWORD code = 0;
        const bool runs_still = p ? GetExitCodeProcess(p, &code) && code == STILL_ACTIVE && hex_w((unsigned)started(p)) == n.substr(11, 8) : GetLastError() == ERROR_ACCESS_DENIED;
        if (p) CloseHandle(p);
        if (!runs_still) delete_run_folder(runs + L"\\" + n);
    } while (FindNextFileW(f, &fd));
    FindClose(f);
}

} // namespace nc::tools
