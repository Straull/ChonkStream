// http_client.cpp - see http_client.h.
#include "http_client.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <mutex>

#include "../tools/settings.h"
#include "../tools/web.h"

namespace nc::mcp {

namespace {
struct WinHttp {
    bool ok = false;
    decltype(&::WinHttpOpen) Open = nullptr;
    decltype(&::WinHttpConnect) Connect = nullptr;
    decltype(&::WinHttpOpenRequest) OpenRequest = nullptr;
    decltype(&::WinHttpSetOption) SetOption = nullptr;
    decltype(&::WinHttpSetTimeouts) SetTimeouts = nullptr;
    decltype(&::WinHttpSendRequest) SendRequest = nullptr;
    decltype(&::WinHttpReceiveResponse) ReceiveResponse = nullptr;
    decltype(&::WinHttpQueryHeaders) QueryHeaders = nullptr;
    decltype(&::WinHttpQueryDataAvailable) QueryDataAvailable = nullptr;
    decltype(&::WinHttpReadData) ReadData = nullptr;
    decltype(&::WinHttpCloseHandle) CloseHandle = nullptr;
};
const WinHttp& winhttp() {
    static WinHttp w;
    static std::once_flag once;
    std::call_once(once, [] {
        wchar_t sys[MAX_PATH];
        UINT n = GetSystemDirectoryW(sys, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return;
        std::wstring p = std::wstring(sys, n) + L"\\winhttp.dll";
        HMODULE m = LoadLibraryExW(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!m) return;
#define NC_WH(field, name) w.field = (decltype(w.field))(void*)GetProcAddress(m, name); if (!w.field) return;
        NC_WH(Open, "WinHttpOpen") NC_WH(Connect, "WinHttpConnect") NC_WH(OpenRequest, "WinHttpOpenRequest")
        NC_WH(SetOption, "WinHttpSetOption") NC_WH(SetTimeouts, "WinHttpSetTimeouts")
        NC_WH(SendRequest, "WinHttpSendRequest") NC_WH(ReceiveResponse, "WinHttpReceiveResponse")
        NC_WH(QueryHeaders, "WinHttpQueryHeaders") NC_WH(QueryDataAvailable, "WinHttpQueryDataAvailable")
        NC_WH(ReadData, "WinHttpReadData") NC_WH(CloseHandle, "WinHttpCloseHandle")
#undef NC_WH
        w.ok = true;
    });
    return w;
}
struct HInet {
    HINTERNET h = nullptr;
    ~HInet() { if (h) winhttp().CloseHandle(h); }
};
std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }

std::wstring header_value(HINTERNET req, DWORD what, const wchar_t* name) {
    const WinHttp& w = winhttp();
    DWORD len = 0;
    w.QueryHeaders(req, what, name, nullptr, &len, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return {};
    std::wstring buf(len / sizeof(wchar_t) + 1, L'\0');
    if (!w.QueryHeaders(req, what, name, buf.data(), &len, WINHTTP_NO_HEADER_INDEX)) return {};
    buf.resize(len / sizeof(wchar_t));
    return buf;
}
} // namespace

const std::string* HttpResponse::header(std::string_view name) const {
    for (auto& [k, v] : headers)
        if (k.size() == name.size() && std::equal(k.begin(), k.end(), name.begin(), [](char a, char b) { return tolower((unsigned char)a) == tolower((unsigned char)b); }))
            return &v;
    return nullptr;
}

bool http_request(const HttpRequest& rq, HttpResponse& rs, std::string& err, const std::function<bool(std::string_view)>& on_data) {
    const WinHttp& w = winhttp();
    if (!w.ok) { err = "WinHTTP is not available on this system"; return false; }
    rs = HttpResponse();
    tools::Url u;
    if (!tools::parse_url(rq.url, u, err)) return false;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, rq.timeout_ms));
    auto left_ms = [&]() -> int {
        auto d = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        return (int)std::max<long long>(1, d);
    };
    HInet ses;
    ses.h = w.Open(L"nc-mcp/1.2", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!ses.h) { err = "WinHttpOpen failed"; return false; }
    int t = left_ms();
    w.SetTimeouts(ses.h, t, t, t, t);
    HInet con;
    con.h = w.Connect(ses.h, tools::widen(u.host).c_str(), (INTERNET_PORT)u.port, 0);
    if (!con.h) { err = "cannot connect to " + u.host; return false; }
    HInet req;
    req.h = w.OpenRequest(con.h, tools::widen(rq.method).c_str(), tools::widen(u.path_query).c_str(), nullptr, WINHTTP_NO_REFERER,
                          WINHTTP_DEFAULT_ACCEPT_TYPES, u.scheme == "https" ? WINHTTP_FLAG_SECURE : 0);
    if (!req.h) { err = "WinHttpOpenRequest failed"; return false; }
    DWORD v = WINHTTP_DISABLE_REDIRECTS;
    w.SetOption(req.h, WINHTTP_OPTION_DISABLE_FEATURE, &v, sizeof v);
    v = WINHTTP_DISABLE_COOKIES;
    w.SetOption(req.h, WINHTTP_OPTION_DISABLE_FEATURE, &v, sizeof v);
    v = WINHTTP_AUTOLOGON_SECURITY_LEVEL_HIGH;
    w.SetOption(req.h, WINHTTP_OPTION_AUTOLOGON_POLICY, &v, sizeof v);
    std::wstring hdrs;
    for (auto& [k, val] : rq.headers) {
        bool bad = false;
        for (char c : k + val) if (c == '\r' || c == '\n') bad = true;
        if (bad) { err = "a header contains a line break"; return false; }
        hdrs += tools::widen(k) + L": " + tools::widen(val) + L"\r\n";
    }
    if (!w.SendRequest(req.h, hdrs.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : hdrs.c_str(), hdrs.empty() ? 0 : (DWORD)-1L,
                       rq.body.empty() ? WINHTTP_NO_REQUEST_DATA : (LPVOID)rq.body.data(), (DWORD)rq.body.size(), (DWORD)rq.body.size(), 0) ||
        !w.ReceiveResponse(req.h, nullptr)) {
        DWORD e = GetLastError();
        err = e == ERROR_WINHTTP_TIMEOUT ? "the request timed out"
            : e == ERROR_WINHTTP_SECURE_FAILURE ? "TLS certificate or handshake failure"
            : e == ERROR_WINHTTP_NAME_NOT_RESOLVED ? "cannot resolve " + u.host
            : e == ERROR_WINHTTP_CANNOT_CONNECT ? "cannot connect to " + u.str()
            : "request failed (WinHTTP error " + std::to_string(e) + ")";
        return false;
    }
    DWORD status = 0, sl = sizeof status;
    w.QueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &sl, WINHTTP_NO_HEADER_INDEX);
    rs.status = (int)status;
    std::string ct = lower(tools::narrow(header_value(req.h, WINHTTP_QUERY_CONTENT_TYPE, WINHTTP_HEADER_NAME_BY_INDEX)));
    rs.content_type = ct.substr(0, ct.find(';'));
    while (!rs.content_type.empty() && rs.content_type.back() == ' ') rs.content_type.pop_back();
    for (auto& name : rq.want_headers) {
        std::wstring wn = tools::widen(name);
        std::wstring val = header_value(req.h, WINHTTP_QUERY_CUSTOM, wn.c_str());
        if (!val.empty()) rs.headers.push_back({name, tools::narrow(val)});
    }
    while (true) {
        if (std::chrono::steady_clock::now() > deadline) { err = "the request timed out"; return false; }
        t = left_ms();
        w.SetTimeouts(ses.h, t, t, t, t);
        w.SetOption(req.h, WINHTTP_OPTION_RECEIVE_TIMEOUT, &t, sizeof t);
        DWORD avail = 0;
        if (!w.QueryDataAvailable(req.h, &avail)) {
            err = GetLastError() == ERROR_WINHTTP_TIMEOUT ? "the request timed out" : "read failed";
            return false;
        }
        if (avail == 0) break;
        std::string piece(avail, '\0');
        DWORD rd = 0;
        if (!w.ReadData(req.h, piece.data(), avail, &rd)) { err = "read failed"; return false; }
        piece.resize(rd);
        if (rs.body.size() < rq.max_bytes) rs.body.append(piece, 0, std::min(piece.size(), rq.max_bytes - rs.body.size()));
        else rs.truncated = true;
        if (on_data && !on_data(piece)) break;
        if (rs.truncated && !on_data) break;
    }
    return true;
}

} // namespace nc::mcp
