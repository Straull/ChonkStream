// http_client.cpp - see http_client.h. A thin layer over nc::net::Egress.
#include "http_client.h"

#include <algorithm>
#include <cctype>

#include "../net/egress.h"

namespace nc::mcp {

namespace {
std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }
}

const std::string* HttpResponse::header(std::string_view name) const {
    for (auto& [k, v] : headers)
        if (k.size() == name.size() && std::equal(k.begin(), k.end(), name.begin(), [](char a, char b) { return tolower((unsigned char)a) == tolower((unsigned char)b); }))
            return &v;
    return nullptr;
}

bool http_request(const HttpRequest& rq, HttpResponse& rs, std::string& err, const std::function<bool(std::string_view)>& on_data) {
    rs = HttpResponse();
    net::Policy p;
    std::string url;
    if (!net::configured_endpoint(rq.url, p, err, &url)) return false;
    net::Limits lim;
    lim.max_redirects = 0;
    lim.timeout_ms = std::max(1, rq.timeout_ms);
    lim.max_wire_bytes = (uint64_t)rq.max_bytes + (1u << 20);
    lim.max_decoded_bytes = (uint64_t)rq.max_bytes;
    lim.max_request_body = 64ull << 20;          // nc mcp forwards files of up to 32 MB to nc serve
    net::Egress eg(p, lim, rq.ledger);
    net::FetchRequest f;
    f.url = url;
    f.method = rq.method;
    f.body = rq.body;
    f.headers = rq.headers;
    f.want_headers = rq.want_headers;
    f.client = rq.client;
    f.configured_endpoint = true;
    // the status and the content type are filled before the first body byte (the SSE parser of the MCP client needs them)
    auto head = [&rs](const net::FetchResult& h) {
        rs.status = h.status;
        std::string ct = lower(h.content_type);
        rs.content_type = ct.substr(0, ct.find(';'));
        while (!rs.content_type.empty() && rs.content_type.back() == ' ') rs.content_type.pop_back();
        rs.headers = h.headers;
    };
    f.on_head = head;
    if (on_data) f.on_data = on_data;
    net::FetchResult r = eg.fetch(f);
    if (!r.ok) { err = r.error; return false; }
    head(r);
    rs.body = std::move(r.body);
    rs.truncated = r.body_truncated;
    return true;
}

} // namespace nc::mcp
