// egress_cli.cpp - `nc egress ...`: one fetch, the proxy for a sandboxed program, or the ledger summary.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "egress_cli.h"
#include "egress.h"
#include "egress_text.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace nc::net {

static int usage() {
    fprintf(stderr,
            "usage:\n"
            "  egress fetch <url> [--allow HOST]... [--ask] [--text] [--max-chars N] [--ledger FILE]\n"
            "  egress proxy [--allow HOST]... [--ask] [--ports 80,443] [--client NAME] [--ledger FILE]\n"
            "  egress ledger <FILE> [--conversation ID]\n"
            "Hosts outside --allow are refused, or asked on this console with --ask.\n");
    return 2;
}

static bool console_approve(const EgressAsk& a) {
    fprintf(stderr, "\n[egress] %s %s (client %s)%s\n", a.method.c_str(), a.url.c_str(), a.client.c_str(),
            a.host_allowed ? " - host is allowed, but:" : "");
    for (auto& w : a.warnings) fprintf(stderr, "  warning: %s\n", w.c_str());
    fprintf(stderr, "Allow this request? [y/N] ");
    std::string line;
    if (!std::getline(std::cin, line)) return false;
    return line == "y" || line == "Y" || line == "yes";
}

int egress_command(int argc, char** argv) {
    if (argc < 1) return usage();
    std::string cmd = argv[0];
    std::vector<std::string> pos;
    Policy pol;
    pol.approve = nullptr;
    std::string ledger_path, client = "cli", conversation;
    bool ask = false, text = false;
    size_t max_chars = 40000;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--allow") pol.allowed_hosts.push_back(val());
        else if (a == "--ask") ask = true;
        else if (a == "--text") text = true;
        else if (a == "--max-chars") max_chars = (size_t)strtoull(val().c_str(), nullptr, 10);
        else if (a == "--ledger") ledger_path = val();
        else if (a == "--client") client = val();
        else if (a == "--conversation") conversation = val();
        else if (a == "--ports") {
            pol.ports.clear();
            std::string s = val();
            for (size_t p = 0; p < s.size();) {
                size_t e = s.find(',', p);
                if (e == std::string::npos) e = s.size();
                int port = atoi(s.substr(p, e - p).c_str());
                if (port > 0 && port < 65536) pol.ports.push_back(port);
                p = e + 1;
            }
        } else if (!a.empty() && a[0] == '-') return usage();
        else pos.push_back(a);
    }
    if (ask) pol.approve = console_approve;
    pol.ask_other_hosts = ask;
    std::unique_ptr<Ledger> ledger;
    if (!ledger_path.empty()) ledger.reset(new Ledger(ledger_path));

    if (cmd == "ledger") {
        if (pos.size() != 1) return usage();
        Ledger l(pos[0]);
        printf("%s\n", l.summary_json(conversation).c_str());
        return 0;
    }
    Egress eg(pol, Limits{}, ledger.get());
    if (cmd == "fetch") {
        if (pos.size() != 1) return usage();
        FetchRequest rq;
        rq.url = pos[0];
        rq.client = client;
        FetchResult r = eg.fetch(rq);
        if (!r.ok) { fprintf(stderr, "refused or failed: %s\n", r.error.c_str()); return 1; }
        fprintf(stderr, "status %d, %s, %zu bytes, %d redirect(s), %llu bytes out / %llu in on the wire\n", r.status,
                r.content_type.c_str(), r.body.size(), r.redirects, (unsigned long long)r.bytes_out, (unsigned long long)r.bytes_in);
        if (text) {
            PageText pt = page_text(r, max_chars);
            if (!pt.ok) { fprintf(stderr, "%s\n", pt.why.c_str()); return 1; }
            fwrite(pt.text.data(), 1, pt.text.size(), stdout);
        } else fwrite(r.body.data(), 1, r.body.size(), stdout);
        return 0;
    }
    if (cmd == "proxy") {
        Proxy px(eg);
        std::string why;
        if (!px.start(why)) { fprintf(stderr, "proxy: %s\n", why.c_str()); return 1; }
        std::string tok = px.add_client(client, "", conversation);
        if (tok.empty()) { fprintf(stderr, "proxy: no secure random number available\n"); return 1; }
        printf("%s\n", px.proxy_url(tok).c_str());
        fflush(stdout);
        fprintf(stderr, "proxy running on 127.0.0.1:%d; press Enter to stop\n", px.port());
        std::string line;
        std::getline(std::cin, line);
        px.stop();
        return 0;
    }
    return usage();
}

}  // namespace nc::net
