// remote.h - the lock of nc serve for visitors from other computers. A FIRST LOCK, over plain HTTP: the key and the chats
// cross the network unencrypted, and nothing here makes the engine fit for the public internet (docs/SECURITY-MODEL.md).
//
// The server is OPEN when it was started with --allow-remote. It then needs a good key, and every request is LOCAL or REMOTE:
//   local   the connection comes from this computer (127.x, ::1), its Host names this computer, and no header says that a
//           proxy passed it on for someone else. Nothing changes for it.
//   remote  everything else. The page comes without a token until the key is given, /health says only that the server is there,
//           /v1/* and /metrics need the key, and a route of /api/ also needs the option that opens its family.
// --allow-remote with a loopback --host means: a proxy or a tunnel on this computer brings the visitors. All of them then come
// from 127.0.0.1, the user too, so nobody is local, except a script that has the token of the file of guard.h (which also counts
// when it uses the address of --host).
// A server that is not open refuses a request that a proxy passed on for another computer.
//
// What cannot be seen: a proxy on this computer that adds no header and writes "localhost" in Host, while the server also
// listens on the network. It looks like a program of this computer. Such a proxy needs --host 127.0.0.1 --allow-remote.
#pragma once
#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "guard.h"

namespace nc::remote {

struct Family { unsigned bit; const char* name; const char* what; };      // the option is --remote-<name>
const std::vector<Family>& families();                                    // those that can be opened
std::string names(unsigned bits);                                         // "tools, chats"

struct Options {
    bool open = false;           // --allow-remote
    unsigned opened = 0;         // the families of the --remote-* options
    bool test_network = false;   // tests only: 127.0.0.1 is this computer; 127.0.0.2, 127.0.0.3 ... are other ones
    unsigned closed(bool remote) const { return remote ? ~opened : 0u; }      // guard.h: Family bits
};

// nc serve, before anything else is done. kv: the options. key: from --api-key or NC_API_KEY. "" or the sentence with which the
// server refuses to start.
std::string configure(const std::map<std::string, std::string>& kv, const std::string& host, const std::string& key, Options& o);
std::string key_problem(const std::string& key);                          // "" = good enough for the network
std::string new_key();                                                    // nc newkey: 25 letters and digits, 5 by 5
std::string notice(const std::map<std::string, std::string>& kv, const Options& o);      // a line for the log at the start, or ""

enum class Visitor { Local, Remote, PassedOn };                           // PassedOn: refused, the server is not open
// token: the token of this server start, which no page of a remote visitor holds
Visitor visitor(const http::Request& rq, const std::string& bind, const Options& o, const std::string& token);
bool passed_on(const http::Request& rq);      // a header says that a proxy passed it on for an address that is not of this computer

// A feature of /health as this visitor sees it: false when its family is closed.
bool feature_open(const std::string& name, unsigned closed);
bool health_member_open(const std::string& name, unsigned closed);
std::string access_json(const Options& o, bool remote);                   // "access" of /health: {"remote":..,"opened":[..]}

// Wrong keys of remote visitors. Five are free, then each one doubles a pause during which no key of that address is looked at
// (1 s up to a minute). The same wrong key again is not a new guess. An address without a wrong key for ten minutes is forgotten.
class Tries {
  public:
    using Clock = std::chrono::steady_clock;
    int pause(const std::string& peer, Clock::time_point now = Clock::now());                          // seconds left, 0 = none
    int wrong(const std::string& peer, std::string_view key, Clock::time_point now = Clock::now());    // how many so far; 0 = the same key again
    static std::string address(const std::string& peer);      // without the port; an IPv6 address counts with its /64 network
  private:
    struct Entry { int n = 0; size_t last_key = 0; Clock::time_point last, until; };
    std::mutex mu_;
    std::map<std::string, Entry> m_;
};

} // namespace nc::remote
