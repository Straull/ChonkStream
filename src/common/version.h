// version.h - the version of ChonkStream and the identity of a build (header only).
//
// NC_VERSION is the product version. NC_COMMIT (7 hex digits of the git commit, or "unknown") and NC_DIRTY (0 / 1:
// the working tree had uncommitted changes) are passed by build.ps1 as -D options; without them they read "unknown"
// and 0. The kernel-source hash and the checkpoint identity are only known once the model is loaded: until then they
// read "pending".
//
//   build_json(b)          {"version":"1.2.0-dev","commit":"a1b2c3d","dirty":false,"kernel_hash":"5e6f7a8b9c0d1e2f",
//                           "checkpoint_id":"0123456789abcdef","kv":"fp8","system_fingerprint":"nc-1.2.0-dev-a1b2c3d-5e6f7a8b-fp8"}
//   system_fingerprint(b)  "nc-" + version + "-" + commit + "-" + kernel_hash[0..8) + "-" + kv (the OpenAI field)
//   version_line()         "nc 1.2.0-dev (commit a1b2c3d, clean)" (nc --version, nc version)
#pragma once
#include <string>

#define NC_VERSION "1.2.0-dev"
#ifndef NC_COMMIT
#define NC_COMMIT "unknown"
#endif
#ifndef NC_DIRTY
#define NC_DIRTY 0
#endif

namespace nc {

struct BuildIdentity {
    std::string kernel_hash = "pending";     // 16 hex digits, "pending" while loading, "unknown" when the build has no hash
    std::string checkpoint_id = "pending";   // 16 hex digits (session_identity of the checkpoint)
    std::string kv = "fp8";                  // "fp8" | "fp32"
};

inline std::string build_version() { return NC_VERSION; }
inline std::string build_commit() { const char* c = NC_COMMIT; return (c && *c) ? std::string(c) : std::string("unknown"); }
inline bool build_dirty() { return (NC_DIRTY) != 0; }

inline std::string system_fingerprint(const BuildIdentity& b) {
    return "nc-" + build_version() + "-" + build_commit() + "-" + b.kernel_hash.substr(0, 8) + "-" + b.kv;
}

namespace version_detail {
inline void q(std::string& o, const std::string& s) {      // the values are plain ASCII; anything else is dropped
    o += '"';
    for (char c : s)
        if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') o += c;
    o += '"';
}
} // namespace version_detail

inline std::string build_json(const BuildIdentity& b) {
    using version_detail::q;
    std::string o = "{\"version\":";
    q(o, build_version());
    o += ",\"commit\":";
    q(o, build_commit());
    o += build_dirty() ? ",\"dirty\":true" : ",\"dirty\":false";
    o += ",\"kernel_hash\":";
    q(o, b.kernel_hash);
    o += ",\"checkpoint_id\":";
    q(o, b.checkpoint_id);
    o += ",\"kv\":";
    q(o, b.kv);
    o += ",\"system_fingerprint\":";
    q(o, system_fingerprint(b));
    o += "}";
    return o;
}

inline std::string version_line() {
    const std::string c = build_commit();
    if (c == "unknown") return "nc " + build_version() + " (commit unknown)";
    return "nc " + build_version() + " (commit " + c + (build_dirty() ? ", dirty)" : ", clean)");
}

} // namespace nc
