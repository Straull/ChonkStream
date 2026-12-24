// graph.cpp - see graph.h
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "graph.h"

#include <memory>
#include <mutex>
#include <unordered_map>

namespace nc::gpu {

GraphTune graph_tune;

namespace {
struct NodeParams {                                      // CUDA_KERNEL_NODE_PARAMS_v2: the grid comes before the block
    void* func;
    u32 dim[7];                                          // grid x y z, block x y z, shared bytes
    void** params;
    void* extra;
    void* kern;
    void* ctx;
};
int(__stdcall* pCreate)(void**, unsigned) = nullptr;
int(__stdcall* pAdd)(void**, void*, void* const*, size_t, const NodeParams*) = nullptr;
int(__stdcall* pInst)(void**, void*, unsigned long long) = nullptr;
int(__stdcall* pLaunch)(void*, void*) = nullptr;
int(__stdcall* pSet)(void*, void*, const NodeParams*) = nullptr;
int(__stdcall* pDestroy)(void*) = nullptr;
int(__stdcall* pExDestroy)(void*) = nullptr;
int(__stdcall* pParam)(void*, size_t, size_t*, size_t*) = nullptr;

struct Held {
    Fn f;
    u32 dim[7];
    int dep[3];                                          // the held launches it depends on, -1: none
    bool side, aside;
    u32 a0, n;                                           // arguments: offs[a0 .. a0 + n) in the byte buffer
    u32 b0, b1;                                          // their bytes
};
// about what the driver takes for one (t_graph: 160 graphs of 2, 8, 24 and 96 kernels)
long long graph_bytes(size_t kernels) { return (88ll << 10) + 2400ll * (long long)kernels; }
struct Graph {
    u64 id = 0;                                          // hash of (function, dependency) over the sequence
    void *g = nullptr, *ex = nullptr;                    // null: met once, not built
    std::vector<void*> node;
    std::vector<Held> h;                                 // what every node has now
    std::vector<u8> bytes;
    u64 last = 0;                                        // GraphStats::launched when it was last looked up
    ~Graph();
};
struct Region {
    bool open = false, paused = false, aside = false, behind = false;
    Side side = Side::none;
    u32 key = 0, batch_key = 0;
    std::vector<Held> h;
    std::vector<u32> offs;
    std::vector<u8> bytes;
    u64 id = 0;
    int last = -1, fork = -2;                            // -2: graph_fork() not called in this batch
    int last_side[4] = {-1, -1, -1, -1};                 // the last launch of every branch
    bool join = false, joined = false;                   // the next launch of the main sequence waits for the branches; one did
    u32 n_aside = 0;
};
thread_local Region t_r;

std::mutex g_mu;                                         // the tables below
int g_state = -1;                                        // -1 not looked at yet, 0 not available, 1 available
std::string g_why;
auto& g_sizes = *new std::unordered_map<Fn, std::vector<u32>>();       // argument sizes of a kernel
auto& g_graphs = *new std::unordered_map<u32, std::vector<std::unique_ptr<Graph>>>();       // (never destroyed at exit: the driver may be gone)
GraphStats g_st;
Graph::~Graph() {
    if (ex) {
        pExDestroy(ex);
        device_note(-graph_bytes(node.size()));
        g_st.exist--;
        g_st.bytes -= graph_bytes(node.size());
    }
    if (g) pDestroy(g);
}

bool ready_locked() {
    if (g_state >= 0) return g_state == 1;
    g_state = 0;
    HMODULE cu = GetModuleHandleA("nvcuda.dll");
    if (!cu) { g_state = -1; return false; }
    auto get = [&](const char* n, auto& p) { p = (std::remove_reference_t<decltype(p)>)(void*)GetProcAddress(cu, n); return p != nullptr; };
    bool ok = get("cuGraphCreate", pCreate);
    ok &= get("cuGraphAddKernelNode_v2", pAdd);
    ok &= get("cuGraphInstantiateWithFlags", pInst);
    ok &= get("cuGraphLaunch", pLaunch);
    ok &= get("cuGraphExecKernelNodeSetParams_v2", pSet);
    ok &= get("cuGraphDestroy", pDestroy);
    ok &= get("cuGraphExecDestroy", pExDestroy);
    ok &= get("cuFuncGetParamInfo", pParam);
    if (!ok) g_why = "the driver does not export the graph API";
    else if (kprobe_active()) g_why = "the kernel probe is on";
    else g_state = 1;
    return g_state == 1;
}
const std::vector<u32>& sizes_of(Fn f) {                 // caller holds g_mu
    auto it = g_sizes.find(f);
    if (it != g_sizes.end()) return it->second;
    std::vector<u32> v;
    for (size_t i = 0, o = 0, z = 0; pParam(f, i, &o, &z) == 0; i++) v.push_back((u32)z);
    return g_sizes.emplace(f, std::move(v)).first->second;
}
void reset(Region& r) {
    r.h.clear();
    r.offs.clear();
    r.bytes.clear();
    r.id = 0xCBF29CE484222325ull;
    r.last = -1;
    r.fork = -2;
    for (int& s : r.last_side) s = -1;
    r.join = r.joined = false;
    r.n_aside = 0;
}
void args_of(const Held& h, const Region& r, std::vector<void*>& a) {
    a.resize((size_t)h.n + 1);
    for (u32 i = 0; i < h.n; i++) a[i] = (void*)(r.bytes.data() + r.offs[h.a0 + i]);
}
bool refused(int e, const char* what) {                  // true: graphs are off from now on, the caller launches one by one
    if (!e) return false;
    if (is_device_lost_error(e)) check(e, what);
    g_state = 0;
    g_why = strf("%s failed (CUDA error %d)", what, e);
    fprintf(stderr, "gpu: %s: the kernels are launched one by one from now on\n", g_why.c_str());
    return true;
}
// room for one more graph of n kernels under GraphTune::max_graphs and max_bytes (caller holds g_mu)
bool make_room(size_t n) {
    if (g_st.exist < graph_tune.max_graphs && g_st.bytes + graph_bytes(n) <= graph_tune.max_bytes) return true;
    std::vector<std::unique_ptr<Graph>>* in = nullptr;
    size_t at = 0;
    u64 oldest = ~0ull;
    for (auto& kv : g_graphs)
        for (size_t i = 0; i < kv.second.size(); i++)
            if (kv.second[i]->ex && kv.second[i]->last < oldest) { oldest = kv.second[i]->last; in = &kv.second; at = i; }
    if (!in || oldest + (u64)graph_tune.keep_launches > g_st.launched) return false;
    // (its launches in flight still complete.) What stays is "met once": it becomes a graph again when it is met again
    std::unique_ptr<Graph> met(new Graph());
    met->id = (*in)[at]->id;
    (*in)[at] = std::move(met);
    g_st.dropped++;
    return make_room(n);
}
bool build(Graph& g, const Region& r, std::vector<void*>& a) {
    Timer t;
    if (graph_tune.fail_at > 0 && --graph_tune.fail_at == 0) return !refused(1, "the test's graph");
    if (refused(pCreate(&g.g, 0), "cuGraphCreate")) return false;
    g.node.assign(r.h.size(), nullptr);
    for (size_t i = 0; i < r.h.size(); i++) {
        const Held& h = r.h[i];
        args_of(h, r, a);
        NodeParams p{h.f, {}, a.data(), nullptr, nullptr, nullptr};
        memcpy(p.dim, h.dim, sizeof p.dim);
        void* on[3];
        size_t n = 0;
        for (int d : h.dep) if (d >= 0) on[n++] = g.node[(size_t)d];
        if (refused(pAdd(&g.node[i], g.g, n ? on : nullptr, n, &p), "cuGraphAddKernelNode")) return false;
    }
    void* ex = nullptr;
    if (refused(pInst(&ex, g.g, 0), "cuGraphInstantiateWithFlags")) return false;
    g.ex = ex;
    device_note(graph_bytes(r.h.size()));
    g_st.exist++;
    g_st.bytes += graph_bytes(r.h.size());
    g.h = r.h;
    g.bytes = r.bytes;
    g_st.built++;
    g_st.build_ms += t.ms();
    return true;
}
bool update(Graph& g, const Region& r, std::vector<void*>& a) {
    for (size_t i = 0; i < r.h.size(); i++) {
        const Held& h = r.h[i];
        Held& o = g.h[i];
        if (!memcmp(h.dim, o.dim, sizeof h.dim) && !memcmp(r.bytes.data() + h.b0, g.bytes.data() + h.b0, h.b1 - h.b0)) continue;
        args_of(h, r, a);
        NodeParams p{h.f, {}, a.data(), nullptr, nullptr, nullptr};
        memcpy(p.dim, h.dim, sizeof p.dim);
        if (refused(pSet(g.ex, g.node[i], &p), "cuGraphExecKernelNodeSetParams")) return false;
        memcpy(o.dim, h.dim, sizeof o.dim);
        memcpy(g.bytes.data() + h.b0, r.bytes.data() + h.b0, h.b1 - h.b0);
        g_st.updated++;
    }
    return true;
}
// the graph of the held batch with its arguments, or null
Graph* graph_for(const Region& r, std::vector<void*>& a) {
    if (g_state != 1 || (int)r.h.size() < graph_tune.min_nodes) return nullptr;
    auto& v = g_graphs[r.batch_key];
    Graph* g = nullptr;
    for (auto& p : v) if (p->id == r.id && (p->h.empty() || p->h.size() == r.h.size())) { g = p.get(); break; }
    if (!g) {                                            // the first time: remembered only
        if ((int)v.size() < graph_tune.max_variants) { v.emplace_back(new Graph()); v.back()->id = r.id; }
        return nullptr;
    }
    g->last = g_st.launched;
    if (!g->ex) return make_room(r.h.size()) && build(*g, r, a) ? g : nullptr;
    for (size_t i = 0; i < r.h.size(); i++)              // (equal hashes)
        if (g->h[i].f != r.h[i].f || memcmp(g->h[i].dep, r.h[i].dep, sizeof g->h[i].dep) || g->h[i].b0 != r.h[i].b0 || g->h[i].b1 != r.h[i].b1) return nullptr;
    return update(*g, r, a) ? g : nullptr;
}
} // namespace

bool graphs_available(std::string* why) {
    std::lock_guard<std::mutex> lk(g_mu);
    const bool ok = ready_locked();
    if (why) *why = ok ? "" : g_why;
    return ok;
}
GraphStats graph_stats() { std::lock_guard<std::mutex> lk(g_mu); return g_st; }
void graphs_clear(bool forget_refusal) {
    graph_cut();
    std::lock_guard<std::mutex> lk(g_mu);
    g_graphs.clear();
    if (forget_refusal) g_state = -1;
}

bool graph_take(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    Region& r = t_r;
    if (!r.open || r.paused) return false;
    if (r.h.empty()) r.batch_key = r.key;
    Held h{f, {gx, gy, gz, bx, by, bz, shared_bytes}, {-1, -1, -1}, r.side != Side::none, r.aside, (u32)r.offs.size(), 0, (u32)r.bytes.size(), 0};
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const std::vector<u32>& z = sizes_of(f);
        h.n = (u32)z.size();
        for (u32 i = 0; i < h.n; i++) {
            const size_t o = r.bytes.size();
            r.offs.push_back((u32)o);
            r.bytes.resize(o + ((z[i] + 7u) & ~7u));     // (new bytes are zero: the padding compares equal)
            memcpy(r.bytes.data() + o, args[i], z[i]);
        }
    }
    h.b1 = (u32)r.bytes.size();
    const int me = (int)r.h.size();
    if (r.aside) {
        r.n_aside++;
        if (r.behind) h.dep[0] = r.last;
    } else if (r.side != Side::none) {
        int& s = r.last_side[(int)r.side];
        h.dep[0] = s >= 0 ? s : r.side == Side::fork && r.fork != -2 ? r.fork : r.last;
        s = me;
    } else {
        h.dep[0] = r.last;
        r.last = me;
        if (r.join) {
            int &a = r.last_side[(int)Side::fork], &b = r.last_side[(int)Side::here];
            h.dep[1] = a;
            h.dep[2] = b;
            r.joined |= a >= 0 || b >= 0;
            a = b = -1;
            r.join = false;
        }
    }
    const u64 v[4] = {(u64)(size_t)f, (u64)(u32)h.dep[0], (u64)(u32)h.dep[1], (u64)(u32)h.dep[2]};
    for (u64 x : v) for (int i = 0; i < 64; i += 16) r.id = (r.id ^ (x >> i & 0xFFFF)) * 0x100000001B3ull;
    r.h.push_back(h);
    return true;
}

void graph_cut() {
    Region& r = t_r;
    if (r.h.empty()) return;
    thread_local std::vector<void*> a;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (Graph* g = graph_for(r, a)) {
            if (!refused(pLaunch(g->ex, current_stream()), "cuGraphLaunch")) {
                g_st.launched++;
                g_st.nodes += r.h.size();
                g_st.aside += r.n_aside;
                reset(r);
                return;
            }
        }
        g_st.single += r.h.size() - r.n_aside;
    }
    for (int s = 0; s < (r.joined ? 1 : 2); s++)         // the side branches last: what they wait for may need the host, which waits for the rest
        for (const Held& h : r.h) {
            if (h.aside || (!r.joined && h.side != (s == 1))) continue;
            args_of(h, r, a);
            launch_now(h.f, h.dim[0], h.dim[1], h.dim[2], h.dim[3], h.dim[4], h.dim[5], h.dim[6], a.data());
        }
    reset(r);
}

GraphScope::GraphScope(bool on, u32 key) : mine(on && !t_r.open && graphs_available()) {
    if (!mine) return;
    reset(t_r);
    t_r.open = true;
    t_r.paused = t_r.aside = t_r.behind = false;
    t_r.side = Side::none;
    t_r.key = key;
}
GraphScope::~GraphScope() {
    if (!mine) return;
    graph_cut();
    t_r.open = false;
}
void graph_key(u32 key) { t_r.key = key; }
bool graph_open() { return t_r.open && !t_r.paused; }
GraphPause::GraphPause(bool on) : was(t_r.paused) {
    if (!on || !t_r.open || was) return;
    graph_cut();
    t_r.paused = true;
}
GraphPause::~GraphPause() { t_r.paused = was; }
void graph_fork() { t_r.fork = t_r.last; t_r.last_side[(int)Side::fork] = -1; }
void graph_join() { t_r.join = true; }
GraphSide::GraphSide(Side branch) { t_r.side = branch; t_r.last_side[(int)Side::loose] = -1; }
GraphSide::~GraphSide() { t_r.side = Side::none; }
GraphAside::GraphAside(bool behind) { t_r.aside = true; t_r.behind = behind; }
GraphAside::~GraphAside() { t_r.aside = t_r.behind = false; }

} // namespace nc::gpu
