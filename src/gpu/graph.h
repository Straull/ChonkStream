// graph.h - runs of kernel launches replayed as one CUDA graph (docs/HOW-IT-WORKS.md "One graph per block").
// Between two kernels of a stream the card idles about 2 us, and the driver now and then cuts a submission in two; inside a graph
// the pause is 0.3 to 0.5 us. While a GraphScope is open on a thread, its launch() calls are HELD (function, sizes and argument bytes
// are copied). Whatever else touches a stream - a copy, an event, a flush, another current stream, a synchronisation, the release of a
// buffer - first submits what is held (graph_cut, called inside cuda.cpp), so the order on every stream is that of the calls.
// The held launches are looked up by their functions: a sequence met for the second time becomes a graph, whose nodes are the same
// kernels, each depending on the one before; later on every argument byte is compared and the nodes that differ are updated (this
// does not touch launches already queued). Sequences too short, too many for one key, or refused by the driver are launched one by one.
// Same kernels, same arguments, same order: no value depends on any of this.
#pragma once
#include "cuda.h"

namespace nc::gpu {

bool graphs_available(std::string* why = nullptr);       // the driver has the graph API; no kernel probe; no earlier failure

// Holds the launches of the calling thread until it ends. key: where in the model the launches are; graph_key() changes it for the
// batches that begin later. on = false, graphs not available, or a scope already open: does nothing.
struct GraphScope {
    bool mine;
    GraphScope(bool on, u32 key);
    ~GraphScope();
    GraphScope(const GraphScope&) = delete;
    GraphScope& operator=(const GraphScope&) = delete;
};
void graph_key(u32 key);
void graph_cut();                                        // submits what is held; the scope stays open
bool graph_open();                                       // launches are being held
struct GraphPause {                                      // launches inside go out one by one
    bool was;
    explicit GraphPause(bool on = true);
    ~GraphPause();
    GraphPause(const GraphPause&) = delete;
    GraphPause& operator=(const GraphPause&) = delete;
};
// A side branch: the launches made while a GraphSide lives depend on the last launch before graph_fork() and on each other, not on
// what the main sequence queued since; the stream goes on when both are done. Launched one by one they come last.
void graph_fork();
struct GraphSide {
    GraphSide();
    ~GraphSide();
    GraphSide(const GraphSide&) = delete;
    GraphSide& operator=(const GraphSide&) = delete;
};

struct GraphTune {
    int min_nodes = 2;                                   // shorter batches are launched one by one
    int max_variants = 24;                               // graphs per key
    int max_graphs = 384;                                // graphs in all: about 48 MB of VRAM. Then the one not launched for longest makes room
    int keep_launches = 10000;                           // unless it was launched this recently (about 400 tokens): then no new one is built
    int fail_at = 0;                                     // tests: the n-th graph built from now on is refused
};
extern GraphTune graph_tune;
struct GraphStats {
    u64 built = 0, launched = 0, nodes = 0, updated = 0; // graphs, their launches, the kernels in these, those with new arguments
    u64 dropped = 0;                                     // graphs that made room for others
    u64 single = 0;                                      // kernels held and then launched one by one
    double build_ms = 0;
};
GraphStats graph_stats();                                // of the process
void graphs_clear(bool forget_refusal = false);          // destroys every graph (their launches in flight still complete)

// ---- between cuda.cpp and graph.cpp
bool graph_take(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args);     // true: held
void launch_now(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args);     // launch() without holding or counting
void check(int cuda_result, const char* what);           // dies on an error
bool kprobe_active();

} // namespace nc::gpu
