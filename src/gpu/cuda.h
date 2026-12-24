// cuda.h — minimal CUDA access for the engine, with no CUDA toolkit installed:
//   * the driver API is loaded dynamically from nvcuda.dll (ships with the NVIDIA driver),
//   * kernels are CUDA C++ source strings compiled at run time by NVRTC (nvrtc64_*.dll) for the device's arch.
// One process-wide context on device 0. All launches go to the default stream and are ASYNCHRONOUS:
// nothing waits until sync(), download() or upload() is called (those are the only synchronisation points).
// (Additive, end of this file: streams / events / async copies. A thread may make another stream "current"; the
// functions below then queue on it. Nothing changes for code that never calls set_stream().)
#pragma once
#include "../common/base.h"

namespace nc::gpu {

typedef unsigned long long dptr;   // device pointer (CUdeviceptr)
struct Module;                      // one compiled NVRTC translation unit
typedef void* Fn;                   // CUfunction

// Loads nvcuda.dll + NVRTC and creates the context. nvrtc_dll: full path of nvrtc64_*.dll; if null/empty the
// environment variable NC_NVRTC is used. Dies with a clear message on failure. Idempotent.
void init(const char* nvrtc_dll = nullptr);
bool is_init();

// Driver kernel cache. The driver translates every module's PTX into machine code and keeps the result in a cache folder,
// by default one folder shared by every CUDA program of the account (NVIDIA\ComputeCache in the roaming application data
// folder); other programs can evict the engine's entries from it, and the next load of such a module recompiles it
// (seconds for the ingestion pass).
// set_kernel_cache(), called BEFORE init(), gives init() candidate folders: the first one that can be created and written
// becomes the driver's cache for this process (environment variables CUDA_CACHE_PATH and CUDA_CACHE_MAXSIZE = max_bytes,
// set before nvcuda.dll is loaded), unless the environment already sets CUDA_CACHE_PATH (then nothing is changed) or
// CUDA_CACHE_MAXSIZE (then that size is kept). No candidate, or none usable: the driver's default, exactly as without
// the call. The machine code is the driver's in every case: only where it is kept changes.
void set_kernel_cache(const std::vector<std::string>& candidates, u64 max_bytes);
std::string kernel_cache_dir();     // after init(): the folder chosen by set_kernel_cache, "" = the driver's default
std::string kernel_cache_desc();    // after init(): one line, e.g. "C:\x\kernel-cache (engine folder, limit 512 MB)"
const char* device_name();
// "" or why this card cannot run the engine: the kernels need compute capability 8.0 (__reduce_or_sync, cp.async). init() refuses it
// at once, before the long loading of the model.
inline std::string arch_error(const char* name, int major, int minor) {
    if (major >= 8) return "";
    return strf("this graphics card is too old for ChonkStream: %s has compute capability %d.%d, and 8.0 or higher is needed (GeForce RTX 30 series, "
                "RTX A series, or newer). A newer driver does not help", name, major, minor);
}
int arch();                       // compute capability of the card, major * 10 + minor (12 x 10 = 120 for sm_120)

// Device loss. A sticky CUDA error (launch failure, illegal address, device removed or reset, ...) leaves the context
// unusable: every later call fails too. is_device_lost_error() names those codes. When a handler is installed (nc serve),
// a failing call with such a code calls it instead of dying with exit code 1; the handler must not return (if it does,
// the call dies as before). No handler: unchanged behaviour. The handler is called on the thread that saw the error.
using DeviceLostFn = void (*)(int code, const char* what);
bool is_device_lost_error(int code);
void set_device_lost_handler(DeviceLostFn f);

size_t mem_free();
size_t mem_total();
std::string pci_bus_id();           // of the CUDA device, "" = unknown
u64 device_bytes();                 // device memory this process holds through alloc() and vmm_commit()
void device_note(long long bytes);   // memory the driver takes for this process beside those two (graphs, kernel code: 0 = size not known): counted there too
double device_alloc_ms();           // when it last allocated some (QueryPerformanceCounter, ms)

dptr alloc(size_t bytes);           // dies on OOM; returned memory is NOT zeroed
dptr try_alloc(size_t bytes);       // the same, 0 on OOM
void release(dptr p);
void upload(dptr dst, const void* src, size_t bytes);     // synchronous host -> device
void download(void* dst, dptr src, size_t bytes);         // synchronous device -> host (waits for queued kernels)
void copy(dptr dst, dptr src, size_t bytes);              // device -> device, ordered with the kernels
void fill8(dptr dst, u8 value, size_t bytes);
void sync();                                              // wait for everything queued

void* alloc_pinned(size_t bytes);   // page-locked host memory (faster transfers)
void free_pinned(void* p);
// Page-locks an existing host range for the device (cuMemHostRegister): copies from and to it then need no staging.
// false = the driver refused (nothing is changed). A copy must stay inside ONE registered range. host_unregister() only
// once the copies that use the range are complete, and before the memory is released.
bool host_register(void* p, size_t bytes);
void host_unregister(void* p);

// Compile CUDA C++ source for this device. `defines` are passed as -DNAME=VALUE (give "NAME=VALUE").
// Prints the NVRTC log and dies on a compile error. `name` is only used in diagnostics.
Module* compile(const char* name, const char* source, const std::vector<std::string>& defines = {});
// FNV-1a 64 over every source string given to compile() so far, in compile order (the defines are not part of it):
// identifies the kernel sources of this build once the model is loaded. 0xcbf29ce484222325 before any compile.
#define NC_HAVE_KERNEL_HASH 1
// (compilations of a thread that called use_context() are left out: how far a start-up thread got must not change it)
u64 kernel_source_hash();
// A second thread may compile kernels: it calls use_context() first, which makes the context of init() its own.
void use_context();
// How far such a thread goes. With an empty kernel cache (the first start after an update) a module takes a second or
// more, and the threads would wait for each other: cached_only (the initial rule) stops after 2 s of compilations until
// the rule changes; all; stop: side_wait() and compile() throw SideStopped, and whoever needs the kernel next compiles it.
enum class SideRule { cached_only, all, stop };
struct SideStopped {};
void set_side_rule(SideRule r);
// The place where it stops. A function that keeps a kernel under a lock (or in a static) calls it BEFORE it takes the lock: the
// thread that starts the engine may need that lock, and the rule changes only once it has started. Nothing on other threads.
void side_wait();
Fn function(Module* m, const char* entry);                // extern "C" __global__ entry point

// Queue one kernel launch. `args` is an array of pointers to the argument values, in declaration order
// (driver-API convention: each argument is passed by address, device pointers as dptr, ints as int, ...).
void launch(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args);
u64  launch_count();                // number of launch() calls so far in this process (not thread-safe)
// Kernel probe (measurement only; off unless the environment variable NC_KPROBE=1 is set at the first launch): a timing
// event before and after every launch on the current stream, GPU time and bytes summed per kernel entry point, printed
// to stderr at exit. It never changes a kernel, an argument or the stream order. kprobe_bytes(n): the next launch of the
// calling thread moved about n bytes (weights read), for the per-kernel bandwidth.
void kprobe_bytes(u64 n);

// Convenience: launch(f, grid_x, block_x, a, b, c...) with 1-D grid/block; every argument is taken by reference.
template <class... A> inline void launch1(Fn f, u32 grid, u32 block, A&... a) {
    void* args[] = {(void*)&a...};
    launch(f, grid, 1, 1, block, 1, 1, 0, args);
}

// typed helpers
template <class T> inline dptr alloc_n(size_t n) { return alloc(n * sizeof(T)); }
template <class T> inline void upload_vec(dptr dst, const std::vector<T>& v) { upload(dst, v.data(), v.size() * sizeof(T)); }
template <class T> inline dptr upload_new(const std::vector<T>& v) {
    dptr p = alloc(v.size() * sizeof(T));
    upload(p, v.data(), v.size() * sizeof(T));
    return p;
}
template <class T> inline std::vector<T> download_vec(dptr src, size_t n) {
    std::vector<T> v(n);
    download(v.data(), src, n * sizeof(T));
    return v;
}

} // namespace nc::gpu

// ---------------------------------------------------------------------------------------------------------------------
// Virtual memory management (driver API cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess): a device
// address range is reserved once and backed by physical memory piece by piece, so a buffer can grow while staying ONE
// contiguous range for the kernels. Sizes and addresses are multiples of vmm_granularity().
// Added for the attention caches (src/gpu/attn); nothing above depends on it.
namespace nc::gpu {
bool   vmm_available();                              // the driver exports the API and the device supports it
size_t vmm_granularity();                            // minimum allocation / mapping granularity in bytes (0 if unavailable)
dptr   vmm_reserve(size_t bytes);                    // address space only (no memory); dies on failure
void   vmm_unreserve(dptr p, size_t bytes);          // every mapping inside must have been removed with vmm_decommit
// Creates `bytes` of device memory and maps it read-write at address p (inside a reservation). Returns an opaque
// handle, or 0 if the driver could not provide the memory (then nothing is mapped). The memory is NOT zeroed.
// Does not disturb earlier mappings: kernels already queued keep running on them.
u64    vmm_commit(dptr p, size_t bytes);
// Unmaps and releases a vmm_commit. Kernels that may still touch the range must have finished (call sync() first).
void   vmm_decommit(dptr p, size_t bytes, u64 handle);
} // namespace nc::gpu

// ---------------------------------------------------------------------------------------------------------------------
// STREAMS, EVENTS, ASYNCHRONOUS COPIES, HOST-MAPPED MEMORY (measured on the development machine, tested by tests/t_stream).
//
// The current stream. Every thread has a "current stream", initially the DEFAULT stream (Stream 0 = the legacy NULL
// stream of the context, exactly what the functions above have always used). launch() / launch1(), copy() and fill8()
// queue on the calling thread's current stream; upload() and download() keep their synchronous contract but are
// ordered on the current stream:
//   * current stream == 0 (default): the functions above issue exactly the same driver calls as before (no change).
//   * current stream == s != 0: launch -> cuLaunchKernel on s; copy -> cuMemcpyDtoDAsync on s; fill8 -> cuMemsetD8Async
//     on s; upload -> cuMemcpyHtoDAsync on s + cuStreamSynchronize(s) (returns when the copy AND everything queued on s
//     before it are done; the source buffer may be reused at once); download -> cuMemcpyDtoHAsync on s +
//     cuStreamSynchronize(s) (waits for everything queued on s before it: the contract "waits for queued kernels" holds
//     for the kernels of the current stream, NOT for those of other streams: use an event or sync() for those).
//   sync() still waits for every stream of the context.
// So module code (linear, gdp, attn, expert) runs unchanged on whichever stream the engine makes current.
//
// Ordering guarantees (CUDA semantics, and what was measured on the development machine):
//   * Work queued on ONE stream executes in queue order, each operation seeing the complete results of the earlier
//     ones (kernels, copies, memsets, event records, stream waits).
//   * Streams made by stream_create(non_blocking = true) (the default) have NO implicit ordering with the default
//     stream nor with each other: order them with record() + stream_wait(). A stream made with non_blocking = false
//     is a "blocking" stream: the legacy default stream waits for all its earlier work and it waits for the default
//     stream's earlier work (implicit serialisation; this kills concurrency with the default stream).
//   * record(e, s) captures the work queued on s so far; event_done(e) / event_wait(e) / event_spin(e) return true /
//     return when that work is complete, and its device memory writes (including the device->host copies queued on
//     s before the record) are visible to the host. stream_wait(s2, e) makes LATER work of s2 wait for it (on the
//     device, the host does not block). Re-recording an event replaces what it captures; an event never recorded counts
//     as complete.
//     ORDER OF THE CALLS: stream_wait(s2, e) refers to the record() made BEFORE it is called (CUDA: "the most recent
//     host call to cuEventRecord"). Call record() first, then stream_wait(); a stream_wait() on an event that is
//     recorded only afterwards guarantees NOTHING (on this driver the dependent work happened to wait in
//     tests/t_stream, because of the submission rule below, not because of the event). A later re-record of e does not
//     change what an earlier stream_wait() waits for (tested).
//   * The default stream and the synchronous calls: download() / upload() / copy() / fill8() with the default stream
//     current are only ordered with the DEFAULT stream's work (and with blocking streams). They do NOT wait for the
//     kernels of a non-blocking stream: before reading on the default stream what another stream writes, use an event
//     (event_wait / event_spin), stream_sync() or sync(). (On this driver such a download happened to wait in
//     tests/t_stream; nothing in CUDA guarantees it.) release() of a buffer waits for the queued kernels of every
//     stream (measured: tests/t_stream --probe-free), free_pinned() must only be called once the copies that use the
//     buffer are known to be complete.
//   * stream_destroy() does NOT wait: it returns at once and the stream's queued work still completes (tested).
//   * upload_async / download_async are ordered on their stream like a kernel. The host buffer must stay valid and
//     (upload) unchanged / (download) unread until the copy is known to be complete (an event recorded after it, or a
//     stream synchronisation). With pageable host memory the driver may stage and partially synchronise; use pinned
//     memory (alloc_pinned / alloc_mapped) for truly asynchronous copies.
//     Measured (tests/t_stream, 3 KB behind a running 7 ms kernel): upload() blocks until that kernel is done (7.3 ms,
//     on the default stream as on a created one: it is a real synchronisation point, the engine's "sync B");
//     upload_async returns in 5 us from pageable memory (staged by the driver) and 7-9 us from pinned memory.
//   * WDDM submission: the driver buffers queued work in user mode and submits it at a blocking call, at a query
//     (flush(), stream_done(), event_done()) or when its buffer fills. A stream whose work must start while the host
//     does something else must be flushed. event_spin() queries, so it also submits.
//   * WDDM, NO OVERTAKING BETWEEN SUBMISSIONS (measured on an RTX 5070 Ti): the work
//     of two streams overlaps on the GPU only when both were queued before the SAME submission (one flush / blocking
//     call). Work submitted later, on ANY other stream (non-blocking or default, whatever its priority), did not start
//     before the work submitted earlier had finished: 0 of 40 times for a 0.05 ms kernel behind a 4.3 ms one, 0 of 200
//     for the router mat-vec behind the mixer mat-vec. A flush is a submission of everything queued on every stream.
//     So a second stream cannot be used to let "urgent" work pass work that is already running, and stream priorities
//     have no effect across submissions. Within one submission two memory-bound kernels share the bandwidth (router
//     mat-vec: 24 us alone, 85 us next to the mixer mat-vec; both: 172 us against 170 us on one stream): no throughput
//     gain either. This is driver behaviour, not a CUDA guarantee: code must stay CORRECT without it (events).
//   * Host-mapped memory (alloc_mapped): the same physical pages are seen by the host at `host` and by kernels at `dev`.
//     A kernel's writes become visible to the host after the kernel completes (or earlier with __threadfence_system()
//     followed by a flag write the host polls, see small.h); host writes made before a launch is QUEUED are seen by
//     that kernel. No copy command is involved.
namespace nc::gpu {
typedef void* Stream;     // CUstream; 0 = the default (legacy NULL) stream
typedef void* Event;      // CUevent

Stream stream_create(bool non_blocking = true, int priority = 0);   // priority: lower number = higher priority (clamped
                                                                     // to the device range, see stream_priority_range)
void   stream_destroy(Stream s);                                     // returns at once; its queued work still completes.
                                                                     // If s is the calling thread's current stream, the
                                                                     // default stream becomes current (other threads: no)
void   stream_priority_range(int* least, int* greatest);             // e.g. 0 / -5: greatest is the numerically lowest
Stream current_stream();                                             // of the calling thread
void   set_stream(Stream s);                                         // of the calling thread
struct StreamScope {                                                 // RAII: makes s current, restores the previous one
    Stream prev;
    explicit StreamScope(Stream s) : prev(current_stream()) { set_stream(s); }
    ~StreamScope() { set_stream(prev); }
    StreamScope(const StreamScope&) = delete;
    StreamScope& operator=(const StreamScope&) = delete;
};
void stream_sync(Stream s);                  // blocking: everything queued on s is complete
bool stream_done(Stream s);                  // non-blocking query (submits the queued work: also a flush)
void flush();                                // non-blocking: submit the work queued on the CURRENT stream (cuStreamQuery)
void flush(Stream s);

Event event_create(bool blocking_sync = false, bool timing = false);  // blocking_sync: event_wait yields the CPU
                                                                      // instead of spinning (CU_EVENT_BLOCKING_SYNC)
void  event_destroy(Event e);
void  record(Event e);                       // on the current stream
void  record(Event e, Stream s);
bool  event_done(Event e);                   // non-blocking query (cuEventQuery)
void  event_wait(Event e);                   // blocking (cuEventSynchronize)
// Polls event_done() in a busy loop (pause instruction, no sleep, no yield) until complete. Returns the number of
// polls. Dies after timeout_s seconds (a missing record or flush would otherwise hang silently).
u64   event_spin(Event e, double timeout_s = 10.0);
void  stream_wait(Stream s, Event e);        // later work of s waits for e (device side)
float event_ms(Event start, Event end);      // elapsed GPU time between two completed TIMING events, milliseconds

void upload_async(dptr dst, const void* src, size_t bytes, Stream s);    // host -> device, ordered on s
void download_async(void* dst, dptr src, size_t bytes, Stream s);        // device -> host, ordered on s
void upload_async(dptr dst, const void* src, size_t bytes);              // ... on the current stream
void download_async(void* dst, dptr src, size_t bytes);

// Page-locked host memory that kernels can address directly (cuMemHostAlloc PORTABLE | DEVICEMAP, optionally
// write-combined: fast for the host to write and the GPU to read, very slow for the host to read). *dev receives the
// device address. Free with free_pinned() (after the kernels that use it have completed). Contents are NOT zeroed:
// initialise a flag word before its first use (small.h to_host / signal_host).
void* alloc_mapped(size_t bytes, dptr* dev, bool write_combined = false);

// Busy-waits until *p == value (pause instruction, no sleep). Returns the number of polls; dies after timeout_s.
// For flags written by a kernel into host-mapped memory (small.h signal_host).
u64 spin_u32(const volatile u32* p, u32 value, double timeout_s = 10.0);

// CONDITIONAL LAUNCHES (the doorbell gate of small.h moe_sum_rmsnorm_gated). While the calling thread's run-if word is
// set (set_run_if(p), p = the device address of a u32 that an earlier kernel of the stream writes), the kernels that
// change state the engine keeps between kernels receive p and do NOTHING unless *p == 1 when they start: the stream
// write of linear.h residual() and small.h residual_n(), the GDP step (gdp.h gdp_step) and the readback of small.h
// to_host(). Every other kernel runs as usual. 0 (the default): every kernel runs unconditionally, exactly as without
// this mechanism (the kernels then never read p).
void set_run_if(dptr p);
dptr run_if();
struct RunIfScope {                       // RAII: sets p, restores the previous word
    dptr prev;
    explicit RunIfScope(dptr p) : prev(run_if()) { set_run_if(p); }
    ~RunIfScope() { set_run_if(prev); }
    RunIfScope(const RunIfScope&) = delete;
    RunIfScope& operator=(const RunIfScope&) = delete;
};
} // namespace nc::gpu

// WEIGHT RUN-AHEAD (linear_tune.ahead). The small kernels of a block (routed sum, residual pass, readback, GDP step) are too
// short to keep the memory busy, and the matrix product behind them starts with cold weights. run_ahead(p, bytes) adds a
// range to a list; the NEXT launch of a kernel that supports it (small.h moe_sum_rmsnorm*, residual_n, streams_init_read,
// to_host; gdp.h gdp_step) takes the list: thread blocks added to its grid issue one prefetch.global.L2 per 32 bytes of
// those ranges (measured: one per 128 bytes brings only a part of the line) and end. A prefetch is a hint without architectural effect: no result can depend on it. At most
// kAheadRanges ranges and kAheadMaxBytes in total (the L2 holds 48 MB); what does not fit is dropped.
namespace nc::gpu {
constexpr int kAheadRanges = 4;
constexpr size_t kAheadMaxBytes = (size_t)44 << 20;
struct AheadArg { u64 p[kAheadRanges]; u32 n[kAheadRanges]; int first, blocks, loads, pad; };   // kernel argument: n in 32-byte sectors; blocks first .. first + blocks - 1 of the grid prefetch
struct AheadTune { int blocks = 20, loads = 2; };          // most extra blocks; loads per thread and round behind a doorbell gate
extern AheadTune ahead_tune;
void run_ahead(dptr p, size_t bytes);
bool ahead_pending();
// takes the list for a kernel with `grid` ordinary blocks of `threads` threads; returns the number of extra blocks (0: nothing pending)
int  ahead_take(AheadArg* a, int grid, int threads);
// CUDA source of the prefetching blocks: `if (ahead_block(ah)) return;` at the start of the kernel
extern const char* const AHEAD_KSRC;
} // namespace nc::gpu
