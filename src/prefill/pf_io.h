// pf_io.h — expert record reader of the ingestion engine: reads sets of canonical expert records straight from the
// checkpoint shards (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, sector-aligned superset reads, one handle per
// shard), coalescing records that are adjacent in the FILE into one request of at most run_records records, into a
// ring of pinned host buffers. No thread of its own, no lock (the pass drives it from its I/O thread and serialises every
// call but wait_any with its own mutex): service() hands completed records
// to a callback (which stages them) and issues new requests; buffers are recycled when the caller's `done(...)`
// reports that every record staged from them has been copied.
//
// JOBS (schedule 1): records are queued in JOBS (a job = a set of records of one MoE ordinal, identified by an integer
// tag chosen by the caller, e.g. the index of a (segment, MoE block) pair). Jobs are served in the order they were
// added (FIFO over requests), so a job added while another is still being read is a READ-AHEAD: the SSD never idles
// as long as something is queued and a buffer is free. A job's records that are not yet issued can be withdrawn
// (cancel) once the caller knows they are not needed, and records can be appended to a job at any time.
// The single-set API of schedule 0 (begin / service / drain) is kept: it is job 0 with the "previous set must be done"
// rule.
//
// Facts it does not assume (docs/PREFILL-DESIGN.md 4.1/4.2): records are in lexicographic id order in the file, a bank
// may straddle two shards, record offsets are not sector-aligned, the aligned superset of the last record of a file
// may reach past EOF (short read accepted when it covers the record). Requests never cross a file boundary.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "../load/dense.h"

namespace nc::prefill {

struct IoStats {
    u64 bytes = 0;              // bytes read from the files (aligned supersets)
    u64 records = 0, requests = 0;
    double sec_busy = 0;        // sum over requests of (completion observed - issue)
    double sec_inflight = 0;    // wall time with at least one request in flight (as observed by service(): an upper
                                // bound of the SSD's busy time, since a completion is only seen at the next service())
    double sec_first_last = 0;  // wall time from the first issue to the last completion observed
    u64 cancelled = 0;          // records withdrawn by cancel() before being issued
    // host-sourced records (HostSource): converted into the buffers instead of read; not in bytes / records above
    u64 host_records = 0, host_runs = 0;
    double sec_host = 0;        // sum over host runs of (issue -> completion observed)
    u64 kept = 0, not_kept = 0; // HostSource::keep: records given to it, records wanted while every keep buffer was taken
};

// validation only (stress tests of the read / stage / run ordering and of the error paths); all defaults =
// production. The delays act on the OBSERVATION of a completion (the read itself is not slowed down): a request is
// handed over no earlier than delay_ms (+ a pseudo-random 0..jitter_ms) after its issue, so completions are seen late
// and out of order, as with a slow or busy SSD, and the buffers stay taken meanwhile.
struct IoDebug {
    int delay_ms = 0, jitter_ms = 0;
    long long fail_request = -1;   // the request with this issue index (0-based) is issued at an offset that is not
                                   // sector-aligned: ReadFile fails (a read error; must die with a message)
    long long short_request = -1;  // this request is issued one sector short (or at EOF): the short-read check must fire
};

// records that the caller can produce from HOST memory (in the wired engine: the RAM arena of the tier manager,
// records in the CPU kernel's layout converted back to canonical bytes) instead of reading them from the SSD.
// is_host(moe, e) is asked once per record when it is added; fill(moe, e, dst) writes the canonical record into dst
// (a pinned buffer of the reader) and is called on the reader's worker threads, several at a time: it must be
// thread-safe and must not change anything the caller reads.
struct HostSource {
    std::function<bool(int moe_ord, int e)> is_host;
    std::function<void(int moe_ord, int e, u8* dst)> fill;
    int threads = 4;               // worker threads converting host records
    int inflight = 4;              // host runs (buffers) being filled at a time, on top of the SSD requests in flight
    // SSD records the caller wants to see once more after their copies to the device: keep(moe, e, record) runs on the worker
    // threads when no host record waits for one; the buffer is held until then, at most keep_buffers of them (a record that
    // comes when that many are held is not kept). want_keep(job, moe, e) is asked at the hand-over.
    std::function<bool(int job, int moe_ord, int e)> want_keep;
    std::function<void(int moe_ord, int e, const u8* rec)> keep;
    int keep_buffers = 0;
};

class ExpertReader {
  public:
    void set_debug(const IoDebug& d);
    // host-sourced records (see HostSource). Set before the first add(). A host record is never read from the SSD;
    // it goes through the same jobs, FIFO order, buffers, cancel() and service_jobs() hand-over as an SSD record.
    void set_host_source(const HostSource& hs);
    // withdraws every record that is not issued yet, of every job (cancellation of a pass). Returns how many.
    int cancel_all();
    // rec_bytes: expert record size; buffers of run_records records (+ 8 KB alignment slack) each.
    ExpertReader(const Checkpoint& ck, size_t rec_bytes, int n_buffers, int run_records, int inflight);
    ~ExpertReader();               // waits for requests in flight (never leaves a read writing into freed memory)
    ExpertReader(const ExpertReader&) = delete;
    ExpertReader& operator=(const ExpertReader&) = delete;

    using OnRecord = std::function<void(int job, int e, const u8* rec)>;
    using Done = std::function<bool(int job, int e)>;
    // ready(job): the records of this job may be handed over now (their slots are free); a completed request of a
    // job that is not ready is HELD in its buffer (it takes no request slot) until it is. Null = always ready.
    using Ready = std::function<bool(int job)>;

    // ---- jobs (schedule 1)
    // Appends the records `ids` (expert ids of MoE ordinal moe_ord, any order, distinct within the call, never already
    // queued for this job: checked) to job `job` (created if new); queued after everything queued so far.
    // order (empty, or one value per id): lower values are issued first; equal ones in file order.
    void add(int job, int moe_ord, const std::vector<int>& ids, const std::vector<int>& order = {});
    // Withdraws the records of `job` that are not issued yet and for which keep(e) is false. Returns how many.
    int cancel(int job, const std::function<bool(int e)>& keep);
    // Records of `job` not handed over yet (queued or in flight).
    int pending(int job) const;
    // Expert e was added to `job` and not cancelled (queued, in flight or already handed over).
    bool queued(int job, int e) const;
    // Hands every completed record to on_record, recycles buffers whose records are all done, issues new requests.
    // Non-blocking. Returns true when nothing is queued or in flight.
    bool service_jobs(const OnRecord& on_record, const Done& done, const Ready& ready = nullptr);
    // Blocks at most `ms` milliseconds until a request in flight completes (returns at once when none is in flight).
    // extra: one more event (HANDLE) that ends the wait. While a buffer waits for its copies, or when nothing is in flight
    // and extra is given, the wait lasts at most about 0.2 ms / until extra.
    void wait_any(int ms, void* extra = nullptr);

    // ---- single set (schedule 0; job 0)
    // Queues the records `ids` (expert ids, any order, distinct) of MoE ordinal moe_ord. A previous set must be done.
    void begin(int moe_ord, const std::vector<int>& ids);
    // Hands every completed record to on_record(expert id, host pointer to the record), recycles buffers whose records
    // are all done(slot = expert id), issues new requests. Non-blocking. Returns true when every record of the current
    // set has been handed over.
    bool service(const std::function<void(int e, const u8* rec)>& on_record, const std::function<bool(int e)>& done);
    // Blocks (polling) until service() returns true. Returns the seconds spent.
    double drain(const std::function<void(int e, const u8* rec)>& on_record, const std::function<bool(int e)>& done);
    // Waits until no request is in flight and every buffer is free (calls done()); after drain() and the copies.
    void quiesce(const std::function<bool(int e)>& done);
    void quiesce_jobs(const Done& done);
    const IoStats& stats() const { return st_; }
    size_t pinned_bytes() const;
    // record locations of one MoE ordinal (cached)
    const std::vector<ExpertLoc>& locs(int moe_ord);

  private:
    struct Impl;
    Impl* m_;
    IoStats st_;
};

} // namespace nc::prefill
