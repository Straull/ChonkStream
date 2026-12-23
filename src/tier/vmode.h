// vmode.h - game mode: the engine gives its expert slab (VRAM) back on request and takes it again later, while the RAM
// tier stays loaded and requests are still served (slower: more experts run on the CPU).
//
//   normal   the slab as at start-up (Engine::slab_target slots; it grows back while --vram-reserve-mb stays free)
//   reduced  the slab keeps at most vram_gb GB (decimal) of expert records; the dense weights (about 6.1 GB on the
//            official checkpoint), the attention caches and the scratch stay on the GPU whatever the mode
//   freed    no expert slab at all
//
// Moving between modes is placement only: the experts that leave VRAM go to the RAM tier when they are hotter than its
// coldest resident (else back to the SSD), and every expert is evaluated with the same canonical arithmetic wherever it
// lives, so the generated tokens do not depend on the mode. VRAM safety: a growth never allocates past
// --vram-reserve-mb of free VRAM (gpu::slab_grow), and in reduced / freed mode gpu::slab_set_limit keeps every later
// regrow (a reset, an ingestion, a session load) under the mode's size.
//
// Threads: set_vram_mode, attach and refresh run on the ENGINE thread between jobs (or between tokens); health_json is
// read on I/O threads. The automatic trigger (--game-mode auto) is a background thread that only queues requests
// through hooks::request_vram() (the server's engine queue).
#pragma once
#include <functional>
#include <string>

#include "vpolicy.h"

namespace nc {
class Engine;
class Tiers;
namespace vmode {

// Switches to `mode` ("normal" | "reduced" | "freed"; vram_gb for reduced). Returns "" or an error message (unknown
// mode, bad size, no expert slab). The slab may end smaller than asked when VRAM is short (growth), never larger.
std::string set_vram_mode(Engine& eng, Tiers* tiers, const std::string& mode, double vram_gb);
// ("floor", asked for by the poll below only: gives slots back until EngineOptions::vram_floor is physically free; the mode stays)

// Once the session is open (open_session, nc serve): records the engine for refresh(), makes /health carry "vram" and
// the feature game_mode, and with auto_mode starts the 2 s poll that asks for reduced at auto_gb while a full-screen
// application runs and for normal 30 s after the last one. With EngineOptions::vram_floor the same poll looks after an IDLE
// engine: when another program has taken memory it asks for "floor" (a running generation looks by itself, Engine::keep_floor).
void attach(Engine& eng, Tiers* tiers, bool auto_mode, double auto_gb);
void refresh();                       // engine thread: re-reads the slab size (also hooked to the end of every job)
std::string health_json();            // "vram":{...} once attached, else ""

// nc run --vram-test PLAN (vpolicy.h parse_plan): a callback for GenCtl::after_token that applies the plan's steps,
// then calls `chain` (an earlier callback, may be empty). Dies on a malformed plan or a refused step.
std::function<void(int)> test_plan(const std::string& spec, Engine& eng, Tiers* tiers, std::function<void(int)> chain);

} // namespace vmode
} // namespace nc
