// jobs.h - jobs of nc serve: tasks and batches that run without a browser, survive a restart, and wait for the user
// instead of guessing. Also the replay and the forks of recorded runs (recorder.h).
//
// A job is a conversation the server continues by itself: model step, tool calls, model step, ... One thread does all of
// them, one step at a time, through ApiServer::local_chat(): a request of a client always goes first, and the step it
// interrupts is done again with the same seed, so it gives the same tokens.
//
//   <data>\runs\jobs\<job id>.json             the job: settings, messages, state; written before and after every step
//   <data>\runs\state\<job id>-<step>.ncsess   the engine state after its last step (session format), deleted at the end
//
// What a job may do without the user (toolbox.h, Grant): the calculator, and exactly what was allowed for this job. The
// remembered permissions of the settings do not count. Anything else waits, for days if need be: the question is kept in
// the job file, and the answer counts for that question only. Programs and MCP tools always wait. A site that was allowed
// waits too once the job has read private text (a file), or when an address looks as if it carried private data.
// A call that had begun when the server stopped, and that may have changed something, is asked about before it is repeated.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "../server/api.h"

namespace nc::runs {

// When a job may work. Everything empty: at any time.
struct Window {
    int from = -1, to = -1;        // minutes of the day, local time; from > to: over midnight; -1: no hours
    int idle_minutes = 0;          // only when nobody has used the keyboard or the mouse for so long
    bool not_in_game = true;       // not while a full-screen program runs or the memory mode is not normal
};
bool parse_hours(const std::string& s, Window& w);                // "22:00-07:00", "" = none
std::string hours_text(const Window& w);
struct Now { int minute = 0; long long idle_ms = 0; bool game = false; };      // minute: of the day
// "" when work may go on, else the reason.
std::string window_closed(const Window& w, const Now& n);

struct Host {                      // what the jobs need from the server (tests give their own)
    std::function<LocalAnswer(const LocalChat&)> chat;
    std::function<std::string()> build;                                  // the build object of /health
    std::function<std::string(const std::vector<int>&)> detokenize;      // may be empty
    std::function<Now()> now;                                            // empty: asks Windows
};

// Reads the runs and the jobs. Before the server starts. The routes (/api/runs, /api/jobs, /api/replay) work from here on.
void open(const std::string& data_dir, bool record, double record_gb);
void start(Host h);                // the model is ready: the jobs go on
void stop();                       // waits for the thread; the step in progress is done again at the next start
void sweep_now_for_tests();        // agent mode: the hourly clean-up is due

} // namespace nc::runs
