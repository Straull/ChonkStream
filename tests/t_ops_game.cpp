// Unit test of the pure parts of game mode (src/tier/vpolicy.h): the automatic trigger's decision and the
// --vram-test plan parser. No GPU, no model. The slab moves themselves are checked on the real model (docs/USAGE.md).
#include <cstdio>
#include <string>
#include <vector>

#include "../src/tier/vpolicy.h"
using namespace nc::vmode;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
static bool eq(const char* a, const char* b) { return std::string(a) == b; }

int main() {
    // trigger: a game starts -> reduced once; stays engaged while it runs; 30 s after it ends -> normal
    AutoState st;
    EXPECT(eq(auto_decide(st, false, 0, true, false), ""));
    EXPECT(eq(auto_decide(st, true, 2000, true, false), "reduced"));
    EXPECT(st.engaged);
    EXPECT(eq(auto_decide(st, true, 4000, false, true), ""));          // still running: nothing more
    EXPECT(eq(auto_decide(st, false, 6000, false, true), ""));         // ended 2 s ago
    EXPECT(eq(auto_decide(st, true, 20000, false, true), ""));         // back again: the 30 s start over
    EXPECT(eq(auto_decide(st, false, 49000, false, true), ""));        // 29 s after the last sighting
    EXPECT(eq(auto_decide(st, false, 50000, false, true), "normal"));  // 30 s
    EXPECT(!st.engaged);
    EXPECT(eq(auto_decide(st, false, 52000, true, false), ""));
    // a manual mode in between (not owned by the trigger) is left alone at the release
    AutoState m;
    EXPECT(eq(auto_decide(m, true, 0, true, false), "reduced"));
    EXPECT(eq(auto_decide(m, false, 30000, false, false), ""));
    EXPECT(!m.engaged);
    // the user had already chosen a mode: the trigger does not engage
    AutoState u;
    EXPECT(eq(auto_decide(u, true, 0, false, false), ""));
    EXPECT(!u.engaged);

    // the full-screen program ends while the request for the reduced mode still waits for the running answer: the release asks for
    // "normal", which takes its place in the queue, and nothing is left behind (a manual request in between is still respected)
    {
        AutoState a;
        AutoOwner o;
        EXPECT(eq(auto_decide(a, true, 0, true, o.mine()), "reduced"));
        o.asked(true);
        EXPECT(eq(auto_decide(a, false, 29000, true, o.mine()), ""));
        EXPECT(eq(auto_decide(a, false, 30000, true, o.mine()), "normal"));
        o.asked(false);
        EXPECT(o.waits.load());                     // a "floor" request must not replace it
        o.ran(false);
        EXPECT(!o.waits.load() && !o.mine());
        EXPECT(eq(auto_decide(a, true, 40000, true, o.mine()), "reduced"));       // the next program works as the first
        o.asked(true);
        o.ran(true);
        EXPECT(o.mine());
        o.ran(true);                                // a manual "reduced"
        EXPECT(!o.mine());
        EXPECT(eq(auto_decide(a, false, 80000, false, o.mine()), ""));
    }

    // plan parser
    std::vector<PlanStep> p;
    std::string err;
    EXPECT(parse_plan("100:freed,180:reduced:2,250:regrow,350:normal", p, err));
    EXPECT(p.size() == 4);
    if (p.size() == 4) {
        EXPECT(p[0].after == 100 && p[0].mode == "freed");
        EXPECT(p[1].after == 180 && p[1].mode == "reduced" && p[1].gb == 2.0);
        EXPECT(p[2].mode == "regrow" && p[3].mode == "normal");
    }
    EXPECT(parse_plan("5:reduced:0.5", p, err) && p[0].gb == 0.5);
    for (const char* bad : {"", "x", "0:freed", "10:sleep", "10:reduced", "10:reduced:-1", "10:freed:2", "10:normal,", "a:normal", "10:reduced:2x"}) {
        EXPECT(!parse_plan(bad, p, err));
        EXPECT(!err.empty());
    }

    if (fails) { printf("t_ops_game: %d failure(s)\n", fails); return 1; }
    printf("t_ops_game: all passed\n");
    return 0;
}
