// t_tier_topics.inl - included by t_tier.cpp: G6, the library of routings inside the tier manager (TierOptions::topics_path).
// The counter that decides who leaves the RAM is followed by an independent model (own uses + prior, both fading).
#include "../src/tier/topics.h"

static void test_topics(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, K = c.top_k, NV = 24, NR = 80, NT = 3, W = 70;
    if (!H.slab || c.n_moe < 2 || NE < 256) { report("G6: library of routings", true, "(skipped)"); return; }
    const size_t N = 2 * (size_t)NE;
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, 8);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    TierOptions o;
    o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NV;
    o.n_moe = 2;
    o.max_rows = 2;
    o.verbose = false;
    o.half_life_tokens = 6;                                    // short: the counters are rescaled (inc > 1e12) within the test
    o.evict_by_use = true;
    o.promote_stream = true;
    o.promote_margin = 0.2f;
    const std::string path = exe_dir() + "/t_tier_topics.bin", foreign = exe_dir() + "/t_tier_topics_foreign.bin";
    // text r uses the experts r * W .. r * W + W - 1 of both ordinals, the first ones more often
    topics::Library lib;
    lib.n_ord = 2; lib.n_exp = NE;
    std::string why, st_foreign;
    std::vector<f32> plain_use(N);
    std::vector<int> plain_tier(N);
    bool ok = true, refused;
    {
        Tiers T(H.ck, slab, *H.cpu, o);
        lib.ident = T.identity();
        for (int r = 0; r < NT; r++) {
            std::vector<u32> n(N, 0);
            for (size_t g = 0; g < N; g++) { const int e = (int)(g % (size_t)NE) - r * W; if (e >= 0 && e < W) n[g] = (u32)(300 - 3 * e); }
            topics::add_row(lib, n.data(), 1000);
        }
        ok &= topics::save(path, lib, &why);
        topics::Library l2 = lib;
        l2.ident ^= 1;
        ok &= topics::save(foreign, l2, &why);
        T.load_initial();
        for (size_t g = 0; g < N; g++) { plain_use[g] = T.use_of((int)g); plain_tier[g] = T.tier_of((int)g); }
    }
    const std::string cut = exe_dir() + "/t_tier_topics_cut.bin", damaged = exe_dir() + "/t_tier_topics_damaged.bin", none = exe_dir() + "/no-such-file.bin";
    {
        std::vector<u8> b;
        if (FILE* f = _wfopen(widen(path).c_str(), L"rb")) { u8 t[4096]; size_t n; while ((n = fread(t, 1, sizeof t, f)) > 0) b.insert(b.end(), t, t + n); fclose(f); }
        auto put = [&](const std::string& p, size_t n) { FILE* f = _wfopen(widen(p).c_str(), L"wb"); ok &= f && fwrite(b.data(), 1, n, f) == n; if (f) fclose(f); };
        ok &= b.size() > 1000;
        put(cut, b.size() / 2);
        if (!b.empty()) b[b.size() / 2] ^= 1;
        put(damaged, b.size());
    }
    refused = true;
    for (const std::string& file : {foreign, cut, damaged, none}) {   // of another checkpoint, cut, damaged, not there: as without one
        TierOptions x = o;
        x.topics_path = file;
        Tiers T(H.ck, slab, *H.cpu, x);
        T.load_initial();
        refused &= !T.topics_active();
        st_foreign = T.open_topics(file);
        refused &= !T.topics_active() && st_foreign.find("ignored") != std::string::npos;
        for (size_t g = 0; g < N; g++) refused &= plain_use[g] == T.use_of((int)g) && plain_tier[g] == T.tier_of((int)g);
    }
    report("G6a: a foreign, cut, damaged or missing library changes nothing", ok && refused, why);

    o.topics_path = path;
    std::unique_ptr<Tiers> tp(new Tiers(H.ck, slab, *H.cpu, o));
    Tiers& T = *tp;
    T.load_initial();
    const topics::Model M(topics::load(path, 2, NE, T.identity(), &why));
    // no usage history: the initial placement is the library's average
    const std::vector<f32> start = topics::prior_of(M.predict(M.weights(std::vector<u32>(N, 0))));
    ok = T.topics_active();
    for (size_t g = 0; g < N; g++) {
        const int rank = (int)std::lround((1.0 - 2.0 * (double)start[g]) * (double)N);
        ok &= T.tier_of((int)g) == (rank < NV ? Tiers::VRAM : rank < NV + NR ? Tiers::RAM : Tiers::SSD);
    }
    report("G6b: without usage history the library gives the initial placement", ok);

    // two conversations of 260 tokens on topics 2 and 0; every 5th token is a two-row token, taken back or kept in turn
    Rng rg(99);
    std::vector<double> own(N, 0.0), prior(start.begin(), start.end());      // both in uses, now
    std::vector<u32> cnt(N, 0);
    std::vector<f32> y((size_t)(2 * K) * (size_t)H.d.L), saved_use(N);
    const double fade = std::exp2(-1.0 / (6.0 * 2));                          // per step of an ordinal
    double worst = 0, dev = 0, factor = 1;
    int held_end = 0, kept = 0, undone = 0, updates = 0;
    ok = true;
    auto route = [&](int topic, std::vector<int>& ids) { while ((int)ids.size() % K || ids.empty()) { const int e = topic * W + rg.below(rg.below(4) ? 24 : W); if (std::find(ids.end() - (std::ptrdiff_t)(ids.size() % (size_t)K), ids.end(), e) == ids.end()) ids.push_back(e); } };
    std::vector<double> prior0(N);
    for (size_t g = 0; g < N; g++) prior0[g] = start[g];
    for (int conv = 0; conv < 2; conv++) {
        const int topic = conv ? 0 : 2;
        std::vector<double> base = prior0;
        factor = 1;                                            // what 1.0 of the prior of the conversation's start is worth now
        std::fill(cnt.begin(), cnt.end(), 0u);
        int tokens = 0, next = 0;
        for (int t = 0; t < 260; t++) {
            const bool pair = t % 5 == 4;
            const bool keep = t % 10 == 4;
            if (pair && !keep) for (size_t g = 0; g < N; g++) saved_use[g] = 0;
            std::vector<std::vector<int>> second;
            for (int ord = 0; ord < 2; ord++) {
                std::vector<int> ids;
                route(topic, ids);
                for (double& x : own) x *= fade;
                factor *= fade;
                if (!pair) worst = std::max(worst, H.step(T, ord, ids, rand_weights(rg, K), t % 3, t % 7 == 0).err);
                else {
                    std::vector<int> b;
                    route(topic, b);
                    second.push_back(b);
                    ids.insert(ids.end(), b.begin(), b.end());
                    std::vector<int> gsl, grk;
                    T.begin_pair(ord, ids.data(), K, gsl, grk);
                    if (T.has_cpu_work()) T.finish_pair(H.rs[0].data(), H.rs[1].data(), y.data());
                }
                for (int i = 0; i < K; i++) { const size_t g = (size_t)(ord * NE + ids[(size_t)i]); own[g] += 1; cnt[g]++; if (pair && keep) { const size_t q = (size_t)(ord * NE + second.back()[(size_t)i]); own[q] += 1; cnt[q]++; } }
            }
            if (pair) {
                T.topic_step();                                // inside a two-row token: nothing
                T.pair_done(keep);
                if (keep) { kept++; tokens++; for (double& x : own) x *= fade * fade; factor *= fade * fade; } else undone++;
            }
            tokens++;
            // the provider's order. When an update is due, wait for the worker so that the next call puts it in place
            T.promote_async(2);
            T.topic_step();
            if (next < topics::UPDATES && tokens >= topics::UPDATE_AT[next]) {
                while (next < topics::UPDATES && topics::UPDATE_AT[next] <= tokens) next++;
                std::vector<f32> p = M.predict(M.weights(cnt));
                for (size_t g = 0; g < N; g++) p[g] = (f32)(T.conv_of((int)g) - (cnt[g] > 0)) + 16.0f * p[g];
                p = topics::prior_of(p);
                for (size_t g = 0; g < N; g++) base[g] = p[g];
                Sleep(25);
                T.topic_step();
                updates++;
            }
            T.read_back(2);
            for (size_t g = 0; g < N; g++) dev = std::max(dev, std::fabs((double)T.use_of((int)g) - (own[g] + base[g] * factor)));
            ok &= tables_ok(T);
            if (t == 150) {                                    // the prior belongs to the state
                T.promote_drain();
                T.prefetch_wait();
                gpu::sync();
                const auto snap = T.snapshot();
                std::vector<int> ids;
                route(1, ids);
                H.step(T, 0, ids, rand_weights(rg, K), 0, false);
                ok &= !T.state_equal(*snap);
                T.promote_drain();
                T.prefetch_wait();
                gpu::sync();
                T.restore(*snap);
                ok &= T.state_equal(*snap);
            }
        }
        for (int ord = 0; ord < 2; ord++) for (int e = 0; e < 40; e++) held_end += T.tier_of(ord * NE + topic * W + e) != Tiers::SSD;
        T.conversation_end();
        for (size_t g = 0; g < N; g++) dev = std::max(dev, std::fabs((double)T.use_of((int)g) - (own[g] + prior0[g])));      // the start again
    }
    const Tiers::Stats st = T.stats();
    T.promote_drain();
    T.prefetch_wait();
    gpu::sync();
    int bad = 0, nr = 0;
    std::vector<u8> can(H.rec), rec(H.rec);
    for (int g = 0; g < T.n_managed(); g++) {
        if (T.tier_of(g) != Tiers::RAM) continue;
        H.read_canonical(g, can.data());
        H.cpu->to_record(can.data(), rec.data(), false);
        bad += memcmp(rec.data(), T.ram_base() + (size_t)T.slot_of(g) * T.ram_stride(), H.rec) != 0;
        nr++;
    }
    report("G6c: own uses + faded prior, over updates, two-row tokens, rescaling, restore", ok && dev < 2e-3 && updates == 10 && kept > 20 && undone > 20,
           strf("(largest difference %.1e uses; %d updates, %d two-row tokens kept, %d taken back)", dev, updates, kept, undone));
    report("G6d: exact outputs, the bytes of every resident are its own", worst <= 1e-4 && bad == 0 && st.back_reads > 0,
           strf("(max rel err %.2e; %d residents, %d differ; %llu read back; %d of 160 likely experts resident at the ends)", worst, nr, bad, (unsigned long long)st.back_reads, held_end));
    // an ingested prompt: computed at once, at full size
    std::vector<u32> pc(N, 0);
    for (int e = 0; e < W; e++) pc[(size_t)(W + e)] = pc[(size_t)(NE + W + e)] = (u32)(4000 / W);
    T.add_counts(pc.data(), 400, true);
    T.topic_step(true);
    Sleep(25);
    std::vector<f32> before(N);
    for (size_t g = 0; g < N; g++) before[g] = T.use_of((int)g);
    T.topic_step();
    int hi = 0;
    for (int e = 0; e < W; e++) hi += T.use_of(W + e) - before[(size_t)(W + e)] > 0.4f;
    report("G6e: after an ingested prompt its topic's experts get the prior at once", hi >= W - 5, strf("(%d of %d)", hi, W));
    // a prompt that brings the conversation to LONG_PROMPT tokens (its last token is a step): the library stays out until the next
    // conversation; the rule is part of the state
    auto read_prompt = [&](int tokens) { T.add_counts(pc.data(), tokens, true); T.topic_step(true); Sleep(25); };
    auto moved = [&] {                                         // does the library change the counters now?
        std::vector<f32> u(N);
        for (size_t g = 0; g < N; g++) u[g] = T.use_of((int)g);
        T.topic_step();
        bool any = false;
        for (size_t g = 0; g < N; g++) any |= u[g] != T.use_of((int)g);
        return any;
    };
    const int most = (int)topics::LONG_PROMPT;
    T.conversation_end();
    read_prompt(most - 2);
    bool rule = !T.long_prompt() && moved();
    T.promote_drain();
    T.prefetch_wait();
    gpu::sync();
    const auto shorter = T.snapshot();
    read_prompt(1);
    rule &= T.long_prompt() && !moved() && !T.state_equal(*shorter);
    T.restore(*shorter);
    rule &= !T.long_prompt() && T.state_equal(*shorter);
    T.conversation_end();
    read_prompt(most - 1);
    rule &= T.long_prompt() && !moved();
    T.conversation_end();
    read_prompt(400);
    rule &= !T.long_prompt() && moved();
    report("G6f: after a prompt of 1,024 tokens or more the library stays out until the next conversation", rule);
    tp.reset();
    H.slab = saved;
    gpu::slab_free(slab);
    DeleteFileW(widen(path).c_str());
    for (const std::string& f : {foreign, cut, damaged}) DeleteFileW(widen(f).c_str());
}
