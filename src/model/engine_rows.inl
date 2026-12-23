// engine_rows.inl — several consecutive tokens in one pass over the blocks (Engine::step_rows / row_next / rows_end,
// engine.h). Part of engine.cpp (it uses the device model defined there).
//
// The order of the work is that of schedule D with the doorbell (engine.cpp step_impl), with B rows in every buffer.
// What is shared between the rows is the reading of the weights by the matrix products, the launches of the small
// kernels, the router readback, and the SSD reads of the experts (one provider step for all rows). What is NOT shared,
// because a kept row must have the bits of a single step:
//   * the GDP step: one launch per row, in order; the state behind every row but the last is copied (gdp_save);
//   * the attention step: one launch per row, so that every row is split into partial sums by its own context length;
//   * the routing, the experts' outputs, the routed sum and the output head: per row by definition.
// Rejected rows: the GDP state is restored from the copy behind the last kept row, the attention rows are dropped.
const LogitCands* Engine::step_rows(const int* toks, int B, f32 delta) {
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    const int H = c.dim, E = c.n_experts, L = c.latent, K = c.top_k;
    const f32 eps = c.norm_eps;
    if (rows_n_) die("engine: step_rows: a pass of several rows is still open");
    pair_close_("step_rows");
    if (m.mt) die("engine: step_rows with the MTP head in use (it follows single steps and pairs)");
    if (B < 1 || B > opt_.max_rows) die("engine: step_rows: %d rows (at most %d, EngineOptions::max_rows)", B, opt_.max_rows);
    if (!(delta <= 0.0f)) die("engine: step_rows delta = %g must be <= 0", (double)delta);
    if (pos_ + B > opt_.max_ctx) die("engine: context full (%d + %d tokens, max_ctx = %d)", pos_, B, opt_.max_ctx);
    if (opt_.sched != 1 || opt_.trace || opt_.time_attn || !opt_.rank_sum || !opt_.fuse || hook_ || !m.has_moe || !prov_ || !prov_->ranked() ||
        prov_->max_rows() < B || K > 32)
        die("engine: step_rows needs schedule D, the fused kernels, the rank-order sum and a provider built for %d rows", B);
    for (int r = 0; r < B; r++) if (toks[r] < 0 || toks[r] >= c.vocab) die("engine: token id %d out of range (vocabulary %d)", toks[r], c.vocab);
    const u64 launches0 = gpu::launch_count();
    logits_state_ = 0;
    m.hcur = m.hout = m.h;
    auto now = [] { return std::chrono::steady_clock::now(); };
    m.t_last = now();
    auto lap = [&](Phase ph) {
        auto t = now();
        stats_.sec[ph] += std::chrono::duration<double>(t - m.t_last).count();
        m.t_last = t;
    };
    auto at = [](dptr p, int row, size_t floats) { return p + (dptr)((size_t)row * floats * sizeof(f32)); };
    const size_t EL = (size_t)E + (size_t)L, KL = (size_t)K * (size_t)L;
    if (opt_.vram_floor) keep_floor();
    if (opt_.kv_grow) kv_commit(pos_ + B);
    const bool la_on = lookahead_active() && prov_->wants_prefetch();
    if (la_on) { m.stamp++; stats_.la_tokens++; }
    m.fold = la_on;
    m.la_folded = -1;
    m.la_step = la_on;
    for (int r = 0; r < B; r++) m.embedding(ck_, toks[r], opt_.emb_cache, m.emb_h + (size_t)r * (size_t)H);
    lap(PH_EMBED);
    gpu::Read rd[4];
    int nr = next_reads(-1, true, rd);
    gpu::streams_init_read(m.S, m.emb_d, B, H, rd, nr, eps);

    const int ahm = opt_.gpu_ahead;
    const size_t ah_mix = (size_t)opt_.gpu_ahead_mix_mb << 20;
    auto ahead_mixer = [&](int b, size_t bytes) {
        if (b >= n_run_) return;
        const Blk& k = m.blk[(size_t)b];
        gpu::run_ahead_mat(k.spec.mixer == 'M' ? k.wqkvg : k.wqkv, bytes);
    };
    auto queue_mixer = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        if (k.spec.mixer == 'M') {
            const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
            gpu::mv(k.wqkvg, m.x, m.qkvg, B);
            if (!k.db_fused) gpu::mv(k.wdb, m.x, m.db, B);
            for (int r = 0; r < B; r++) {
                const dptr q = at(m.qkvg, r, (size_t)k.wqkvg.rows);
                gpu::gdp_step(k.gdp, q, k.db_fused ? at(q, 1, (size_t)d.qkvg_cols()) : at(m.db, r, (size_t)d.db_cols()), at(m.y, r, (size_t)d.out_cols()), 1);
                if (r + 1 < B) gpu::gdp_save(k.gdp, at(m.gsnap, r, m.gsnap_total) + (dptr)(m.gsnap_off[(size_t)b] * sizeof(f32)));
            }
            gpu::mv(k.wo, m.y, m.u, B);
        } else {
            const gpu::AttDims& d = gpu::attn_dims(k.att);
            gpu::mv(k.wqkv, m.x, m.qkv, B);
            gpu::mv(k.idx_wkw, m.x, m.ikw, B);
            if (pos_ + B > c.idx_topk) {
                gpu::layernorm(m.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), m.xn, B, H, c.idx_eps);
                gpu::mv(k.idx_wq, m.xn, m.iq, B);
            }
            for (int r = 0; r < B; r++)
                gpu::attn_step(k.att, at(m.qkv, r, (size_t)d.qkv_cols()), at(m.ikw, r, (size_t)d.ikw_cols()),
                               pos_ + r + 1 > c.idx_topk ? at(m.iq, r, (size_t)d.iq_cols()) : 0, at(m.o, r, (size_t)d.out_cols()), 1, pos_ + r);
            gpu::mv(k.wo, m.o, m.u, B);
        }
    };
    const bool bl = opt_.bell && opt_.flush;
    auto u2_of = [&](const Blk& k) -> dptr { return bl && (k.spec.moe_ord & 1) ? m.u2b : m.u2; };
    auto queue_plain = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        queue_mixer(b);
        if (k.spec.ffn == 0) {
            nr = next_reads(b, true, rd);
            gpu::residual_n(m.S, B, H, m.u, 0, k.c_mix.w, k.c_mix.rho, rd, nr, eps);
            return;
        }
        gpu::Read rf;
        memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
        rf.gain = k.g_ffn;
        rf.out = m.f;
        gpu::residual_n(m.S, B, H, m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);
        nr = next_reads(b, true, rd);
        gpu::ffn(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp);
        gpu::residual_n(m.S, B, H, m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr, eps);
    };
    // router (+ prediction for every row), readback, mixer, shared expert; readback layout: B router rows, then per
    // depth B rows of predicted logits
    auto queue_front = [&](int b, size_t* n_rd, u32* seq_out) {
        Blk& k = m.blk[(size_t)b];
        const u32 seq = ++m.seq;
        gpu::mv(k.gate_down, m.xs, m.gd, B);
        size_t n = (size_t)B * EL;
        if (la_on && k.la_tgt[0] >= 0) {
            gpu::Read lr[2];
            int nla = 0;
            for (; nla < opt_.lookahead_depth && k.la_tgt[nla] >= 0; nla++) {
                const Blk& t = m.blk[(size_t)k.la_tgt[nla]];
                memcpy(lr[nla].r, t.r_sc, sizeof(lr[nla].r));
                lr[nla].gain = t.g_sc;
                lr[nla].out = m.xla[nla];
            }
            if (m.la_folded != b) gpu::residual(m.S, B, H, 0, 0, nullptr, nullptr, lr, nla, eps);
            for (int i = 0; i < nla; i++, n += (size_t)B * (size_t)E)
                gpu::mv(m.blk[(size_t)k.la_tgt[i]].gate, m.xla[i], m.gd + (dptr)(n * sizeof(f32)), B);
        }
        if (ahm & 4) ahead_mixer(b, std::min(ah_mix, (size_t)8 << 20));
        gpu::to_host(m.gd, m.gd_d, (int)n, m.flag_d, seq);
        queue_mixer(b);
        gpu::Read rf;
        memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
        rf.gain = k.g_ffn;
        rf.out = m.f;
        if (ahm & 16) gpu::run_ahead_mat(k.sw1);
        gpu::residual_n(m.S, B, H, m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);
        nr = next_reads(b, true, rd);
        gpu::ffn(k.sw1, k.sw2, m.f, m.ftmp, u2_of(k), B, c.act_clamp);
        *n_rd = n;
        *seq_out = seq;
    };
    // the MoE block that ends the gated batch of block b (engine.cpp step_impl next_moe)
    auto next_moe = [&](int b) {
        for (int t = b + 1; t < n_run_; t++) {
            if (m.blk[(size_t)t].spec.ffn == 'E') return t;
            if (m.blk[(size_t)t].spec.ffn != 0) return -1;
        }
        return -1;
    };
    int last_moe = -1;
    for (int t = 0; t < n_run_; t++) if (m.blk[(size_t)t].spec.ffn == 'E') last_moe = t;
    struct Pend { u32 g = 0; int b = -1; u32 mask[4] = {}; f32 w[4][32] = {}; gpu::Read rd[4]; int nr = 0; } bp;
    // Routed sum + latent norm of every row. g != 0: row 0 waits for doorbell g; the sums of the other rows follow it on
    // the stream with its outcome word as their doorbell (1 when the gate opened): they read the CPU rows as the gate
    // does, and do nothing when it gave up.
    auto sums = [&](int b, const u32* mask, const f32 (*w)[32], u32 g) {
        const Blk& k = m.blk[(size_t)b];
        const dptr yc = at(m.yc_d, k.spec.moe_ord, (size_t)m.rows * KL);
        for (int r = 0; r < B; r++) {
            const dptr yg = at(m.yg, r, KL), ycr = at(yc, r, KL), zn = at(m.zn, r, (size_t)L);
            if (!g) { gpu::moe_sum_rmsnorm(yg, ycr, mask[r], w[r], K, k.lnorm, 0, zn, L, eps); continue; }
            gpu::Bell bell;
            bell.bell_d = r ? m.brun_d : m.bell_d;
            bell.run_d = r ? m.rrun_d : m.brun_d;
            bell.res_d = r ? m.rrun_d + 12 : m.bres_d;           // rows > 0: a word nobody reads
            bell.limit_us = r ? 1u : (u32)opt_.bell_limit_us;
            bell.sleep_ns = r ? 0 : opt_.bell_sleep_ns;
            gpu::moe_sum_rmsnorm_gated(yg, ycr, mask[r], w[r], K, k.lnorm, 0, zn, L, eps, bell, r ? 1u : g,
                                       r ? 0 : m.bspin_d + (dptr)((size_t)k.spec.moe_ord * sizeof(u32)));
        }
    };
    auto tail = [&](int b, const gpu::Read* r, int n) {
        const Blk& k = m.blk[(size_t)b];
        gpu::mv(k.up, m.zn, m.routed, B);
        gpu::residual_n(m.S, B, H, m.routed, u2_of(k), k.c_ffn.w, k.c_ffn.rho, r, n, eps);
    };
    std::vector<f32> pk((size_t)std::max(E, 1));
    std::vector<int> pid;
    int skip_to = -1, pre_b = -1;
    size_t n_rd = 0;
    u32 seq = 0;
    for (int b = 0; b < n_run_; b++) {
        if (b < skip_to) continue;
        Blk& k = m.blk[(size_t)b];
        if (k.spec.ffn != 'E') { queue_plain(b); continue; }
        if (pre_b == b) {
            pre_b = -1;
            if (wait_flag_bell(m.flag_h, seq, m.bres_h, bp.g)) {
                stats_.bell.spin_us += (double)((volatile u32*)m.bspin_h)[m.blk[(size_t)bp.b].spec.moe_ord];
            } else {                                          // the gate gave up: the same kernels again, without it
                lap(PH_SYNC_A);
                stats_.bell.given_up++;
                sums(bp.b, bp.mask, bp.w, 0);
                tail(bp.b, bp.rd, bp.nr);
                for (int t = bp.b + 1; t < b; t++) queue_plain(t);
                queue_front(b, &n_rd, &seq);
                gpu::flush();
                lap(PH_QUEUE);
                wait_flag(m.flag_h, seq);
            }
            bp.g = 0;
        } else {
            queue_front(b, &n_rd, &seq);
            lap(PH_QUEUE);
            gpu::flush();
            wait_flag(m.flag_h, seq);
        }
        memcpy(m.h_gd.data(), m.gd_h, n_rd * sizeof(f32));
        lap(PH_SYNC_A);
        // routing of every row, one provider step
        u32 mask[4] = {};
        f32 w[4][32] = {};
        const f32* rin[4] = {};
        for (int r = 0; r < B; r++) {
            const f32* row = m.h_gd.data() + (size_t)r * EL;
            rin[r] = row + E;
            route_topk(row, k.rbias.empty() ? nullptr : k.rbias.data(), E, K, c.routed_scale, c.bias_in_score_space, m.r_ids.data() + (size_t)r * (size_t)K,
                       w[r], nullptr, opt_.host_trim);
        }
        prov_->begin_rows(k.spec.moe_ord, m.r_ids.data(), K, B, m.g_slots, m.g_ranks);
        const bool cpu = prov_->has_cpu_work();
        f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * (size_t)m.rows * KL;
        if (cpu) prov_->start_rows(rin, B, yrow);
        stats_.moe_blocks++;
        stats_.ranked_blocks++;
        stats_.gpu_pairs += m.g_slots.size();
        stats_.cpu_pairs += (u64)(B * K) - m.g_slots.size();
        if (cpu) stats_.cpu_blocks++;
        lap(PH_ROUTE);
        for (int r = 0; r < B; r++) {
            int sl[32], rk[32], n = 0;
            for (size_t i = 0; i < m.g_slots.size(); i++) {
                const int q = m.g_ranks[i];
                if (q / K != r) continue;
                sl[n] = m.g_slots[i];
                rk[n++] = q % K;
                mask[r] |= 1u << (q % K);
            }
            if (n) gpu::experts_run_y(slab_, at(m.gd, r, EL) + (dptr)((size_t)E * sizeof(f32)), at(m.yg, r, KL), n, sl, rk, c.act_clamp);
        }
        const int nb = bl && cpu ? next_moe(b) : -1;
        const int nr_b = nr;
        gpu::Read rd_b[4];
        for (int i = 0; i < nr; i++) rd_b[i] = rd[i];
        auto predict = [&] {                                  // reads for the block(s) ahead: the best of every row, by rank
            if (!la_on) return;
            lap(PH_QUEUE);
            const f32* lg = m.h_gd.data() + (size_t)B * EL;
            for (int d = 0; d < opt_.lookahead_depth && k.la_tgt[d] >= 0; d++, lg += (size_t)B * (size_t)E) {
                const Blk& t = m.blk[(size_t)k.la_tgt[d]];
                const int pd = d == 0 ? opt_.lookahead : opt_.lookahead2;
                pid.assign((size_t)(B * pd), 0);
                for (int r = 0; r < B; r++) {
                    for (int e = 0; e < E; e++) {
                        const f32 x = lg[(size_t)r * (size_t)E + (size_t)e];
                        const f32 v = (c.bias_in_score_space ? sigmoidf(x) : x) + (t.rbias.empty() ? 0.0f : t.rbias[(size_t)e]);
                        pk[(size_t)e] = v != v ? INFINITY : v;
                    }
                    top_p_ids(pk.data(), E, pd, m.la_ids.data(), m.la_tmp);
                    for (int i = 0; i < pd; i++) pid[(size_t)(i * B + r)] = m.la_ids[(size_t)i];
                }
                prov_->prefetch(t.spec.moe_ord, pid.data(), B * pd);
                stats_.la_ids += (u64)(B * pd);
            }
            lap(PH_LOOKAHEAD);
        };
        if (nb >= 0) {
            predict();
            const u32 g = ++m.bseq;
            if (g == 0x7FFFFFFFu) m.bseq = 0;
            {
                gpu::RunIfScope ri(m.brun_d);
                if ((ahm & 1) && (prov_->pending_misses() > 0 || B * K - (int)m.g_slots.size() >= opt_.gpu_ahead_min_cpu)) {
                    gpu::run_ahead_mat(k.up);
                    if (m.blk[(size_t)b + 1].spec.ffn == 'E') gpu::run_ahead_mat(m.blk[(size_t)b + 1].gate_down);
                    ahead_mixer(b + 1, ah_mix);
                }
                sums(b, mask, w, g);
                tail(b, rd_b, nr_b);
                bp.g = g;
                bp.b = b;
                memcpy(bp.mask, mask, sizeof mask);
                memcpy(bp.w, w, sizeof w);
                for (int i = 0; i < nr_b; i++) bp.rd[i] = rd_b[i];
                bp.nr = nr_b;
                for (int t = b + 1; t < nb; t++) queue_plain(t);
                queue_front(nb, &n_rd, &seq);
            }
            pre_b = skip_to = nb;
            gpu::flush();
            stats_.bell.gates++;
            lap(PH_QUEUE);
            prov_->finish_rows(rin, B, yrow);
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile u32*)m.bell_h = g;
            lap(PH_FINISH);
            continue;
        }
        if (cpu && opt_.flush) gpu::flush();
        predict();
        if (cpu) {
            lap(PH_QUEUE);
            prov_->finish_rows(rin, B, yrow);
            lap(PH_FINISH);
        }
        if (b == last_moe) prov_->moe_done();
        sums(b, mask, w, 0);
        tail(b, rd_b, nr_b);
    }
    if (pre_b >= 0 || bp.g) die("engine: internal error: a doorbell gate is still pending at the end of the pass");
    rows_n_ = B;
    rows_kept_ = 1;
    pos_ += 1;
    stats_.row_passes++;
    stats_.row_rows += (u64)B;
    stats_.row_kept++;
    lap(PH_QUEUE);
    const LogitCands* cd = row_head_(delta);
    stats_.launches += gpu::launch_count() - launches0;
    return cd;
}

const LogitCands* Engine::row_next(f32 delta) {
    if (!rows_n_ || rows_kept_ >= rows_n_) die("engine: row_next: no row left (%d of %d returned)", rows_kept_, rows_n_);
    const u64 launches0 = gpu::launch_count();
    m_->hcur = m_->h + (dptr)((size_t)rows_kept_++ * (size_t)cfg_.dim * sizeof(f32));
    pos_ += 1;
    stats_.row_kept++;
    const LogitCands* cd = row_head_(delta);
    stats_.launches += gpu::launch_count() - launches0;
    return cd;
}

void Engine::rows_end() {
    if (!rows_n_) return;
    Impl& m = *m_;
    if (rows_kept_ < rows_n_)
        for (int b = 0; b < n_run_; b++) {
            Blk& k = m.blk[(size_t)b];
            if (k.gdp) gpu::gdp_load(k.gdp, m.gsnap + (dptr)(((size_t)(rows_kept_ - 1) * m.gsnap_total + m.gsnap_off[(size_t)b]) * sizeof(f32)));
            if (k.att) gpu::attn_truncate(k.att, pos_);
        }
    rows_n_ = 0;
    const auto t0 = std::chrono::steady_clock::now();
    prov_->end_token();
    stats_.sec[PH_END] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats_.tokens++;
}

// The candidates of the row whose hidden state is m.hcur (engine.cpp step_impl's candidate mode): the two-pass head, else the full pass.
const LogitCands* Engine::row_head_(f32 delta) {
    Impl& m = *m_;
    const auto t0 = std::chrono::steady_clock::now();
    auto done = [&] { stats_.sec[PH_LOGITS] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const dptr h = m.hcur;
    bool two = false;
    if (h2_on_ && h2_skip_ > 0) { h2_skip_--; stats_.h2_skipped++; }
    else if (h2_on_) {
        gpu::head2_select(m.h2, h, delta, m.logits, m.h2_scr, m.h2_cap2, m.cand_out, opt_.cand_cap);
        two = true;
        stats_.h2_steps++;
    }
    const int first = std::min(opt_.cand_cap, 254);
    if (two) {
        gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
        if (m.h_cand[2] != 0) {                               // no selection: the full pass, and a pause of the coarse one
            two = false;
            (m.h_cand[2] == 1 ? stats_.h2_full_flag : stats_.h2_full_cap)++;
            h2_backoff_ = h2_backoff_ ? std::min(2 * h2_backoff_, 32) : 1;
            h2_skip_ = h2_backoff_;
            h2_skip_delta_ = delta;
        } else stats_.h2_rows += m.h_cand[3];
    }
    if (!two) {
        head_full_();
        gpu::logits_cand(m.logits, cfg_.vocab, delta, m.cand_scr, m.cand_out, opt_.cand_cap);
        gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
    }
    h2_partial_ = two;
    logits_state_ = 2;
    stats_.cand_steps++;
    stats_.logit_steps++;
    const u32 total = m.h_cand[0];
    cands_ = LogitCands();
    if (total > (u32)opt_.cand_cap) {
        cands_.n = -1;
        done();
        return nullptr;                                       // fetch_logits() gives the whole row
    }
    memcpy(&cands_.max, &m.h_cand[1], 4);
    if (total > (u32)first) gpu::download(m.h_cand.data() + 4 + 2 * (size_t)first, m.cand_out + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
    m.h2_pairs.resize(total);
    for (u32 i = 0; i < total; i++) m.h2_pairs[i] = {m.h_cand[4 + 2 * (size_t)i], m.h_cand[5 + 2 * (size_t)i]};
    std::sort(m.h2_pairs.begin(), m.h2_pairs.end());
    for (u32 i = 0; i < total; i++) { m.cand_id[i] = (int)m.h2_pairs[i].first; memcpy(&m.cand_val[i], &m.h2_pairs[i].second, 4); }
    cands_.n = (int)total;
    cands_.id = m.cand_id.data();
    cands_.val = m.cand_val.data();
    stats_.cand_total += total;
    stats_.cand_fit++;
    if (two) h2_backoff_ = 0;
    done();
    return &cands_;
}
