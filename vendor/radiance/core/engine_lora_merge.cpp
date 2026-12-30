/* engine_lora_merge.cpp -- --lora-merge: a generator's adapter combination added into the base
 * weights instead of riding a runtime slot.
 *
 * A slot carries a combination at the slot's rank (--max-lora-rank) and costs every pass a shrink
 * and an expand per targeted GEMM; a combination past that rank is truncated. Merged, the GEMMs
 * read W + sum(s_i B_i A_i) itself: exact at any rank, nothing per step. The price is that the
 * weights hold one combination at a time, so requests are admitted by what the weights hold:
 *
 *   merge_gate(key)   the weights hold `key`: a hold at once. They hold another combination that
 *                     a running request still holds: RAD_E_FULL, and the server's turn queue
 *                     retries (images.cpp), so requests keep their arrival order. Nobody holds
 *                     them: swap, then a hold.
 *   swap              merge_restore() puts back the pristine bytes of every weight the last merge
 *                     changed, then merge_apply() adds the new combination. The pristine bytes are
 *                     copied to pinned host memory the first time a merge touches a weight, so the
 *                     backup costs only what adapters reach, and a restore is a host-to-device
 *                     copy of what the last combination changed.
 *
 * The add itself is the `lora_expand_mm` kernel run over the weight as its `y`: for W
 * [N, K] row-major and a pool's packed factors b [N, R] (with the per-row scale) and a [R, K],
 * y = W, t = diag(scale) b (one row of t per weight row), lora_b = a^T [K, R] as a one-slot pool,
 * scale 1, every row in slot 0: y[n, k] += sum_j a[j, k] t[n, j]. The packing is the slot path's
 * own (lora::pack_modules), so the per-rank geometry of fused and sharded weights is the one the
 * runtime ops use; a combination wider than the sites' rank is packed in rank chunks, each added
 * in turn.
 *
 * Only a weight the GEMM reads as a plain bf16, f16 or f32 [N, K] matrix in VRAM can be merged (a
 * bf16 DiT); a quantised, relaid, offloaded or mapped one is refused with its name, and the base is
 * put back. With auto, a combination the slot would hold exactly (low-rank, total rank within
 * --max-lora-rank) takes a slot on the base weights. docs/LORA-MERGE.md has the numbers. */
#include "engine_priv.h"
#include "lora/lora.h"
#include "plugin/registry.h"
#include "rad_plugin.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace rad {

namespace {

std::string merge_key(const std::vector<Engine::LoraUse>& uses, const std::vector<uint64_t>& versions) {
    std::string k;
    for (size_t i = 0; i < uses.size(); ++i) {
        const double w = uses[i].weight == 0.0 ? 0.0 : uses[i].weight;
        k += (k.empty() ? "" : "|") + uses[i].name + fmt("*%a@%llu", w,
                                                         (unsigned long long)versions[i]);
    }
    return k;
}

std::string heavy_key(const std::vector<Engine::LoraUse>& uses, const std::vector<uint64_t>& versions) {
    std::string k;
    for (size_t i = 0; i < uses.size(); ++i)
        k += (k.empty() ? "" : "|") + uses[i].name + fmt("@%llu", (unsigned long long)versions[i]);
    return k;
}

/* The ranks a combination needs to be held exactly, and whether every module is low-rank. */
int64_t exact_rank(const std::vector<lora::Strength>& ss, int fallback, bool* low_rank) {
    int64_t sum = 0;
    *low_rank = true;
    for (const auto& s : ss) {
        int64_t mx = 0;
        for (const auto& m : s.file->modules()) {
            if (m.kind != lora::FileModule::LORA || !m.t[0] || m.t[0]->shape.empty()) {
                *low_rank = false;
                mx = std::max<int64_t>(mx, fallback);
                continue;
            }
            mx = std::max<int64_t>(mx, m.t[0]->shape[0]);
        }
        sum += mx;
    }
    return sum;
}

int64_t merge_align(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

}  // namespace

void Engine::merge_release() {
    if (!merge_) return;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    struct DevRestore { int d; ~DevRestore() { if (d >= 0) (void)rad_dev_set(d); } } dev_guard{dev_current()};
    for (size_t ri = 0; ri < merge_->ranks.size() && ri < ranks_.size(); ++ri) {
        MergeRank& m = merge_->ranks[ri];
        if (rad_dev_set(ranks_[ri]->device) < 0) continue;
        if (m.scratch) rad_dev_free(m.scratch, RAD_MEM_DEVICE);
        for (auto& [w, p] : m.backup) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
        m = MergeRank{};
    }
    merge_.reset();
}

int Engine::merge_before_park(std::string* err) {
    MergeState* ms = nullptr;
    {
        std::lock_guard<std::mutex> lk(lora_mu_);
        ms = merge_.get();
    }
    if (!ms) return RAD_OK;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    std::lock_guard<std::mutex> lk(ms->mu);
    if (ms->holds > 0) {
        *err = "adapter merge is still held while parking";
        return RAD_E_STATE;
    }
    RAD_TRY(merge_restore(err));
    ms->key.clear();
    /* Release pinned host backups while parked so they do not occupy host RAM beside the parked
     * weights; a merge after restore backs up the restored base weights on demand. */
    for (size_t ri = 0; ri < ms->ranks.size() && ri < ranks_.size(); ++ri) {
        MergeRank& m = ms->ranks[ri];
        if (rad_dev_set(ranks_[ri]->device) < 0) continue;
        if (m.scratch) {
            rad_dev_free(m.scratch, RAD_MEM_DEVICE);
            m.scratch = nullptr;
            m.scratch_bytes = 0;
        }
        for (auto& [w, p] : m.backup) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
        m.backup.clear();
    }
    if (!ranks_.empty()) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

int Engine::gen_adapters_current(const std::vector<LoraUse>& uses,
                                 const std::vector<uint64_t>& versions, std::string* err) const {
    const std::lock_guard lock(lora_lib_mu_);
    for (size_t i = 0; i < uses.size(); ++i) {
        if (unloaded_gen_adapters_.count(uses[i].name)) {
            if (err) *err = "adapter '" + uses[i].name + "' was unloaded; load it before using it again";
            return RAD_E_NOTFOUND;
        }
        const auto it = lora_lib_.find(uses[i].name);
        if (it == lora_lib_.end() || it->second.version != versions[i]) {
            if (err) *err = "adapter '" + uses[i].name + "' changed or was unloaded while preparing request";
            return RAD_E_NOTFOUND;
        }
    }
    return RAD_OK;
}

int Engine::merge_gate(const std::string& key, const std::function<int(std::string*)>& swap,
                       std::shared_ptr<void>* hold, std::string* err,
                       const std::function<int(std::string*)>& validate) {
    MergeState* ms = merge_.get();
    std::lock_guard lk(ms->mu);
    if (validate) RAD_TRY(validate(err));
    if (ms->key != key) {
        if (ms->holds > 0) {
            *err = "the weights hold another adapter combination for running requests";
            return RAD_E_FULL;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string why;
        const int s = swap(&why);
        if (s < 0) {
            /* A half-written merge is no state to serve from: put the base back. */
            std::string e2;
            if (merge_restore(&e2) < 0) {
                RAD_ERR("lora merge: restoring the base after a failed merge: %s", e2.c_str());
                fatal("model %s: the base weights could not be restored", cfg_.served_model_name.c_str());
            }
            ms->key.clear();
            *err = why;
            return s;
        }
        ms->key = key;
        RAD_INFO("lora merge: weights now hold %s (%.0f ms)", key.empty() ? "the base" : key.c_str(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    ++ms->holds;
    *hold = std::shared_ptr<void>(ms, [](void* p) {
        auto* m = static_cast<MergeState*>(p);
        std::lock_guard l(m->mu);
        --m->holds;
    });
    return RAD_OK;
}

int Engine::merge_restore(std::string* err) {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    struct DevRestore { int d; ~DevRestore() { if (d >= 0) (void)rad_dev_set(d); } } dev_guard{dev_current()};
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        MergeRank& m = merge_->ranks[ri];
        if (m.dirty.empty()) continue;
        if (rad_dev_set(r.device) < 0) { *err = fmt("rank %zu: cannot bind its device", ri); return RAD_E_DEVICE; }
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) { *err = "no copy stream"; return RAD_E_DEVICE; }
        int rc = RAD_OK;
        for (rad_weight w : m.dirty) {
            const WeightInfo& wi = r.program.weights[w];
            if (rad_memcpy_async(wi.ptr, m.backup.at(w), wi.stored_bytes, st) < 0) { rc = RAD_E_DEVICE; break; }
            dev_page_invalidate(wi.ptr, wi.stored_bytes);
        }
        const int sy = rad_stream_sync(st);
        rad_stream_destroy(st);
        if (rc < 0 || sy < 0) { *err = fmt("rank %zu: restoring the base weights failed", ri); return RAD_E_DEVICE; }
        m.dirty.clear();
    }
    return RAD_OK;
}

/* One combination, ready for the card: per rank the bias bytes to write and, per weight and rank
 * chunk, a^T and t (the host side of one lora_expand_mm). Built once on the CPU, kept in a small
 * LRU so a swap back to a recent combination is a restore and the launches. */
struct Engine::MergePlan {
    struct Item { rad_weight w; uint32_t dtype; int64_t N, K, Rp; std::vector<uint16_t> bt; std::vector<float> t; };
    struct Bias { rad_weight w; std::vector<uint16_t> vals; };
    std::vector<std::vector<Item>> items;
    std::vector<std::vector<Bias>> biases;
    std::string note, summary;
    int64_t bytes = 0;
};

namespace {
constexpr size_t  kPlanCacheN     = 4;
constexpr int64_t kPlanCacheBytes = (int64_t)8 << 30;
}

int Engine::merge_plan(const std::vector<lora::Strength>& ss, MergePlan* plan, std::string* err) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const auto t_start = clk::now();
    const int site_rank = cfg_.lora.rank(true);
    bool low_rank = true;
    const int rank = (int)std::max<int64_t>(site_rank, exact_rank(ss, site_rank, &low_rank));

    std::map<std::string, lora::Composite> comp;
    lora::ComposeReport rep;
    RAD_TRY(lora::compose(*lora_keys_, ss, rank, &comp, &rep, err));
    std::map<std::string, std::vector<float>> biases;
    RAD_TRY(lora::compose_biases(*lora_keys_, ss, gen_bias_modules_, &rep.skipped, &biases, err));
    if (rep.modules == 0 && biases.empty()) {
        *err = "none of the adapters' modules is a module of this model" +
               (rep.unplaced.empty() ? std::string() : " (" + rep.unplaced[0] + ")");
        return RAD_E_NOTFOUND;
    }
    LoraReplacements repl;
    RAD_TRY(gen_lora_prepare_replacements(comp, biases, &repl, err));
    const double ms_compose = ms_since(t_start);
    const auto t_pack = clk::now();

    int64_t max_r = 0;
    for (const auto& [n, c] : comp) max_r = std::max(max_r, c.r);
    const int64_t chunks = (max_r + site_rank - 1) / site_rank;
    plan->items.assign(ranks_.size(), {});
    plan->biases.assign(ranks_.size(), {});
    std::set<rad_weight> weights;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        const Program& P = r.program;
        std::map<std::string, rad_weight> by_name;
        for (size_t w = 1; w < P.weights.size(); ++w) by_name[P.weights[w].name] = (rad_weight)w;

        /* Bias and row-mixer deltas: the replacement bytes (base + delta) go straight into the
         * weight. */
        size_t i = 0;
        for (const auto& [w, rp] : P.lora_replacements) {
            auto& vals = repl[ri][i++].values;
            const WeightInfo& wi = P.weights[w];
            if (wi.tier != Tier::VRAM || wi.site != Site::Device || !wi.identity || !wi.ptr ||
                wi.stored_dtype != RAD_BF16 || (int64_t)vals.size() * 2 != wi.stored_bytes) {
                *err = "bias operand " + wi.name + " cannot be merged";
                return RAD_E_UNSUPPORTED;
            }
            if (vals == r.lora_base_weights.at(w)) continue;   /* the combination leaves it */
            plan->bytes += (int64_t)vals.size() * 2;
            plan->biases[ri].push_back({ w, std::move(vals) });
        }

        for (int64_t k = 0; k < chunks; ++k) {
            std::map<std::string, lora::Composite> part;
            for (const auto& [name, c] : comp) {
                const int64_t lo = k * site_rank;
                if (c.r <= lo) continue;
                const int64_t n = std::min<int64_t>(site_rank, c.r - lo);
                lora::Composite d;
                d.rows = c.rows; d.K = c.K; d.r = n;
                d.B.resize((size_t)(c.rows * n));
                for (int64_t row = 0; row < c.rows; ++row)
                    std::memcpy(&d.B[(size_t)(row * n)], &c.B[(size_t)(row * c.r + lo)], (size_t)n * 4);
                d.A.assign(c.A.begin() + lo * c.K, c.A.begin() + (lo + n) * c.K);
                part.emplace(name, std::move(d));
            }
            if (part.empty()) continue;
            const std::map<std::string, lora::AdModule> mods = lora::as_modules(part, *lora_keys_);
            std::vector<lora::PackedSite> packed;
            lora::AdapterInfo info;
            RAD_TRY(lora::pack_modules(r.lora_sites, site_rank, mods, &info, &packed, err, /*compact=*/true));
            std::set<int32_t> done;   /* several GEMMs may read one weight (one pool): add once */
            for (const lora::Site& site : r.lora_sites) {
                const int32_t p = site.pool;
                if (p < 0 || (size_t)p >= packed.size() || packed[(size_t)p].empty) continue;
                if (!done.insert(p).second) continue;
                const lora::PackedSite& ps = packed[(size_t)p];
                const auto wit = by_name.find(site.weight);
                if (wit == by_name.end()) { *err = "no weight named " + site.weight; return RAD_E_STATE; }
                const rad_weight w = wit->second;
                const WeightInfo& wi = P.weights[w];
                const int64_t N = site.N_r, K = site.K_r, R = site.R;
                const bool fp = wi.stored_dtype == RAD_BF16 || wi.stored_dtype == RAD_F16 ||
                                wi.stored_dtype == RAD_F32;
                if (wi.tier != Tier::VRAM || wi.site != Site::Device || !wi.identity || !wi.ptr || !fp ||
                    wi.stored_rank != 2 || wi.stored_shape[0] != N || wi.stored_shape[1] != K) {
                    *err = fmt("weight %s is %s [%lld, %lld]%s%s; --lora-merge needs a plain bf16, f16 "
                               "or f32 [%lld, %lld] weight on the card (an unquantised model, all in VRAM)",
                               wi.name.c_str(), rad_dtype_name(wi.stored_dtype),
                               (long long)wi.stored_shape[0], (long long)wi.stored_shape[1],
                               wi.identity ? "" : ", relaid", wi.tier != Tier::VRAM || wi.site != Site::Device ? ", off the card" : "",
                               (long long)N, (long long)K);
                    return RAD_E_UNSUPPORTED;
                }
                const int64_t ru = ps.r_used > 0 ? ps.r_used : R;
                const int64_t Rp = merge_align(ru, 32);
                /* a^T [K, Rp] bf16 and t = diag(scale) b [N, Rp] f32. */
                MergePlan::Item it{ w, wi.stored_dtype, N, K, Rp, std::vector<uint16_t>((size_t)(K * Rp), 0),
                                    std::vector<float>((size_t)(N * Rp), 0.0f) };
                for (int64_t c = 0; c < K; ++c)
                    for (int64_t j = 0; j < ru; ++j) it.bt[(size_t)(c * Rp + j)] = ps.a[(size_t)(j * K + c)];
                for (int64_t n = 0; n < N; ++n)
                    for (int64_t j = 0; j < ru; ++j)
                        it.t[(size_t)(n * Rp + j)] = rad_bf16_to_f32(ps.b[(size_t)(n * R + j)]) * ps.scale[(size_t)n];
                plan->bytes += K * Rp * 2 + N * Rp * 4;
                weights.insert(w);
                plan->items[ri].push_back(std::move(it));
            }
        }
    }
    std::string& n = plan->note;
    if (!rep.unplaced.empty())
        n += fmt("%zu adapter module%s not on this model (%s)", rep.unplaced.size(),
                 rep.unplaced.size() == 1 ? "" : "s", rep.unplaced[0].c_str());
    if (!rep.skipped.empty())
        n += fmt("%s%zu skipped adapter tensor(s) (%s)", n.empty() ? "" : "; ", rep.skipped.size(),
                 rep.skipped.front().c_str());
    if (rep.exact < rep.modules)
        n += fmt("%s%lld module%s approximated at rank %d, keeping at worst %.1f%% (%s)",
                 n.empty() ? "" : "; ", (long long)(rep.modules - rep.exact),
                 rep.modules - rep.exact == 1 ? "" : "s", rank, 100.0 * rep.worst_kept,
                 rep.worst_module.c_str());
    plan->summary = fmt("%lld modules (%lld exact, rank %d in %lld pass%s) into %zu weights, "
                        "composed in %.0f ms and packed in %.0f ms",
                        (long long)rep.modules, (long long)rep.exact, rank, (long long)chunks,
                        chunks == 1 ? "" : "es", weights.size(), ms_compose, ms_since(t_pack));
    return RAD_OK;
}

int Engine::merge_apply(const std::string& key, const std::vector<lora::Strength>& ss,
                        std::string* note, std::string* err) {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    struct DevRestore { int d; ~DevRestore() { if (d >= 0) (void)rad_dev_set(d); } } dev_guard{dev_current()};
    RAD_TRY(merge_restore(err));
    using clk = std::chrono::steady_clock;
    std::shared_ptr<const MergePlan> plan;
    auto& cache = merge_->cache;
    for (auto it = cache.begin(); it != cache.end(); ++it)
        if (it->first == key) {
            plan = it->second;
            cache.splice(cache.begin(), cache, it);
            break;
        }
    const bool cached = plan != nullptr;
    if (!plan) {
        auto p = std::make_shared<MergePlan>();
        RAD_TRY(merge_plan(ss, p.get(), err));
        plan = p;
        cache.emplace_front(key, plan);
        int64_t total = 0;
        for (const auto& entry : cache) total += entry.second->bytes;
        while (cache.size() > 1 && (cache.size() > kPlanCacheN || total > kPlanCacheBytes)) {
            total -= cache.back().second->bytes;
            cache.pop_back();
        }
    }
    const auto t_dev = clk::now();
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        Rank& r = *ranks_[ri];
        const Program& P = r.program;
        MergeRank& m = merge_->ranks[ri];
        if (rad_dev_set(r.device) < 0) { *err = fmt("rank %zu: cannot bind its device", ri); return RAD_E_DEVICE; }
        /* Declared before RankGuard so RankGuard syncs `st` before these staging buffers are
         * destroyed on an early error return. */
        std::vector<int32_t> zeros;
        std::vector<float> ones;
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) { *err = "no merge stream"; return RAD_E_DEVICE; }
        /* Sync before releasing scratch and destroying stack staging vectors on early error,
         * and free the temporary merge scratch on exit so it never stays pinned in VRAM across
         * idle periods or Engine::park(). */
        struct RankGuard {
            RadStream s;
            MergeRank& m;
            ~RankGuard() {
                (void)rad_stream_sync(s);
                rad_stream_destroy(s);
                if (m.scratch) {
                    rad_dev_free(m.scratch, RAD_MEM_DEVICE);
                    m.scratch = nullptr;
                    m.scratch_bytes = 0;
                }
            }
        } guard{st, m};

        /* The pristine bytes of `w`, before its first write. */
        auto backup = [&](rad_weight w) -> int {
            if (m.backup.count(w)) return RAD_OK;
            const WeightInfo& wi = P.weights[w];
            void* h = rad_dev_alloc(wi.stored_bytes, RAD_MEM_HOST_PINNED);
            if (!h) { *err = "no pinned host memory to back up " + wi.name; return RAD_E_NOMEM; }
            if (rad_memcpy_async(h, wi.ptr, wi.stored_bytes, st) < 0 || rad_stream_sync(st) < 0) {
                rad_dev_free(h, RAD_MEM_HOST_PINNED);
                *err = "backing up " + wi.name + " failed";
                return RAD_E_DEVICE;
            }
            m.backup[w] = h;
            return RAD_OK;
        };
        for (const auto& b : plan->biases[ri]) {
            RAD_TRY(backup(b.w));
            m.dirty.insert(b.w);
            if (rad_memcpy_async(P.weights[b.w].ptr, b.vals.data(), (int64_t)b.vals.size() * 2, st) < 0 ||
                rad_stream_sync(st) < 0) {
                *err = "writing the merged " + P.weights[b.w].name + " failed";
                return RAD_E_DEVICE;
            }
            dev_page_invalidate(P.weights[b.w].ptr, P.weights[b.w].stored_bytes);
        }
        std::map<std::tuple<int64_t, int64_t, int64_t>, Resolved> kernels;
        for (const auto& it : plan->items[ri]) {
            const WeightInfo& wi = P.weights[it.w];
            const int64_t N = it.N, K = it.K, Rp = it.Rp;
            if ((int64_t)zeros.size() < N) zeros.assign((size_t)N, 0);
            if ((int64_t)ones.size() < K) ones.assign((size_t)K, 1.0f);
            const int64_t o_bt = 0, o_t = merge_align(o_bt + K * Rp * 2, 256),
                          o_sl = merge_align(o_t + N * Rp * 4, 256), o_sc = merge_align(o_sl + N * 4, 256),
                          bytes = merge_align(o_sc + K * 4, 256);
            if (bytes > m.scratch_bytes) {
                if (m.scratch) rad_dev_free(m.scratch, RAD_MEM_DEVICE);
                m.scratch = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
                m.scratch_bytes = m.scratch ? bytes : 0;
                if (!m.scratch) { *err = fmt("no %lld bytes of card memory to merge with", (long long)bytes); return RAD_E_NOMEM; }
            }
            char* d = (char*)m.scratch;
            RAD_TRY(backup(it.w));
            m.dirty.insert(it.w);
            if (rad_memcpy_async(d + o_bt, it.bt.data(), K * Rp * 2, st) < 0 ||
                rad_memcpy_async(d + o_t, it.t.data(), N * Rp * 4, st) < 0 ||
                rad_memcpy_async(d + o_sl, zeros.data(), N * 4, st) < 0 ||
                rad_memcpy_async(d + o_sc, ones.data(), K * 4, st) < 0) {
                *err = "uploading the merge's factors failed";
                return RAD_E_DEVICE;
            }
            const auto kk = std::make_tuple(N, K, Rp * 4 + (int64_t)(it.dtype == RAD_BF16 ? 0 : it.dtype == RAD_F16 ? 1 : 2));
            auto kit = kernels.find(kk);
            if (kit == kernels.end()) {
                Geometry g;
                g.set_i("M", N); g.set_i("N", K); g.set_i("R", Rp); g.set_i("S", 1);
                g.set_s("dtype", it.dtype == RAD_BF16 ? "bf16" : it.dtype == RAD_F16 ? "f16" : "f32");
                Resolved rs = reg_->resolve("lora_expand_mm", g, RAD_DOMAIN_DEVICE);
                if (!rs) {
                    *err = fmt("no device lora_expand_mm for [%lld, %lld] at rank %lld", (long long)N,
                               (long long)K, (long long)Rp);
                    return RAD_E_UNSUPPORTED;
                }
                kit = kernels.emplace(kk, std::move(rs)).first;
            }
            const Resolved& rs = kit->second;
            RadTensor tt[5]{};
            tt[0].dtype = RAD_F32;  tt[0].rank = 2; tt[0].shape[0] = N; tt[0].shape[1] = Rp;
            tt[0].stride[0] = Rp; tt[0].stride[1] = 1; tt[0].data = d + o_t;
            tt[1].dtype = RAD_I32;  tt[1].rank = 1; tt[1].shape[0] = N; tt[1].stride[0] = 1;
            tt[1].data = d + o_sl;
            tt[2].dtype = RAD_BF16; tt[2].rank = 3; tt[2].shape[0] = 1; tt[2].shape[1] = K;
            tt[2].shape[2] = Rp; tt[2].stride[0] = K * Rp; tt[2].stride[1] = Rp; tt[2].stride[2] = 1;
            tt[2].data = d + o_bt;
            tt[3].dtype = RAD_F32;  tt[3].rank = 2; tt[3].shape[0] = 1; tt[3].shape[1] = K;
            tt[3].stride[0] = K; tt[3].stride[1] = 1; tt[3].data = d + o_sc;
            tt[4].dtype = it.dtype; tt[4].rank = 2; tt[4].shape[0] = N; tt[4].shape[1] = K;
            tt[4].stride[0] = K; tt[4].stride[1] = 1; tt[4].data = wi.ptr;
            RadArgs a{};
            a.t = tt; a.n_t = 5;
            a.p = rs.geom.params(); a.n_p = rs.geom.n_params();
            a.instance = rs.instance;
            const int ls = rs.row->info->launch(&a, st);
            /* The scratch is reused by the next weight. */
            const int sy = ls < 0 ? RAD_OK : rad_stream_sync(st);
            if (ls < 0 || sy < 0) {
                const int rc = ls < 0 ? ls : sy;
                *err = fmt("merging into %s failed (%s)", wi.name.c_str(), rad_strerror(rc));
                return rc;
            }
            dev_page_invalidate(wi.ptr, wi.stored_bytes);
        }
    }
    RAD_INFO("lora merge: %s%s; card %.0f ms%s%s", plan->summary.c_str(), cached ? " (cached)" : "",
             std::chrono::duration<double, std::milli>(clk::now() - t_dev).count(),
             plan->note.empty() ? "" : "; ", plan->note.c_str());
    if (note) *note = plan->note;
    return RAD_OK;
}

int Engine::gen_lora_request(const std::vector<LoraUse>& uses_in, int32_t* slot,
                             std::shared_ptr<void>* hold, std::string* note, std::string* err,
                             bool validate_only) {
    if (cfg_.lora.merge == LoraConfig::kMergeOff || validate_only || !lora_gen_)
        return gen_lora_slot(uses_in, slot, hold, note, err, validate_only);
    *slot = -1;
    hold->reset();
    if (note) note->clear();
    {
        std::lock_guard<std::mutex> lk(lora_mu_);
        if (!merge_) {
            merge_ = std::make_unique<MergeState>();
            merge_->ranks.resize(ranks_.size());
        }
    }
    std::map<std::string, double> by;
    for (const LoraUse& u : uses_in) by[u.name] += u.weight;
    std::vector<LoraUse> uses;
    for (const auto& [n, w] : by) if (w != 0.0) uses.push_back({ n, w });
    auto restore = [this](std::string* e) { return merge_restore(e); };
    if (uses.empty()) return merge_gate("", restore, hold, err);
    /* Range checks and the adapter count are the slot path's; let it refuse. */
    for (const LoraUse& u : uses)
        if (!std::isfinite(u.weight) || std::fabs(u.weight) > 16.0 || uses.size() > 16)
            return gen_lora_slot(uses_in, slot, hold, note, err, false);

    std::vector<AdapterEntry> src(uses.size());
    std::vector<uint64_t> versions;
    for (size_t i = 0; i < uses.size(); ++i) {
        RAD_TRY(resolve_gen_adapter(uses[i].name, &src[i], err));
        versions.push_back(src[i].version);
    }
    const std::string key = merge_key(uses, versions);
    bool merged = cfg_.lora.merge == LoraConfig::kMergeOn;
    std::vector<lora::Strength> ss;
    for (size_t i = 0; i < uses.size(); ++i) {
        if (!src[i].file) {
            const FileRevision* expected = src[i].revision ? &*src[i].revision : nullptr;
            RAD_TRY(snapshot_gen_adapter(src[i].path, &src[i].file, err, expected));
        }
        ss.push_back({ uses[i].name, src[i].file, uses[i].weight });
    }
    auto check_current = [&](std::string* e) { return gen_adapters_current(uses, versions, e); };
    if (cfg_.lora.merge == LoraConfig::kMergeAuto) {
        const std::string hkey = heavy_key(uses, versions);
        std::lock_guard lk(merge_->mu);
        RAD_TRY(gen_adapters_current(uses, versions, err));
        auto it = merge_->heavy.find(hkey);
        if (it == merge_->heavy.end()) {
            bool lr = true;
            const int64_t need = exact_rank(ss, cfg_.lora.rank(true), &lr);
            constexpr size_t kHeavyCap = 1024;
            if (merge_->heavy.size() >= kHeavyCap) merge_->heavy.clear();
            it = merge_->heavy.emplace(hkey, !lr || need > cfg_.lora.rank(true)).first;
            RAD_INFO("lora merge: %s needs rank %lld%s: %s", hkey.c_str(), (long long)need,
                     lr ? "" : " and has full-rank modules", it->second ? "merged" : "a slot");
        }
        merged = it->second;
    }
    if (merged)
        return merge_gate(key, [&](std::string* e) { return merge_apply(key, ss, note, e); }, hold,
                          err, check_current);
    /* A slot over the base weights. */
    std::shared_ptr<void> base;
    RAD_TRY(merge_gate("", restore, &base, err));
    std::shared_ptr<void> sh;
    RAD_TRY(gen_lora_slot(uses_in, slot, &sh, note, err, false));
    auto both = std::make_shared<std::pair<std::shared_ptr<void>, std::shared_ptr<void>>>(base, sh);
    *hold = std::shared_ptr<void>(both, both.get());
    return RAD_OK;
}

}  /* namespace rad */
