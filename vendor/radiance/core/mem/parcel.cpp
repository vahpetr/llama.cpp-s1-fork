/* parcel.cpp -- see parcel.h. */
#include "mem/parcel.h"

#include "device/device.h"
#include "rad_device.h"
#include "rad_internal.h"

#include <cstring>

namespace rad {

bool parcel_intersect_intervals(const std::vector<int64_t>& pre_off,
                                const std::vector<int64_t>& pre_len,
                                int64_t d_lo, int64_t d_len,
                                std::vector<ParcelSliceSpan>* out) {
    if (out) out->clear();
    if (d_len <= 0) return true;
    if (d_lo < 0 || pre_off.size() != pre_len.size() || pre_off.empty()) return false;
    const int64_t d_hi = d_lo + d_len;
    int64_t cur = d_lo;
    while (cur < d_hi) {
        int32_t best_r = -1;
        int64_t best_p_lo = 0, best_p_hi = 0;
        for (size_t r = 0; r < pre_off.size(); ++r) {
            if (pre_len[r] <= 0 || pre_off[r] < 0) continue;
            const int64_t p_lo = pre_off[r], p_hi = p_lo + pre_len[r];
            if (p_lo <= cur && cur < p_hi) {
                best_r = (int32_t)r;
                best_p_lo = p_lo;
                best_p_hi = p_hi;
                break; /* lowest covering rank wins deterministically */
            }
        }
        if (best_r < 0) return false;
        const int64_t take = std::min(d_hi, best_p_hi) - cur;
        if (take <= 0) return false;
        if (out) out->push_back({ best_r, cur - best_p_lo, cur - d_lo, take });
        cur += take;
    }
    return true;
}

bool ParcelLayout::snap_effective_offs(const SnapGroup& g, int32_t tp_n,
                                       std::vector<int64_t>* offs) {
    offs->assign((size_t)tp_n, 0);
    if ((int32_t)g.rank_layer_bytes.size() != tp_n || g.total_layer_bytes <= 0) return false;
    if ((int32_t)g.rank_layer_off.size() == tp_n) {
        for (int32_t r = 0; r < tp_n; ++r) {
            const int64_t ro = g.rank_layer_off[(size_t)r], rb = g.rank_layer_bytes[(size_t)r];
            if (ro < 0 || rb < 0 || ro + rb > g.total_layer_bytes) return false;
            (*offs)[(size_t)r] = ro;
        }
        return true;
    }
    int64_t sum = 0;
    bool all_full = true, all_eq = true;
    const int64_t r0 = g.rank_layer_bytes[0];
    for (int32_t r = 0; r < tp_n; ++r) {
        const int64_t rb = g.rank_layer_bytes[(size_t)r];
        if (rb < 0 || rb > g.total_layer_bytes) return false;
        if (rb != g.total_layer_bytes) all_full = false;
        if (rb != r0) all_eq = false;
        sum += rb;
    }
    if (g.replicated || all_full) return all_full; /* all zeros */
    if (g.kind == RAD_KV_LINEAR && !all_eq) return false;
    if (sum != g.total_layer_bytes) return false;
    int64_t off = 0;
    for (int32_t r = 0; r < tp_n; ++r) {
        (*offs)[(size_t)r] = off;
        off += g.rank_layer_bytes[(size_t)r];
    }
    return true;
}

bool ParcelLayout::conv_effective_parts(const SnapGroup& g, int32_t tp_n,
                                        std::vector<std::vector<int64_t>>* out,
                                        std::vector<int64_t>* part_totals) {
    out->clear();
    part_totals->clear();
    if (g.elem_bytes <= 0 || g.conv_slots <= 0 || (int32_t)g.rank_layer_bytes.size() != tp_n)
        return false;
    const int64_t cb = g.conv_slots * g.elem_bytes;
    int64_t tot_ch = 0;
    if (g.replicated) {
        if (g.rank_layer_bytes[0] <= 0 || g.rank_layer_bytes[0] % cb != 0) return false;
        tot_ch = g.rank_layer_bytes[0] / cb;
        for (int32_t r = 1; r < tp_n; ++r)
            if (g.rank_layer_bytes[(size_t)r] != g.rank_layer_bytes[0]) return false;
    } else {
        for (int32_t r = 0; r < tp_n; ++r) {
            if (g.rank_layer_bytes[(size_t)r] < 0 || g.rank_layer_bytes[(size_t)r] % cb != 0)
                return false;
            tot_ch += g.rank_layer_bytes[(size_t)r] / cb;
        }
    }
    if (tot_ch <= 0) return false;
    out->resize((size_t)tp_n);
    if ((int32_t)g.rank_conv_parts.size() == tp_n && !g.rank_conv_parts[0].empty()) {
        const size_t np = g.rank_conv_parts[0].size();
        for (int32_t r = 0; r < tp_n; ++r) {
            if (g.rank_conv_parts[(size_t)r].size() != np) return false;
            int64_t rsum = 0;
            for (int64_t c : g.rank_conv_parts[(size_t)r]) {
                if (c < 0) return false;
                rsum += c;
            }
            if (rsum != g.rank_layer_bytes[(size_t)r] / cb) return false;
            (*out)[(size_t)r] = g.rank_conv_parts[(size_t)r];
        }
        part_totals->assign(np, 0);
        for (size_t p = 0; p < np; ++p) {
            if (g.replicated) {
                (*part_totals)[p] = (*out)[0][p];
                for (int32_t r = 1; r < tp_n; ++r)
                    if ((*out)[(size_t)r][p] != (*part_totals)[p]) return false;
            } else {
                for (int32_t r = 0; r < tp_n; ++r) (*part_totals)[p] += (*out)[(size_t)r][p];
            }
        }
    } else if (g.replicated || tp_n == 1) {
        std::vector<int64_t> parts = !g.conv_parts.empty() ? g.conv_parts : std::vector<int64_t>{ tot_ch };
        int64_t psum = 0;
        for (int64_t c : parts) { if (c < 0) return false; psum += c; }
        if (psum != tot_ch) return false;
        for (int32_t r = 0; r < tp_n; ++r) {
            if (g.rank_layer_bytes[(size_t)r] != tot_ch * cb) return false;
            (*out)[(size_t)r] = parts;
        }
        *part_totals = parts;
    } else {
        if (g.conv_parts.empty()) return false;
        const size_t np = g.conv_parts.size();
        int64_t rsum = 0;
        for (int64_t c : g.conv_parts) { if (c <= 0) return false; rsum += c; }
        if (rsum * tp_n != tot_ch) return false;
        part_totals->assign(np, 0);
        for (size_t p = 0; p < np; ++p) (*part_totals)[p] = g.conv_parts[p] * tp_n;
        for (int32_t r = 0; r < tp_n; ++r) {
            if (g.rank_layer_bytes[(size_t)r] != rsum * cb) return false;
            (*out)[(size_t)r] = g.conv_parts;
        }
    }
    int64_t check_tot = 0;
    for (int64_t t : *part_totals) check_tot += t;
    return check_tot == tot_ch;
}

bool ParcelLayout::conv_align_parts(const SnapGroup& pg, int32_t pre_tp,
                                    const SnapGroup& dg, int32_t dec_tp,
                                    std::vector<std::vector<int64_t>>* pp,
                                    std::vector<std::vector<int64_t>>* dp,
                                    std::vector<int64_t>* tot) {
    std::vector<int64_t> ptot, dtot;
    if (!conv_effective_parts(pg, pre_tp, pp, &ptot) ||
        !conv_effective_parts(dg, dec_tp, dp, &dtot))
        return false;
    auto sum_v = [](const std::vector<int64_t>& v) {
        int64_t s = 0;
        for (int64_t x : v) s += x;
        return s;
    };
    if ((*pp)[0].size() == 1 && (*dp)[0].size() > 1 && (pre_tp == 1 || pg.replicated)) {
        if (sum_v(dtot) != ptot[0]) return false;
        for (auto& v : *pp) v = dtot;
        ptot = dtot;
    } else if ((*dp)[0].size() == 1 && (*pp)[0].size() > 1 && (dec_tp == 1 || dg.replicated)) {
        if (sum_v(ptot) != dtot[0]) return false;
        for (auto& v : *dp) v = ptot;
        dtot = ptot;
    }
    if (ptot != dtot) return false;
    if (tot) *tot = std::move(ptot);
    return true;
}

bool ParcelLayout::conv_slice_spans(const SnapGroup& pg, int32_t pre_tp,
                                    const SnapGroup& dg, int32_t dec_tp,
                                    std::vector<ParcelSnapSpan>* out) {
    if (out) out->clear();
    std::vector<std::vector<int64_t>> pp, dp;
    std::vector<int64_t> ptot;
    if (!conv_align_parts(pg, pre_tp, dg, dec_tp, &pp, &dp, &ptot)) return false;
    std::vector<int64_t> pre_ch_cur((size_t)pre_tp, 0), dec_ch_cur((size_t)dec_tp, 0);
    std::vector<ParcelSliceSpan> spans;
    for (size_t part = 0; part < ptot.size(); ++part) {
        std::vector<int64_t> p_off((size_t)pre_tp, 0), p_len((size_t)pre_tp, 0);
        int64_t po = 0;
        for (int32_t pr = 0; pr < pre_tp; ++pr) {
            p_off[(size_t)pr] = pg.replicated ? 0 : po;
            p_len[(size_t)pr] = pp[(size_t)pr][part];
            if (!pg.replicated) po += p_len[(size_t)pr];
        }
        int64_t doff = 0;
        for (int32_t dr = 0; dr < dec_tp; ++dr) {
            const int64_t d_lo = dg.replicated ? 0 : doff;
            const int64_t d_len = dp[(size_t)dr][part];
            if (!dg.replicated) doff += d_len;
            if (d_len <= 0) continue;
            if (!parcel_intersect_intervals(p_off, p_len, d_lo, d_len, out ? &spans : nullptr))
                return false;
            if (out) {
                for (const ParcelSliceSpan& sp : spans) {
                    out->push_back({ sp.pre_rank, dr,
                                     pre_ch_cur[(size_t)sp.pre_rank] + sp.pre_off,
                                     dec_ch_cur[(size_t)dr] + sp.dec_off, sp.len });
                }
            }
        }
        for (int32_t pr = 0; pr < pre_tp; ++pr) pre_ch_cur[(size_t)pr] += pp[(size_t)pr][part];
        for (int32_t dr = 0; dr < dec_tp; ++dr) dec_ch_cur[(size_t)dr] += dp[(size_t)dr][part];
    }
    return true;
}

bool ParcelLayout::snap_slice_spans(const SnapGroup& pg, int32_t pre_tp,
                                    const SnapGroup& dg, int32_t dec_tp,
                                    std::vector<ParcelSnapSpan>* out) {
    if (out) out->clear();
    std::vector<int64_t> p_offs, d_offs;
    if (!snap_effective_offs(pg, pre_tp, &p_offs) || !snap_effective_offs(dg, dec_tp, &d_offs))
        return false;
    std::vector<ParcelSliceSpan> spans;
    for (int32_t dr = 0; dr < dec_tp; ++dr) {
        const int64_t db = dg.rank_layer_bytes[(size_t)dr];
        if (db <= 0) continue;
        if (!parcel_intersect_intervals(p_offs, pg.rank_layer_bytes, d_offs[(size_t)dr], db,
                                        out ? &spans : nullptr))
            return false;
        if (out) {
            for (const ParcelSliceSpan& sp : spans)
                out->push_back({ sp.pre_rank, dr, sp.pre_off, sp.dec_off, sp.len });
        }
    }
    return true;
}

bool ParcelLayout::paged_exact_match(const ParcelLayout& dec) const {
    if (tp != dec.tp || paged_groups.size() != dec.paged_groups.size()) return false;
    for (size_t gi = 0; gi < dec.paged_groups.size(); ++gi) {
        const PagedGroup& pg = paged_groups[gi];
        const PagedGroup& dg = dec.paged_groups[gi];
        if (pg.replicated != dg.replicated || pg.rank_layer_off != dg.rank_layer_off ||
            pg.rank_layer_bytes != dg.rank_layer_bytes)
            return false;
    }
    return true;
}

bool ParcelLayout::can_slice_to(const ParcelLayout& dec, std::string* why) const {
    auto no = [&](const std::string& r) { if (why) *why = r; return false; };
    if (!valid() || !dec.valid()) return no("a layout is not valid");
    if (base_sig == 0 || dec.base_sig == 0 || block_tokens != dec.block_tokens)
        return no("a base signature is unset or the block size differs");
    if (tp <= 0 || dec.tp <= 0) return no("tp is zero");
    if ((int32_t)rank_ck_off.size() != tp || (int32_t)rank_ck_bytes.size() != tp ||
        (int32_t)dec.rank_ck_off.size() != dec.tp || (int32_t)dec.rank_ck_bytes.size() != dec.tp)
        return no("checkpoint rank tables do not match tp");
    if (paged_groups.size() != dec.paged_groups.size() ||
        snap_groups.size() != dec.snap_groups.size())
        return no("group counts differ");
    for (size_t i = 0; i < paged_groups.size(); ++i) {
        const PagedGroup& pg = paged_groups[i];
        const PagedGroup& dg = dec.paged_groups[i];
        if (pg.n_layers != dg.n_layers || pg.block_size != dg.block_size ||
            pg.per_head_bytes <= 0 || pg.per_head_bytes != dg.per_head_bytes ||
            pg.total_layer_bytes <= 0 || pg.total_layer_bytes != dg.total_layer_bytes)
            return no("paged group: layers, block size, per-head bytes or whole-layer bytes differ (group " +
                      std::to_string(i) + ")");
        if ((int32_t)pg.rank_layer_off.size() != tp || (int32_t)pg.rank_layer_bytes.size() != tp ||
            (int32_t)dg.rank_layer_off.size() != dec.tp ||
            (int32_t)dg.rank_layer_bytes.size() != dec.tp)
            return no("paged group: rank tables do not match tp (group " + std::to_string(i) + ")");
        for (int32_t r = 0; r < tp; ++r) {
            const int64_t rb = pg.rank_layer_bytes[(size_t)r], ro = pg.rank_layer_off[(size_t)r];
            if (rb < 0 || ro < 0 || rb % pg.per_head_bytes != 0 ||
                ro % pg.per_head_bytes != 0 || ro + rb > pg.total_layer_bytes)
                return no("paged group: a producer rank's head span is not whole heads inside the layer (group " +
                          std::to_string(i) + ")");
        }
        for (int32_t r = 0; r < dec.tp; ++r) {
            const int64_t rb = dg.rank_layer_bytes[(size_t)r], ro = dg.rank_layer_off[(size_t)r];
            if (rb < 0 || ro < 0 || rb % pg.per_head_bytes != 0 ||
                ro % pg.per_head_bytes != 0 || ro + rb > pg.total_layer_bytes)
                return no("paged group: a consumer rank's head span is not whole heads inside the layer (group " +
                          std::to_string(i) + ")");
            if (dg.replicated && (rb != pg.total_layer_bytes || ro != 0))
                return no("paged group: a replicated consumer group is not whole (group " +
                          std::to_string(i) + ")");
            if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes, ro, rb))
                return no("paged group: no producer rank holds a consumer rank's heads (group " +
                          std::to_string(i) + ")");
        }
    }
    for (size_t i = 0; i < snap_groups.size(); ++i) {
        const SnapGroup& pg = snap_groups[i];
        const SnapGroup& dg = dec.snap_groups[i];
        if (pg.kind != dg.kind || pg.n_layers != dg.n_layers ||
            pg.ck_dtype != dg.ck_dtype ||
            pg.drafter != dg.drafter || pg.window_blocks != dg.window_blocks)
            return no("state group: kind, layers, dtype, drafter or window differ (group " +
                      std::to_string(i) + ")");
        if ((int32_t)pg.rank_off.size() != tp || (int32_t)pg.rank_layer_bytes.size() != tp ||
            (int32_t)dg.rank_off.size() != dec.tp || (int32_t)dg.rank_layer_bytes.size() != dec.tp)
            return no("state group: rank tables do not match tp (group " + std::to_string(i) + ")");
        if (pg.kind == RAD_KV_CONV) {
            if (pg.conv_width != dg.conv_width || pg.elem_bytes <= 0 ||
                pg.elem_bytes != dg.elem_bytes || pg.conv_slots <= 0 ||
                dg.conv_slots < pg.conv_slots)
                return no("conv group: width, element size or slots differ (group " +
                          std::to_string(i) + ")");
            if (!conv_slice_spans(pg, tp, dg, dec.tp))
                return no("conv group: channels cannot be sliced (group " + std::to_string(i) + ")");
        } else {
            if (pg.total_layer_bytes <= 0 || pg.total_layer_bytes != dg.total_layer_bytes)
                return no("state group: whole-layer bytes differ (group " + std::to_string(i) + ")");
            if (!snap_slice_spans(pg, tp, dg, dec.tp))
                return no("state group: heads cannot be sliced (group " + std::to_string(i) + ")");
        }
    }
    /* Last, so a group that differs is named above: the base signature hashes the groups'
     * widths too, besides the model, vocabulary, cache dtypes and rotary scaling. */
    if (base_sig != dec.base_sig)
        return no("base signature differs (model, vocabulary, cache dtypes or rotary scaling)");
    return true;
}

void slice_parcel_snapshot(void* dst, const ParcelLayout& dec,
                           const void* src, const ParcelLayout& pre) {
    if (!dst || !src) return;
    if (pre.geom_matches(dec)) {
        std::memcpy(dst, src, (size_t)dec.snap_bytes);
        return;
    }
    const char* sbase = static_cast<const char*>(src);
    char* dbase = static_cast<char*>(dst);
    std::vector<ParcelSnapSpan> spans;

    for (size_t gi = 0; gi < dec.snap_groups.size(); ++gi) {
        const ParcelLayout::SnapGroup& pg = pre.snap_groups[gi];
        const ParcelLayout::SnapGroup& dg = dec.snap_groups[gi];
        const int64_t nl = dg.n_layers;

        if (dg.kind == RAD_KV_CONV) {
            const int64_t pre_cb = pg.conv_slots * pg.elem_bytes;
            const int64_t dec_cb = dg.conv_slots * dg.elem_bytes;
            const int64_t pad_cb = dec_cb - pre_cb;
            if (!ParcelLayout::conv_slice_spans(pg, pre.tp, dg, dec.tp, &spans)) continue;
            for (const ParcelSnapSpan& sp : spans) {
                char* dg_p = dbase + dec.rank_ck_off[(size_t)sp.dec_rank] +
                             dg.rank_off[(size_t)sp.dec_rank];
                const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                   pg.rank_off[(size_t)sp.pre_rank];
                const int64_t db = dg.rank_layer_bytes[(size_t)sp.dec_rank];
                const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                for (int64_t l = 0; l < nl; ++l) {
                    char* d = dg_p + l * db + sp.dec_off * dec_cb;
                    const char* s = sg_p + l * pb + sp.pre_off * pre_cb;
                    if (pad_cb == 0) {
                        std::memcpy(d, s, (size_t)(sp.len * dec_cb));
                    } else {
                        for (int64_t c = 0; c < sp.len; ++c) {
                            std::memcpy(d + c * dec_cb, s + c * pre_cb, (size_t)pre_cb);
                            std::memset(d + c * dec_cb + pre_cb, 0, (size_t)pad_cb);
                        }
                    }
                }
            }
        } else {
            const int64_t n_units = (dg.kind == RAD_KV_WINDOW ? dg.window_blocks : 1) * nl;
            if (!ParcelLayout::snap_slice_spans(pg, pre.tp, dg, dec.tp, &spans)) continue;
            for (const ParcelSnapSpan& sp : spans) {
                char* dg_p = dbase + dec.rank_ck_off[(size_t)sp.dec_rank] +
                             dg.rank_off[(size_t)sp.dec_rank];
                const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                   pg.rank_off[(size_t)sp.pre_rank];
                const int64_t db = dg.rank_layer_bytes[(size_t)sp.dec_rank];
                const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                for (int64_t u = 0; u < n_units; ++u)
                    std::memcpy(dg_p + u * db + sp.dec_off, sg_p + u * pb + sp.pre_off,
                                (size_t)sp.len);
            }
        }
    }
}

void P2PParcelArena::free_slabs(std::vector<RankSlab>& slabs, bool* switched) {
    for (RankSlab& rk : slabs) {
        if (!rk.base) continue;
        (void)rad_dev_set(rk.device);
        if (switched) *switched = true;
        rad_dev_free(rk.base, RAD_MEM_DEVICE);
        rk.base = nullptr;
    }
    slabs.clear();
}

void P2PParcelArena::notify_wakes() {
    std::lock_guard<std::mutex> wlk(wake_mu_);
    for (auto& kv : wakes_)
        if (kv.second) kv.second();
}

int P2PParcelArena::open(const std::vector<int>& devices,
                         const std::vector<int64_t>& rank_entry_bytes,
                         int64_t bytes_per_card) {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked();
    if (devices.empty() || devices.size() != rank_entry_bytes.size() || bytes_per_card <= 0)
        return RAD_E_INVAL;
    int64_t max_eb = 0;
    for (int64_t eb : rank_entry_bytes) {
        if (eb < 0) return RAD_E_INVAL;
        if (eb > max_eb) max_eb = eb;
    }
    if (max_eb <= 0) return RAD_E_INVAL;
    const int64_t cap = bytes_per_card / max_eb;
    if (cap <= 0) return RAD_E_INVAL;

    const int prev_dev = dev_current();
    ranks_.resize(devices.size());
    int st = RAD_OK;
    {
        /* Owner 0 keeps shared P2P staging out of single-engine VMem paging so peer GPUs enabled
         * via rad_dev_enable_peer can write to it directly via PCIe P2P. */
        EngineScope unpaged(0, "");
        for (size_t r = 0; r < devices.size(); ++r) {
            ranks_[r].device = devices[r];
            ranks_[r].entry_bytes = rank_entry_bytes[r];
            if (rank_entry_bytes[r] <= 0) continue;
            if (rad_dev_set(devices[r]) != RAD_OK) { st = RAD_E_DEVICE; break; }
            ranks_[r].base = rad_dev_alloc(cap * rank_entry_bytes[r], RAD_MEM_DEVICE);
            if (!ranks_[r].base) { st = RAD_E_NOMEM; break; }
        }
    }
    if (st != RAD_OK) {
        free_slabs(ranks_);
        if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
        return st;
    }
    if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
    cap_slots_ = cap;
    free_count_ = cap;
    cursor_ = 0;
    cap_bytes_per_card_ = cap * max_eb;
    used_.assign((size_t)cap, 0);
    return RAD_OK;
}

int P2PParcelArena::open_snaps(const std::vector<int64_t>& rank_snap_bytes, int64_t max_snaps,
                               const std::vector<RadStream>& streams) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ranks_.empty() || rank_snap_bytes.size() != ranks_.size() || max_snaps <= 0)
        return RAD_E_INVAL;
    if (!streams.empty() && streams.size() != ranks_.size()) return RAD_E_INVAL;
    int64_t max_sb = 0;
    for (int64_t sb : rank_snap_bytes) {
        if (sb < 0) return RAD_E_INVAL;
        if (sb > max_sb) max_sb = sb;
    }
    if (max_sb <= 0) return RAD_E_INVAL;

    const int prev_dev = dev_current();
    free_slabs(snap_ranks_);
    snap_ranks_.assign(ranks_.size(), RankSlab{});
    int st = RAD_OK;
    {
        EngineScope unpaged(0, "");
        for (size_t r = 0; r < ranks_.size(); ++r) {
            snap_ranks_[r].device = ranks_[r].device;
            snap_ranks_[r].entry_bytes = rank_snap_bytes[r];
            if (rank_snap_bytes[r] <= 0) continue;
            if (rad_dev_set(ranks_[r].device) != RAD_OK) { st = RAD_E_DEVICE; break; }
            const int64_t bytes = max_snaps * rank_snap_bytes[r];
            snap_ranks_[r].base = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
            if (!snap_ranks_[r].base) { st = RAD_E_NOMEM; break; }
            RadStream zero_s = (!streams.empty() && r < streams.size()) ? streams[r] : nullptr;
            RadStream tmp_s = nullptr;
            if (!zero_s) {
                if (rad_stream_create(&tmp_s, 0) != RAD_OK) { st = RAD_E_DEVICE; break; }
                zero_s = tmp_s;
            }
            const int zrc = (rad_memset_async(snap_ranks_[r].base, 0, bytes, zero_s) != RAD_OK ||
                             rad_stream_sync(zero_s) != RAD_OK)
                                ? RAD_E_DEVICE
                                : RAD_OK;
            if (tmp_s) rad_stream_destroy(tmp_s);
            if (zrc != RAD_OK) { st = zrc; break; }
        }
    }
    if (st != RAD_OK) {
        free_slabs(snap_ranks_);
        snap_used_.clear();
        cap_snaps_ = snap_free_count_ = snap_cursor_ = snap_bytes_per_card_ = 0;
        if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
        return st;
    }
    if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
    cap_snaps_ = max_snaps;
    snap_free_count_ = max_snaps;
    snap_cursor_ = 0;
    snap_bytes_per_card_ = max_snaps * max_sb;
    snap_used_.assign((size_t)max_snaps, 0);
    return RAD_OK;
}

void P2PParcelArena::close() {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked();
}

void P2PParcelArena::close_locked() {
    const int prev_dev = dev_current();
    bool switched = false;
    free_slabs(snap_ranks_, &switched);
    free_slabs(ranks_, &switched);
    if (switched && prev_dev >= 0) (void)rad_dev_set(prev_dev);
    snap_used_.clear();
    cap_snaps_ = snap_free_count_ = snap_cursor_ = snap_bytes_per_card_ = 0;
    used_.clear();
    cap_slots_ = free_count_ = cursor_ = cap_bytes_per_card_ = 0;
}

int32_t P2PParcelArena::alloc_snap() {
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_snaps_ <= 0 || snap_free_count_ <= 0) return -1;
    for (int64_t i = 0; i < cap_snaps_; ++i) {
        const int64_t pos = (snap_cursor_ + i) % cap_snaps_;
        if (!snap_used_[(size_t)pos]) {
            snap_used_[(size_t)pos] = 1;
            --snap_free_count_;
            snap_cursor_ = (pos + 1) % cap_snaps_;
            return (int32_t)pos;
        }
    }
    return -1;
}

void P2PParcelArena::free_snap(int32_t slot) {
    bool freed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= 0 && slot < cap_snaps_ && snap_used_[(size_t)slot]) {
            snap_used_[(size_t)slot] = 0;
            ++snap_free_count_;
            freed = true;
        }
    }
    if (freed) notify_wakes();
}

int64_t P2PParcelArena::free_snaps_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return snap_free_count_;
}

bool P2PParcelArena::alloc_runs(int64_t n, std::vector<int32_t>* out) {
    out->clear();
    if (n <= 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_slots_ <= 0 || n > free_count_) return false;
    out->reserve((size_t)n);
    int64_t pos = cursor_;
    int64_t scanned = 0;
    while ((int64_t)out->size() < n && scanned < cap_slots_) {
        if (!used_[(size_t)pos]) {
            used_[(size_t)pos] = 1;
            out->push_back((int32_t)pos);
        }
        ++pos;
        if (pos == cap_slots_) pos = 0;
        ++scanned;
    }
    if ((int64_t)out->size() < n) {
        for (int32_t id : *out) used_[(size_t)id] = 0;
        out->clear();
        return false;
    }
    free_count_ -= n;
    cursor_ = pos;
    return true;
}

void P2PParcelArena::free_slots(const std::vector<int32_t>& ids) {
    if (ids.empty()) return;
    bool freed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int32_t id : ids) {
            if (id >= 0 && id < cap_slots_ && used_[(size_t)id]) {
                used_[(size_t)id] = 0;
                ++free_count_;
                freed = true;
            }
        }
    }
    if (freed) notify_wakes();
}

uint64_t P2PParcelArena::add_wake(std::function<void()> fn) {
    if (!fn) return 0;
    std::lock_guard<std::mutex> wlk(wake_mu_);
    const uint64_t id = next_wake_id_++;
    wakes_.emplace_back(id, std::move(fn));
    return id;
}

void P2PParcelArena::remove_wake(uint64_t id) {
    if (id == 0) return;
    std::lock_guard<std::mutex> wlk(wake_mu_);
    wakes_.erase(std::remove_if(wakes_.begin(), wakes_.end(),
                                [id](const auto& kv) { return kv.first == id; }),
                 wakes_.end());
}

int64_t P2PParcelArena::free_slots_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return free_count_;
}

bool P2PStreamSink::push(P2PStreamChunk&& c) {
    std::shared_ptr<P2PParcelArena> drop_arena;
    std::vector<int32_t> drop_slots;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (closed_) {
            if (c.parcel && c.parcel->p2p_arena && !c.slots.empty()) {
                drop_arena = c.parcel->p2p_arena;
                drop_slots.swap(c.slots);
            }
            c.slots.clear();
        } else {
            queue_.push_back(std::move(c));
            pending_.store((int64_t)queue_.size(), std::memory_order_release);
            /* Invoke wake_ under mu_ so close() clearing wake_ under mu_ guarantees no concurrent
             * call can outlive Engine::~Engine() / Scheduler destruction. */
            if (wake_) wake_();
            return true;
        }
    }
    if (drop_arena && !drop_slots.empty()) drop_arena->free_slots(drop_slots);
    return false;
}

void P2PStreamSink::take_all(std::vector<P2PStreamChunk>* out) {
    if (!out) return;
    out->clear();
    std::lock_guard<std::mutex> lk(mu_);
    out->swap(queue_);
    pending_.store(0, std::memory_order_release);
}

void P2PStreamSink::close() {
    std::vector<P2PStreamChunk> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        wake_ = nullptr;
        dropped.swap(queue_);
        pending_.store(0, std::memory_order_release);
    }
    for (P2PStreamChunk& c : dropped) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty())
            c.parcel->p2p_arena->free_slots(c.slots);
        c.slots.clear();
    }
}

KVParcel::~KVParcel() {
    release_p2p_snap();
    if (pool_) pool_->give_back(*this);
}

HostArena* KVParcel::arena() const { return (pool_ && !p2p_arena) ? &pool_->blocks() : nullptr; }

void* KVParcel::snapshot() const {
    return pool_ && snap_slot >= 0 ? pool_->snaps().at(snap_slot) : nullptr;
}

int ParcelPool::open(const ParcelLayout& layout, int64_t cap_bytes, int64_t max_parcels) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!layout.valid() || cap_bytes < layout.slot_bytes || max_parcels <= 0) return RAD_E_INVAL;
    snaps_.close();
    RAD_TRY(blocks_.open(layout.slot_bytes, cap_bytes));
    if (layout.snap_bytes > 0) {
        const int st = snaps_.open(layout.snap_bytes, layout.snap_bytes * max_parcels);
        if (st != RAD_OK) { blocks_.close(); return st; }
    }
    layout_ = layout;
    st_ = Stats{};
    st_.cap_bytes = blocks_.cap_bytes() + (snaps_.enabled() ? snaps_.cap_bytes() : 0);
    return RAD_OK;
}

bool ParcelPool::validate_take_locked(int64_t first_token, int64_t n_tokens,
                                      int64_t* n_out, bool* snap_out) const {
    const int64_t bt = layout_.block_tokens;
    if (!blocks_.enabled() || n_tokens <= 0 || first_token < 0 || first_token > n_tokens ||
        n_tokens % bt != 0 || first_token % bt != 0)
        return false;
    const int64_t n = (n_tokens - first_token) / bt;
    const bool snap = layout_.snap_bytes > 0;
    if (n == 0 && !snap) return false;
    *n_out = n;
    *snap_out = snap;
    return true;
}

void ParcelPool::commit_take_locked(const std::shared_ptr<KVParcel>& p) {
    p->pool_ = shared_from_this();
    ++st_.taken;
    ++st_.parcels;
    st_.in_use_bytes += p->host_bytes();
}

std::shared_ptr<KVParcel> ParcelPool::take(int64_t first_token, int64_t n_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    bool snap = false;
    if (!validate_take_locked(first_token, n_tokens, &n, &snap)) return nullptr;
    if (n > blocks_.free_slots() || (snap && snaps_.full())) { ++st_.refused; return nullptr; }

    auto p = std::make_shared<KVParcel>();
    p->layout = layout_;
    p->first_token = first_token;
    p->n_tokens = n_tokens;
    p->tail_first_entry = first_token / layout_.block_tokens;
    p->slots.reserve((size_t)n);
    while ((int64_t)p->slots.size() < n) {
        int32_t got = 0;
        const int64_t want = std::min<int64_t>(n - (int64_t)p->slots.size(), INT32_MAX);
        const int32_t s = blocks_.alloc_run((int32_t)want, &got);
        if (s < 0 || got <= 0) break;
        for (int32_t i = 0; i < got; ++i) p->slots.push_back(s + i);
    }
    if (snap) p->snap_slot = snaps_.alloc();
    if ((int64_t)p->slots.size() < n || (snap && p->snap_slot < 0)) {
        /* Counted free above under this lock, so only a broken arena comes here. */
        for (int32_t s : p->slots) blocks_.free(s);
        if (p->snap_slot >= 0) snaps_.free(p->snap_slot);
        p->slots.clear();
        p->snap_slot = -1;
        ++st_.refused;
        return nullptr;
    }
    commit_take_locked(p);
    return p;
}

std::shared_ptr<KVParcel> ParcelPool::take_p2p(const ParcelLayout& want, int64_t first_token,
                                               int64_t n_tokens) {
    if (!want.p2p_arena || !want.p2p_arena->enabled()) return nullptr;
    std::unique_lock<std::mutex> lk(mu_);
    int64_t n = 0;
    bool snap = false;
    if (!validate_take_locked(first_token, n_tokens, &n, &snap)) return nullptr;
    if (snap && snaps_.full()) return nullptr;

    const bool streaming = want.p2p_stream_sink && want.p2p_arena->capacity_slots() >= 2;
    std::vector<int32_t> p2p_slots;
    if (!streaming && n > 0 && !want.p2p_arena->alloc_runs(n, &p2p_slots)) return nullptr;

    auto p = std::make_shared<KVParcel>();
    p->layout = layout_;
    p->p2p_arena = want.p2p_arena;
    p->p2p_stream_sink = want.p2p_stream_sink;
    p->p2p_target_layout = want;
    p->p2p_target_layout.p2p_arena.reset();       /* avoid self-cycle / extra ref */
    p->p2p_target_layout.p2p_stream_sink.reset();
    p->p2p_streaming = streaming;
    p->first_token = first_token;
    p->n_tokens = n_tokens;
    p->tail_first_entry = first_token / layout_.block_tokens;
    p->slots = std::move(p2p_slots);
    if (snap) {
        p->snap_slot = snaps_.alloc();
        if (p->snap_slot < 0) {
            std::shared_ptr<P2PParcelArena> drop_arena = std::move(p->p2p_arena);
            std::vector<int32_t> drop_slots;
            drop_slots.swap(p->slots);
            lk.unlock();
            if (drop_arena && !drop_slots.empty()) drop_arena->free_slots(drop_slots);
            return nullptr;
        }
    }
    commit_take_locked(p);
    return p;
}

void ParcelPool::give_back(KVParcel& p) {
    std::shared_ptr<P2PParcelArena> p2p;
    std::vector<int32_t> p2p_slots;
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_.in_use_bytes -= p.host_bytes();
        --st_.parcels;
        if (p.p2p_arena) {
            p2p = std::move(p.p2p_arena);
            p2p_slots.swap(p.slots);
        } else {
            for (int32_t s : p.slots) blocks_.free(s);
        }
        if (p.snap_slot >= 0) snaps_.free(p.snap_slot);
        p.slots.clear();
        p.snap_slot = -1;
    }
    if (p2p && !p2p_slots.empty()) p2p->free_slots(p2p_slots);
}

ParcelPool::Stats ParcelPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

}  /* namespace rad */
