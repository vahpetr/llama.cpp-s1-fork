/* core/server/history.cpp -- see history.h. */
#include "server/history.h"
#include "server/json_partial.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

namespace rad {
namespace server {

namespace {

const double kNone = std::numeric_limits<double>::quiet_NaN();

/* A member's number, or NaN where the object has none. */
double num(const json& o, const char* k) {
    if (!o.is_object() || !o.contains(k)) return kNone;
    const json& v = o[k];
    return v.is_number() ? v.get<double>() : kNone;
}
double num0(const json& o, const char* k) {
    const double v = num(o, k);
    return std::isfinite(v) ? v : 0.0;
}
const json* member(const json& o, const char* k) {
    return o.is_object() && o.contains(k) ? &o[k] : nullptr;
}
std::string text(const json& o, const char* k) {
    if (!o.is_object() || !o.contains(k)) return std::string();
    const json& v = o[k];
    return v.is_string() ? v.get<std::string>() : v.dump();
}

/* Four significant digits: what a chart resolves, and a third of the bytes on the wire. */
void append_round4(std::string& out, double v) {
    if (v == 0.0) v = 0.0;
    char b[32];
    auto [p, ec] = std::to_chars(b, b + sizeof b, v, std::chars_format::general, 4);
    if (ec == std::errc()) {
        out.append(b, (size_t)(p - b));
        return;
    }
    const int n = std::snprintf(b, sizeof b, "%.4g", v);
    if (n > 0) out.append(b, (size_t)n);
}

void append_double(std::string& out, double v) {
    if (!std::isfinite(v)) { out += "null"; return; }
    if (v == 0.0) v = 0.0;
    char b[32];
    auto [p, ec] = std::to_chars(b, b + sizeof b, v);
    if (ec == std::errc()) {
        out.append(b, (size_t)(p - b));
        return;
    }
    out += json(v).dump();
}

double round4(double v) {
    if (v == 0.0) return 0.0;
    char b[32];
    auto [p, ec] = std::to_chars(b, b + sizeof b, v, std::chars_format::general, 4);
    if (ec == std::errc()) {
        double out = v;
        auto [ep, fec] = std::from_chars(b, p, out);
        if (fec == std::errc() && ep == p) return out;
    }
    std::snprintf(b, sizeof b, "%.4g", v);
    return std::strtod(b, nullptr);
}

void put(History::Row& r, const char* k, double v) {
    if (std::isfinite(v)) r.emplace_back(k, v);
}

template <class T>
void append_capped(std::vector<T>& v, T val, size_t cap) {
    if (v.size() == v.capacity())
        v.reserve(std::min(cap, std::max<size_t>(v.capacity() * 2, 64)));
    v.push_back(val);
}

/* A model's state as a level a chart can draw; an unknown state is 0. */
double state_code(const std::string& s) {
    if (s == "resident") return 3;
    if (s == "loading" || s == "closing") return 2;
    if (s == "parked") return 1;
    if (s == "failed") return 4;
    if (s == "waiting") return 5;
    return 0;
}

}  // namespace

/* ------------------------------------------------------------------ rows */

History::Row History::model_row(const json& s, const json* prev, double dt) {
    Row row;
    /* What the model is doing at this sample, from its live requests and the step under way. The
     * counters are published when a step ends, so inside a long step they still describe the one
     * before; the request states and the open step do not lag. */
    bool in_prefill = false, in_decode = false;
    if (const json* rq = member(s, "requests"); rq && rq->is_array())
        for (const json& r : *rq) {
            const std::string st = text(r, "state");
            in_prefill |= st == "prefill";
            in_decode |= st == "decode";
        }
    const double open_phase = num(s, "step_open_phase");
    in_prefill |= open_phase == 0.0 || open_phase == 2.0;
    auto advanced = [&](std::initializer_list<const char*> fields) {
        if (!prev) return true;
        double now = 0, was = 0;
        for (const char* f : fields) {
            now += num0(s, f);
            was += num0(*prev, f);
        }
        return now > was;
    };
    const bool busy = in_prefill || in_decode || num0(s, "running") > 0 || open_phase >= 0.0
                      || (prev && advanced({ "steps" }));
    put(row, "busy", busy ? 1.0 : 0.0);
    /* The decode and prefill rates are the engine's own recent averages, which hold their last
     * value while nothing of their kind runs (the decay is keyed to steps of any kind), so with no
     * work of that kind they read 0. Where such work exists but none of its steps finished since
     * the last sample (a long prefill step holds decode back) the rate is left out, and the page
     * draws through those gaps while the model is busy. */
    if (const double d = num(s, "decode_tps"); std::isfinite(d)) {
        if (advanced({ "steps_decode" })) put(row, "decode", d);
        else if (!in_decode) put(row, "decode", 0.0);
    }
    if (const double p = num(s, "prefill_tps"); std::isfinite(p)) {
        if (in_prefill || advanced({ "steps_prefill", "steps_mixed" })) {
            if (p > 0.0 || !in_prefill) put(row, "prefill", p);
        } else {
            put(row, "prefill", 0.0);
        }
    }
    put(row, "running", num(s, "running"));
    put(row, "waiting", num(s, "waiting"));
    put(row, "preempted", num(s, "preempted"));
    put(row, "flight", num(s, "in_flight"));
    put(row, "hit", num(s, "prefix_hit_rate"));
    put(row, "kvUsed", num(s, "kv_bytes_used"));
    put(row, "kvCap", num(s, "kv_bytes_total"));
    /* The same pool in tokens: held now, what the pool holds at present, and what it could hold
     * with every block of its carve (VRAM lent to the expert slab included). */
    put(row, "kvTokUsed", num(s, "kv_tokens_used"));
    put(row, "kvTokCap", num(s, "kv_tokens_total"));
    if (const double mx = num(s, "kv_tokens_max"); mx > num0(s, "kv_tokens_total"))
        put(row, "kvTokMax", mx);
    /* The pool's bytes split by tokens: what finished turns keep for reuse and what running
     * requests read. */
    {
        const double held = num0(s, "kv_bytes_used"), used = num0(s, "kv_tokens_used");
        const double kept = std::min(num0(s, "kv_tokens_cached"), used);
        const double kept_b = used > 0 ? held * kept / used : 0.0;
        put(row, "kvKept", kept_b);
        put(row, "kvRead", std::max(0.0, held - kept_b));
        put(row, "kvTokKept", kept);
        put(row, "kvTokRead", std::max(0.0, used - kept));
    }
    if (const double best = num(s, "step_ns_decode_best"); best > 0) put(row, "stepBest", best / 1e6);
    const json* jobs = member(s, "jobs");
    if (jobs) {
        put(row, "jobRun", num(*jobs, "running"));
        put(row, "jobDone", num(*jobs, "done"));
    }
    /* A prompt's fresh tokens over its own prefill time, for the requests whose prefill ended
     * since the last sample: the scheduler's rate divides by everything the step loop did, so
     * one short prompt among long decodes would read as a few tokens a second. */
    if (const json* rq = member(s, "requests"); rq && rq->is_array()) {
        std::set<std::string> seen;
        if (prev)
            if (const json* pq = member(*prev, "requests"); pq && pq->is_array())
                for (const json& r : *pq)
                    if (num(r, "prefill_s") > 0) seen.insert(text(r, "id"));
        double sum = 0;
        int n = 0;
        for (const json& r : *rq) {
            const double pf = num(r, "prefill_s"), fresh = num0(r, "prompt") - num0(r, "cached");
            if (pf > 0 && fresh > 0 && !seen.count(text(r, "id"))) {
                sum += fresh / pf;
                ++n;
            }
        }
        if (n) put(row, "prefillRate", sum / n);
    }
    put(row, "encWait", num(s, "encode_pending"));
    if (!prev || !(dt > 0)) return row;
    const json& p = *prev;

    /* The encoder's share of the time between samples, and its items and patches a second. A
     * counter that went back (a reload under the same start) is a gap, not a negative rate.
     * encode_ns grows while a pass runs (Scheduler::take_encodes), so a long pass reads busy on
     * every sample it spans; the clamp only absorbs the jitter between the sampler's clock and
     * the server's. Items and patches count when their pass ends. */
    {
        auto d = [&](const char* f) {
            const double v = num(s, f) - num(p, f);
            return v >= 0 ? v : kNone;
        };
        put(row, "encBusy", std::clamp(d("encode_ns") / (dt * 1e9), 0.0, 1.0));
        put(row, "encRate", d("encode_items") / dt);
        put(row, "encPatch", d("encode_patches") / dt);
    }

    if (jobs)
        if (const json* pj = member(p, "jobs"); pj && num0(*jobs, "done") > num0(*pj, "done"))
            put(row, "jobTime", num(*jobs, "last_ms") / 1000.0);
    put(row, "reqRate", std::max(0.0, (num0(s, "total_requests") - num0(p, "total_requests")) / dt));
    if (const double steps = num0(s, "steps") - num0(p, "steps"); steps > 0)
        put(row, "stepAny", (num0(s, "step_ns") - num0(p, "step_ns")) / steps / 1e6);
    const double dm_completed = num0(s, "steps_mixed_completed") - num0(p, "steps_mixed_completed");
    const double mixed_ns = num0(s, "step_ns_mixed") - num0(p, "step_ns_mixed");
    if (dm_completed > 0 && mixed_ns >= 0) put(row, "stepMixed", mixed_ns / dm_completed / 1e6);
    const double ds = num0(s, "steps_decode") - num0(p, "steps_decode");
    const double dm_steps = num0(s, "steps_mixed") - num0(p, "steps_mixed");
    if (ds > 0) put(row, "step", (num0(s, "step_ns_decode") - num0(p, "step_ns_decode")) / ds / 1e6);
    /* Acceptance is accepted over reached, summed over the draft positions that were verified. */
    {
        const json* dp = member(s, "draft_positions");
        const json* pp = member(p, "draft_positions");
        if (dp && pp && dp->is_array() && pp->is_array() && dp->size() == pp->size()) {
            double reached = 0, accepted = 0;
            for (size_t i = 0; i < dp->size(); ++i) {
                const double dr = num0((*dp)[i], "reached") - num0((*pp)[i], "reached");
                const double da = num0((*dp)[i], "accepted") - num0((*pp)[i], "accepted");
                if (dr > 0) {
                    reached += dr;
                    accepted += da;
                }
            }
            if (reached > 0) put(row, "accept", accepted / reached);
            /* Tokens per step over every step that carried decode rows. Each decode row emits
             * one base token plus the draft tokens accepted for it, so the base count is the
             * rows themselves: position 0 reached once per verify, plus rows that took no draft
             * (`rows_unspec`). Dividing accepted alone by pure-decode steps inflated the figure
             * whenever mixed steps ran alongside. */
            const double decode_rows =
                (dp->empty() ? 0.0 : std::max(0.0, num0((*dp)[0], "reached") - num0((*pp)[0], "reached"))) +
                std::max(0.0, num0(s, "rows_unspec") - num0(p, "rows_unspec"));
            if (reached > 0 && ds + dm_steps > 0) put(row, "tokStep", (accepted + decode_rows) / (ds + dm_steps));
        }
    }
    {
        const json* lk = member(s, "link");
        const json* lp = member(p, "link");
        if (lk && lp) {
            auto d = [&](const char* f) { return std::max(0.0, (num0(*lk, f) - num0(*lp, f)) / dt); };
            put(row, "lkAr", d("ar_bytes"));
            put(row, "lkUp", d("h2d_bytes"));
            put(row, "lkDn", d("d2h_bytes"));
            put(row, "lkSsd", d("ssd_bytes"));
            put(row, "lkStream", d("stream_bytes") + d("kv_stream_bytes"));
        }
    }
    /* KV given up, tokens a second (/stats `kv_dropped`, a counter per from and why). The chart
     * stacks where it went; a drop because nothing could hit it (`dead`) is its own band whichever
     * tier lost it, and a move to the host is drawn though nothing is lost. */
    {
        const json* kd = member(s, "kv_dropped");
        const json* kp = member(p, "kv_dropped");
        if (kd && kp) {
            /* The whys of one from, `dead` alone or every other one; a counter that went back is
             * nothing, not a negative rate. */
            auto sum = [&](const char* from, bool dead) {
                const json* a = member(*kd, from);
                const json* b = member(*kp, from);
                double v = 0;
                if (!a || !b || !a->is_object()) return v;
                for (auto it = a->begin(); it != a->end(); ++it)
                    if ((it.key() == "dead") == dead)
                        v += std::max(0.0, num0(*a, it.key().c_str()) - num0(*b, it.key().c_str()));
                return v / dt;
            };
            put(row, "dropVram", sum("vram", false));
            put(row, "dropDead", sum("vram", true) + sum("host", true));
            put(row, "dropHost", sum("host", false));
            put(row, "dropToHost", sum("vram_to_host", false) + sum("vram_to_host", true));
            put(row, "dropRun", sum("running", false));
            put(row, "dropHit", sum("hit", false));
        }
        const json* sd = member(s, "snapshots_dropped");
        const json* sp = member(p, "snapshots_dropped");
        if (sd && sp) {
            auto d = [&](const char* f) { return std::max(0.0, (num0(*sd, f) - num0(*sp, f)) / dt); };
            put(row, "snapRet", d("retention"));
            put(row, "snapFull", d("store_full"));
            put(row, "snapTtl", d("ttl"));
            put(row, "snapRel", d("release"));
            put(row, "snapDead", d("dead"));
        }
    }
    {
        const json* ex = member(s, "experts");
        const json* xp = member(p, "experts");
        /* Nothing to hit or move while every expert sits in VRAM. */
        const json* tf = ex ? member(*ex, "tiered") : nullptr;
        if (ex && xp && tf && tf->is_boolean() && tf->get<bool>()) {
            if (const double routed = num0(*ex, "routed") - num0(*xp, "routed"); routed > 0)
                put(row, "expHit", (num0(*ex, "routed_res") - num0(*xp, "routed_res")) / routed);
            put(row, "expIn", std::max(0.0, (num0(*ex, "promotions") - num0(*xp, "promotions")) / dt));
            put(row, "expOut", std::max(0.0, (num0(*ex, "demotions") - num0(*xp, "demotions")) / dt));
        }
    }
    return row;
}

History::Row History::fleet_row(const json& f) {
    Row row;
    const json* models = member(f, "models");
    const json* cards = member(f, "cards");
    if (models && models->is_array())
        for (const json& m : *models) row.emplace_back("s:" + text(m, "id"), state_code(text(m, "state")));
    if (!cards || !cards->is_array()) return row;
    for (const json& c : *cards) {
        const std::string card = text(c, "card");
        auto name = [&](const char* k) { return std::string(k) + card; };
        if (const double v = num(c, "busy"); std::isfinite(v)) row.emplace_back(name("busy"), v);
        if (const double v = num(c, "power_w"); std::isfinite(v)) row.emplace_back(name("power"), v);
        if (const double v = num(c, "temp_c"); std::isfinite(v)) row.emplace_back(name("temp"), v);
        if (const double v = num(c, "mem_busy"); std::isfinite(v)) row.emplace_back(name("memb"), v);
        if (const double v = num(c, "sclk_mhz"); std::isfinite(v)) row.emplace_back(name("sclk"), v);
        if (const double v = num(c, "mclk_mhz"); std::isfinite(v)) row.emplace_back(name("mclk"), v);
        if (const double v = num(c, "temp_mem_c"); std::isfinite(v)) row.emplace_back(name("tmem"), v);
        if (const double v = num(c, "fan_pct"); std::isfinite(v)) row.emplace_back(name("fan"), v);
        if (const double v = num(c, "free_bytes"); std::isfinite(v)) row.emplace_back(name("free"), v);
        if (const double v = num(c, "process_bytes"); std::isfinite(v)) row.emplace_back(name("process"), v);
        if (!models || !models->is_array()) continue;
        /* A model's bytes on this card, 0 where it holds none: the stacked memory chart draws a
         * model that left as an empty band, not as a gap. */
        const double ci = num(c, "card");
        for (const json& m : *models) {
            double bytes = 0;
            /* What the model holds on this card now (a loading or partly parked one too), else
             * its claim on each of its cards. */
            const json* by = member(m, "vram_bytes_by_card");
            if (by && by->is_object()) {
                if (const auto it = by->find(card); it != by->end() && it->is_number()) bytes = it->get<double>();
            } else if (const json* on = member(m, "cards"); on && on->is_array()) {
                for (const json& x : *on)
                    if (x.is_number() && x.get<double>() == ci) bytes = num0(m, "vram_bytes_per_card");
            }
            row.emplace_back("c" + card + ":" + text(m, "id"), bytes);
        }
    }
    return row;
}

/* ------------------------------------------------------------------ the ring */

void History::Series::push(double at, const Row& row) {
    /* Kept as it is written out, to the millisecond: a page asks for what came after the last
     * time it was given, and a time kept finer than it was sent would be later than itself. */
    const double ts = std::round(at * 1000.0) / 1000.0;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    size_t i = 0;
    if (t.size() < (size_t)kRows) {
        i = t.size();
        append_capped(t, ts, (size_t)kRows);
        for (auto& [k, col] : c) append_capped(col.v, nan, (size_t)kRows);
        head = t.size() % (size_t)kRows;
    } else {
        i = head;
        t[i] = ts;
        for (auto& [k, col] : c) col.v[i] = nan;
        head = (head + 1) % (size_t)kRows;
    }
    for (const auto& [k, v] : row) {
        auto it = c.find(k);
        if (it == c.end()) {
            Col col;
            col.v.reserve(std::min<size_t>((size_t)kRows, std::max<size_t>(t.capacity(), 64)));
            col.v.assign(t.size(), nan);
            col.last = ts;
            it = c.emplace(k, std::move(col)).first;
        }
        it->second.v[i] = (float)v;
        if (ts > it->second.last) it->second.last = ts;
    }
    /* Drop columns whose newest finite value has aged past kKeepS: write() omits them anyway. */
    for (auto it = c.begin(); it != c.end();) {
        if (ts - it->second.last > (double)kKeepS) it = c.erase(it);
        else ++it;
    }
}

History::Series::Snapshot History::Series::snapshot(double since) const {
    Snapshot snap;
    std::vector<size_t> at;
    const size_t n = t.size();
    if (n > 0) {
        const size_t first = head % n;
        /* The ring holds the hour at its fastest rate, so at one row a second it holds more than the
         * hour: only what is within kKeepS of the latest row is given. */
        const double oldest = t[(head + n - 1) % n] - (double)kKeepS;
        at.reserve(n);
        for (size_t k = 0; k < n; ++k) {
            const size_t i = (first + k) % n;
            if (t[i] > since && t[i] > oldest) at.push_back(i);
        }
    }
    snap.t.reserve(at.size());
    for (size_t i : at) snap.t.push_back(t[i]);
    for (const auto& [name, col] : c) {
        bool any = false;
        for (size_t i : at) {
            if (std::isfinite(col.v[i])) { any = true; break; }
        }
        if (!any) continue;
        std::vector<float> vals;
        vals.reserve(at.size());
        for (size_t i : at) vals.push_back(col.v[i]);
        snap.cols.emplace_back(name, std::move(vals));
    }
    return snap;
}

void History::Series::Snapshot::to_json(json& out) const {
    json times = json::array();
    for (double ts : t) times.push_back(ts);
    json cols_obj = json::object();
    for (const auto& [name, vals] : cols) {
        json a = json::array();
        for (float v : vals) {
            if (std::isfinite(v)) a.push_back(round4((double)v));
            else a.push_back(nullptr);
        }
        cols_obj[name] = std::move(a);
    }
    out["keep_s"] = kKeepS;
    out["t"] = std::move(times);
    out["c"] = std::move(cols_obj);
}

std::string History::Series::Snapshot::write_body(const std::vector<json>* requests,
                                                  const std::string& live) const {
    std::string out;
    out.reserve(128 + t.size() * (12 + cols.size() * 7) + live.size() +
                (requests ? requests->size() * 128 : 0));
    out += "{\"keep_s\":";
    out += std::to_string(kKeepS);
    out += ",\"t\":[";
    for (size_t i = 0; i < t.size(); ++i) {
        if (i) out.push_back(',');
        append_double(out, t[i]);
    }
    out += "],\"c\":{";
    for (size_t ci = 0; ci < cols.size(); ++ci) {
        if (ci) out.push_back(',');
        const auto& [name, vals] = cols[ci];
        if (!json_quote_append(out, name)) out += json(name).dump();
        out += ":[";
        for (size_t i = 0; i < vals.size(); ++i) {
            if (i) out.push_back(',');
            if (std::isfinite(vals[i])) append_round4(out, (double)vals[i]);
            else out += "null";
        }
        out.push_back(']');
    }
    out.push_back('}');
    if (requests) {
        out += ",\"requests\":[";
        for (size_t i = 0; i < requests->size(); ++i) {
            if (i) out.push_back(',');
            out += (*requests)[i].dump();
        }
        out.push_back(']');
    }
    out += ",\"live\":";
    out += live.empty() ? "null" : live;
    out.push_back('}');
    return out;
}

/* ------------------------------------------------------------------ samples */

void History::track_requests(Model& m, const json& stats, double t) {
    auto finish = [&](const json& r) {
        const double fresh = num0(r, "prompt") - num0(r, "cached");
        const double pf = num(r, "prefill_s"), ttft = num(r, "ttft_s"), tps = num(r, "tps");
        json h;
        h["id"] = text(r, "id");
        if (!text(r, "lora").empty()) h["lora"] = text(r, "lora");
        if (!text(r, "session_id").empty()) h["session_id"] = text(r, "session_id");
        h["prompt"] = num0(r, "prompt");
        h["out"] = num0(r, "output");
        h["ctx"] = num0(r, "ctx");
        if (std::isfinite(ttft)) h["ttft"] = ttft; else h["ttft"] = nullptr;
        if (pf > 0 && fresh > 0) h["pf"] = round4(fresh / pf); else h["pf"] = nullptr;
        if (tps > 0) h["tps"] = round4(tps); else h["tps"] = nullptr;
        h["at"] = (int64_t)std::llround(t * 1000.0);
        m.finished.push_back(std::move(h));
        if (m.finished.size() > (size_t)kRequests) m.finished.pop_front();
    };
    std::set<std::string> seen;
    if (const json* rq = member(stats, "requests"); rq && rq->is_array())
        for (const json& r : *rq) {
            const std::string id = text(r, "id");
            if (id.empty()) continue;
            seen.insert(id);
            m.live[id] = r;
            if (text(r, "state") == "done" && m.done.insert(id).second) finish(r);
        }
    /* A request that left the table without being seen done ended between two samples. */
    for (auto it = m.live.begin(); it != m.live.end();) {
        if (seen.count(it->first)) {
            ++it;
            continue;
        }
        if (!m.done.count(it->first)) finish(it->second);
        m.done.erase(it->first);
        it = m.live.erase(it);
    }
}

void History::model_sample(const std::string& id, const json& stats, double t, std::string body) {
    std::lock_guard<std::mutex> lk(mu_);
    Model& m = models_[id];
    m.closed = false;
    m.latest = std::move(body);
    /* Counters start over with the model: a sample of another start is no predecessor. */
    const bool same = m.prev.is_object() && num(m.prev, "started_at") == num(stats, "started_at");
    if (!same) {
        m.live.clear();
        m.done.clear();
    }
    Row row = model_row(stats, same ? &m.prev : nullptr, t - m.prev_t);
    /* The model's cards' figures under the fleet's own column names (busy<c>, memb<c>, ...), from the
     * latest fleet sample: a page that may read this model but not the fleet still sees what its
     * cards are doing while no step runs (an encode, a load). */
    if (const auto it = model_cards_.find(id); it != model_cards_.end() && cards_.is_array())
        for (const json& c : cards_) {
            const std::string card = text(c, "card");
            if (std::find(it->second.begin(), it->second.end(), card) == it->second.end()) continue;
            static const std::pair<const char*, const char*> kCols[] = {
                { "busy", "busy" }, { "power_w", "power" }, { "temp_c", "temp" }, { "mem_busy", "memb" },
                { "sclk_mhz", "sclk" }, { "mclk_mhz", "mclk" }, { "temp_mem_c", "tmem" }, { "fan_pct", "fan" } };
            for (const auto& [k, col] : kCols)
                if (const double v = num(c, k); std::isfinite(v)) row.emplace_back(col + card, v);
        }
    m.series.push(t, row);
    track_requests(m, stats, t);
    m.prev = stats;
    m.prev_t = t;
}

void History::fleet_sample(const json& fleet, double t, std::string body) {
    std::lock_guard<std::mutex> lk(mu_);
    fleet_.push(t, fleet_row(fleet));
    cards_ = json();
    if (const json* c = member(fleet, "cards"); c && c->is_array()) cards_ = *c;
    model_cards_.clear();
    if (const json* ms = member(fleet, "models"); ms && ms->is_array())
        for (const json& m : *ms)
            if (const json* on = member(m, "cards"); on && on->is_array())
                for (const json& x : *on)
                    if (x.is_number()) model_cards_[text(m, "id")].push_back(std::to_string(x.get<long long>()));
    fleet_live_ = std::move(body);
    /* Closed models whose last sample is past the kept hour have nothing left in the window. */
    for (auto it = models_.begin(); it != models_.end();) {
        if (it->second.closed && t - it->second.prev_t > (double)kKeepS) it = models_.erase(it);
        else ++it;
    }
}

bool History::watched(double seconds) const {
    const int64_t at = asked_ns_.load(std::memory_order_relaxed);
    return at != 0 && (double)((int64_t)rad_mono_ns() - at) * 1e-9 < seconds;
}

void History::model_closed(const std::string& id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = models_.find(id); it != models_.end()) {
        it->second.closed = true;
        it->second.latest.clear();
    }
}

void History::forget(const std::string& id) {
    std::lock_guard<std::mutex> lk(mu_);
    models_.erase(id);
}

json History::model_since(const std::string& id, double since) const {
    Series::Snapshot snap;
    std::vector<json> reqs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = models_.find(id);
        if (it != models_.end()) {
            snap = it->second.series.snapshot(since);
            if (std::isfinite(since)) {
                const double since_ms = std::round(since * 1000.0);
                for (const json& h : it->second.finished)
                    /* In whole milliseconds on both sides, as `at` is. */
                    if (num0(h, "at") > since_ms) reqs.push_back(h);
            }
        }
    }
    json out = json::object();
    snap.to_json(out);
    json req_arr = json::array();
    for (json& h : reqs) req_arr.push_back(std::move(h));
    out["requests"] = std::move(req_arr);
    return out;
}

json History::fleet_since(double since) const {
    Series::Snapshot snap;
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap = fleet_.snapshot(since);
    }
    json out = json::object();
    snap.to_json(out);
    return out;
}

std::string History::model_body(const std::string& id, double since) const {
    asked_ns_.store((int64_t)rad_mono_ns(), std::memory_order_relaxed);
    Series::Snapshot snap;
    std::vector<json> reqs;
    std::string live;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = models_.find(id);
        if (it != models_.end()) {
            snap = it->second.series.snapshot(since);
            if (std::isfinite(since)) {
                const double since_ms = std::round(since * 1000.0);
                for (const json& h : it->second.finished)
                    if (num0(h, "at") > since_ms) reqs.push_back(h);
            }
            live = it->second.latest;
        }
    }
    return snap.write_body(&reqs, live);
}

std::string History::fleet_body(double since) const {
    asked_ns_.store((int64_t)rad_mono_ns(), std::memory_order_relaxed);
    Series::Snapshot snap;
    std::string live;
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap = fleet_.snapshot(since);
        live = fleet_live_;
    }
    return snap.write_body(nullptr, live);
}

}  // namespace server
}  // namespace rad
