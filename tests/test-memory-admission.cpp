// [TAG_LIVE_ADMISSION] No kernel, model, sysfs or GPU dependencies.
#include "llama-kv-cache.h"
#include "server-common.h"
#include "server-memory-admission.h"
#include "server-prefix-compatible.h"
#include "server-queue.h"

#include <sstream>
#undef NDEBUG
#include <cassert>

static constexpr uint64_t mib = 1u << 20;

struct fixture {
    uint64_t available = 8192;
    uint64_t freeplus = 16384;
    uint64_t swap = 8192;
    uint64_t gtt = 96000;
    const char * reserve = "8192";
    const char * pressure = "0.00";

    bool ok(uint64_t growth, uint64_t copy = 0, ggml_vk_sparse_kv_report * out = nullptr) const {
        std::ostringstream fields;
        fields << "MemFree: " << freeplus*1024 << " kB\nActive(file): 0 kB\nInactive(file): 0 kB\n"
               << "SReclaimable: 0 kB\nSwapFree: " << swap*1024 << " kB\n"
               << "MemAvailable: " << available*1024 << " kB\n";
        std::istringstream mem(fields.str()), psi(std::string("full avg10=") + pressure + " avg60=0.00\n"),
                           used(std::to_string(gtt*mib));
        return !ggml_vk_sparse_kv_admission(mem, psi, used, "109216", growth*mib, 102*mib, reserve, copy*mib, out);
    }
};

static void test_idle_recovery() {
    using policy = server_memory_admission;
    constexpr uint32_t cap = 1048576;
    struct pool {
        fixture sample;
        ggml_vk_sparse_kv_report latest;
        uint64_t resident = 3978*mib;
        bool fail_trim = true;
    } backend;
    llama_sparse_kv kv;
    kv.row_bytes = 544;
    kv.committed = 39*kv.step;
    kv.first = reinterpret_cast<ggml_backend_buffer_t>(&backend);
    kv.check = [](ggml_backend_buffer_t first, size_t bytes) {
        auto & b = *reinterpret_cast<pool *>(first);
        const uint64_t cold = bytes*24;
        const uint64_t growth = cold > b.resident ? cold - b.resident : 0;
        const bool ok = b.sample.ok(growth/mib, 0, &b.latest);
        b.latest.resident = b.resident;
        b.latest.requested = cold;
        b.latest.scratch = 65536;
        return ok;
    };
    kv.resize = [](ggml_backend_buffer_t first, size_t bytes) {
        auto & b = *reinterpret_cast<pool *>(first);
        if (b.fail_trim || bytes) { return false; }
        b.resident = 0;
        return true;
    };
    policy control{true, -1};
    int probes = 0, sheds = 0, delay = 0;
    int64_t now = 0;
    const auto probe = [&](uint64_t n) { ++probes; return kv.admit(n, cap, 256); };
    const auto admit = [&](bool request, uint64_t cells) {
        return control.check(now += 1000001, request, cells, probe, [&] { ++sheds; }, [&](int ms) { delay += ms; });
    };
    const auto short_request = policy::request_cells(16, 1);
    assert(admit(true, short_request) && probes == 1 && !sheds && kv.committed == 319488);
    backend.sample.available = 7309;
    assert(!admit(false, 0) && !backend.latest.growth);
    assert(!admit(true, short_request) && probes == 9 && sheds == 2 && delay == 600);
    const auto before = backend.latest;
    assert(before.valid && !strcmp(before.reason, "MemAvailable") && before.available == 7309*mib &&
           before.reserve - before.available == 883*mib && !before.growth && before.requested == 102*mib);

    policy::interrupted idle{114162, 7};
    assert(idle.matches(114162, 7, false, false, false));
    assert(!policy::interrupted{}.matches(114162, 7, false, false, false)); // normal completion or cancellation
    assert(!idle.matches(114163, 7, false, false, false));
    assert(!idle.matches(114162, 8, false, false, false));
    assert(!idle.matches(114162, 7, true, false, false));
    assert(!idle.matches(114162, 7, false, true, false));
    assert(!idle.matches(114162, 7, false, false, true));
    server_task queued(SERVER_TASK_TYPE_CANCEL);
    queued.id_target = 17;
    assert(server_queue::conflicts_with_reclaim(queued, 17) && !server_queue::conflicts_with_reclaim(queued, 18));
    for (auto type : {SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE}) {
        queued.type = type;
        assert(server_queue::conflicts_with_reclaim(queued, 17));
    }
    queued.type = SERVER_TASK_TYPE_COMPLETION;
    assert(!server_queue::conflicts_with_reclaim(queued, 17));
    queued.id_slot = 0;
    assert(server_queue::conflicts_with_reclaim(queued, 17));

    int trims = 0, rechecks = 0;
    auto drop = [&](uint64_t n) {
        ++trims;
        assert(n == backend.resident);
        return kv.ensure(0, cap, 256);
    };
    auto recheck = [&](ggml_vk_sparse_kv_report & after) {
        ++rechecks;
        const bool ok = probe(short_request);
        after = backend.latest;
        return ok;
    };
    auto owns = [] { return true; };
    auto refused = [&](const ggml_vk_sparse_kv_report & b, uint64_t extra = 0) {
        policy::recovery r;
        r.before = b;
        assert(!r.try_once(extra, owns, drop, recheck) && !r.attempted && !trims && !rechecks);
    };
    assert(!probe(policy::request_cells(346099, 1)) && backend.latest.requested == 4386*mib);
    refused(backend.latest); // a replay of the failed long prompt still cannot fit
    assert(!probe(8192) && backend.latest.requested == 102*mib);
    assert(!probe(8193) && backend.latest.requested == 204*mib);
    refused(before, 2993*mib); // cold KV AND bind scratch AND host copies
    auto bad = before;
    bad.valid = false; refused(bad);
    bad = before; bad.psi = 15; refused(bad);
    bad = before; bad.swap = 8192*mib - 1; refused(bad);
    bad = before; bad.freeplus = 2268*mib - 1; refused(bad);
    bad = before; bad.used = bad.resident - 1; refused(bad);
    bad = before; bad.used = bad.limit + bad.resident - bad.requested + 1; refused(bad);
    bad = before; bad.resident--; refused(bad);
    bad = before; bad.available = UINT64_MAX; refused(bad);
    bad = before; bad.reason = "allocator"; refused(bad);
    assert(!ggml_vk_sparse_kv_fits(before, before.resident + before.step, before.requested, 0));
    policy::recovery r;
    r.before = before;
    assert(!r.try_once(0, [] { return false; }, drop, recheck) && !trims);
    assert(!r.try_once(0, owns, drop, recheck) && trims == 1 && !rechecks && !r.released);
    assert(!r.try_once(0, owns, drop, recheck) && trims == 1 && kv.committed == 319488);

    // Separate requests: trim succeeds but telemetry lags, then full recovery.
    backend.fail_trim = false;
    for (uint64_t available : {7309, 8294, 11313}) {
        kv.committed = 319488;
        backend.resident = before.resident;
        backend.sample.available = available;
        r = {};
        r.before = before;
        const bool ok = r.try_once(mib, owns, drop, recheck);
        assert(r.attempted && ok == (available == 11313) && r.admitted == ok);
        assert(r.released == before.resident && !kv.committed && r.after.growth == 102*mib);
        assert(!r.try_once(0, owns, drop, recheck));
    }
    assert(rechecks == 3 && trims == 4);
}

static void test_memory_diagnostics() {
    using stats = server_sparse_metrics;
    server_task_result_metrics view;
    auto & counts = view.metrics.sparse;
    fixture f;
    ggml_vk_sparse_kv_report before, r;
    f.available = 7309;
    assert(!f.ok(0, 0, &before));
    before.resident = 3978*mib;
    server_task_result_error err;
    err.err_type = ERROR_TYPE_MEMORY_UNAVAILABLE;
    err.memory_details = counts.record(stats::prefill, before, 128*mib);
    auto e = err.to_json();
    assert(e.at("code") == 503 && e.at("type") == "unavailable_error" && e.at("retryable") == true);
    assert(e.at("reason") == "memory_unavailable" && e.at("stage") == "prefill" && e.at("constraint") == "MemAvailable");
    assert(e.at("available_mib") == 7309 && e.at("reserve_mib") == 8192 && e.at("deficit_mib") == 883);
    assert(e.at("resident_kv_mib") == 3978 && e.at("required_growth_mib") == 0 && e.at("released_staging_mib") == 128);
    assert(e.at("recovery") == "not_attempted" && !e.contains("n_ctx"));
    err.err_type = ERROR_TYPE_DEVICE_LOST;
    assert(err.to_json().at("reason") == "device_lost" && !err.to_json().contains("stage"));

    f.available = 11313;
    assert(f.ok(102, 1, &r));
    e = counts.record(stats::admission, r, 0, &before, before.resident, true);
    assert(e.at("recovery") == "admitted" && e.at("released_kv_mib") == 3978 && e.at("before").at("deficit_mib") == 883);
    f.gtt = 109215;
    assert(!f.ok(102, 1, &r));
    e = counts.record(stats::admission, r, 0, &before, before.resident);
    assert(e.at("recovery") == "recheck_failed" && e.at("constraint") == "GTT" && e.at("deficit_mib") == 101);
    r.reason = "allocator";
    e = counts.record(stats::admission, r, 0, &before);
    assert(e.at("recovery") == "release_failed" && e.at("deficit_mib").is_null());
    f = {};
    f.freeplus = 6143;
    assert(!f.ok(0, 1, &r) && counts.record(stats::restore, r).at("deficit_mib") == 2);
    f.swap = 8150;
    assert(!f.ok(0, 0, &r) && counts.record(stats::restore, r).at("deficit_mib") == 42);
    f.pressure = "15.0";
    assert(!f.ok(0, 0, &r) && counts.record(stats::decode, r).at("deficit_mib").is_null());
    f.pressure = "invalid";
    assert(!f.ok(0, 0, &r));
    e = counts.record(stats::decode, r);
    assert(e.at("constraint") == "telemetry" && !e.contains("available_mib"));

    // Independent prompt gate. Preserve the existing 503 message and use only this projection.
    err.err_type = ERROR_TYPE_UNAVAILABLE;
    err.err_msg = "GTT headroom: prompt deferred";
    err.memory_details = counts.record_gtt_timeout(109215.5, 109218.25, 109216);
    e = err.to_json();
    assert(e.at("code") == 503 && e.at("type") == "unavailable_error" && e.at("message") == err.err_msg);
    assert(e.at("reason") == "memory_unavailable" && e.at("retryable") == true && e.at("gate") == "gtt_admission_timeout");
    assert(e.at("stage") == "prefill" && e.at("constraint") == "GTT" && e.at("sample_valid") == true);
    assert(e.at("gtt_used_mib") == 109215.5 && e.at("gtt_projected_mib") == 109218.25);
    assert(e.at("gtt_limit_mib") == 109216 && e.at("deficit_mib") == 2.25);
    assert(!e.contains("available_mib") && !e.contains("resident_kv_mib") && !e.contains("measurement_error"));
    err.memory_details = nullptr;
    assert(!err.to_json().contains("reason"));

    const std::string text = view.to_metrics();
    assert(text.find("llamacpp:sparse_kv_refusals_total{stage=\"prefill\",constraint=\"GTT\"} 1\n") != std::string::npos);
    assert(text.find("llamacpp:sparse_kv_refusals_total{stage=\"prefill\",constraint=\"MemAvailable\"} 1\n") != std::string::npos);
    assert(text.find("llamacpp:sparse_kv_reclaim_attempts_total 3\n") != std::string::npos);
    assert(text.find("llamacpp:sparse_kv_reclaim_admitted_total 1\n") != std::string::npos);
    assert(text.find("llamacpp:sparse_kv_reclaimed_bytes_total " + std::to_string(2*before.resident) + "\n") != std::string::npos);
    assert(counts.released_bytes == 2*before.resident && counts.refusals[stats::admission][stats::allocator] == 1);
    assert(counts.refusals[stats::decode][stats::psi] == 1 && counts.refusals[stats::decode][stats::telemetry] == 1);
    assert(counts.refusals[stats::restore][stats::freeplus] == 1 && counts.refusals[stats::restore][stats::swap_free] == 1);
}

int main() {
    test_idle_recovery();
    test_memory_diagnostics();
    fixture f;
    for (auto growth : {0, 102, 3774}) {
        f.available = 8192 + growth - 1;
        assert(!f.ok(growth));
        f.available++;
        assert(f.ok(growth));
        f.available++;
        assert(f.ok(growth));
    }
    f.available = 8192;
    assert(!f.ok(0, 113));
    f.available += 113;
    assert(f.ok(0, 113));
    f.gtt = 109216; // host-only copy doesn't cost a single GTT byte
    assert(f.ok(0, 113) && !f.ok(1, 0));
    f.gtt = 109217;
    assert(!f.ok(0));
    f = {};
    f.freeplus = 6143;
    assert(!f.ok(0));
    f.freeplus++;
    f.swap--;
    assert(!f.ok(0));
    f.swap++;
    f.pressure = "15";
    assert(!f.ok(0));
    f.pressure = "14.99";
    assert(f.ok(0));
    for (auto bad : {"", "-1", "nan", "8192x", "18446744073709551616"}) {
        f.reserve = bad;
        assert(!f.ok(0));
    }
    f.reserve = nullptr;
    f.available = 102;
    assert(f.ok(0));
    f.reserve = "0";
    f.available--;
    assert(!f.ok(0)); // optional override cannot remove the extra step

    constexpr uint32_t cap = 1048576;
    constexpr uint32_t resident = 688128;
    llama_sparse_kv p;
    assert(p.admit(cap, cap, 256)); // dense, no telemetry dependency
    p.committed = resident;
    p.row_bytes = 544;
    p.first = reinterpret_cast<ggml_backend_buffer_t>(&f);
    p.check = [](ggml_backend_buffer_t opaque, size_t bytes) {
        const auto * probe = reinterpret_cast<fixture *>(opaque);
        const size_t old = 688128*544;
        return probe->ok(bytes > old ? (bytes-old)*24/mib : 0);
    };
    p.resize = p.check;
    f = {};
    f.available = 7086;
    using policy = server_memory_admission;
    std::list<std::string> empty;
    assert(policy::checkpoint_charge(empty) == 1);
    empty.emplace_back();
    assert(policy::checkpoint_charge(empty) == 1);
    empty.emplace_back(113, 'x');
    empty.emplace_back(64, 'x');
    assert(policy::checkpoint_charge(empty) == 113 && empty.size() == 3);
    assert(policy::request_cells(684034, 302045) == 684035);
    assert(policy::request_cells(684034, 0) == 684034);
    assert(policy::request_cells(UINT64_MAX, -1) == UINT64_MAX);
    int probes = 0, sheds = 0, wait_ms = 0;
    policy control;
    const auto run = [&](uint64_t t, bool first, uint32_t rows) {
        return control.check(t, first, rows,
              [&](uint64_t n) { ++probes; return p.admit(n, cap, 256); },
              [&] { ++sheds; },
              [&](int ms) { wait_ms += ms; });
    };
    assert(run(0, true, 684035) && probes == 0);
    control.enabled = true;
    assert(!run(1, true, 684035));
    assert(sheds == 1 && probes == 4 && wait_ms == 300 && p.committed == resident);
    f.available = 8192;
    assert(run(2, true, 684035) && probes == 5);
    assert(!p.admit(684034+302045, cap, 256)); // old overcharge
    assert(!run(3, true, 684034+302045)); // same size as a real PP must be checked
    assert(run(4, true, 684035));
    const int count = probes;
    f.available--;
    for (int i = 1; i < 128; ++i) { assert(run(4+i*7500, false, 0)); }
    assert(probes == count && !run(1000004, false, 0));
    f.available++;
    assert(run(90000000, false, 0));
    assert(!p.ensure(resident+1, cap, 256) && p.growth_failed && p.committed == resident);
    p.growth_failed = false;
    f.available += 102;
    assert(p.ensure(resident+1, cap, 256) && !p.growth_failed);
    assert(p.committed == resident+8192);
    int calls = 0;
    assert(control.check(91, true, 10, [&](uint64_t n) { return n == 10 && ++calls == 2; },
                         [&] { ++sheds; }, [&](int ms) { assert(ms == 100); }));
    assert(calls == 2);
    const auto e = format_error_response("ignored", ERROR_TYPE_MEMORY_UNAVAILABLE);
    assert(e.at("code") == 503 && e.at("type") == "unavailable_error");
    assert(e.at("reason") == "memory_unavailable" && e.at("retryable") == true);
    assert(!server_device_lost() && !e.contains("n_ctx"));
    return 0;
}
