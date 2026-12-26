// [TAG_LIVE_ADMISSION] No kernel, model, sysfs or GPU dependencies.
#include "llama-kv-cache.h"
#include "server-common.h"
#include "server-memory-admission.h"
#include "server-prefix-compatible.h"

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

    bool ok(uint64_t growth, uint64_t copy = 0) const {
        std::ostringstream fields;
        fields << "MemFree: " << freeplus*1024 << " kB\nActive(file): 0 kB\nInactive(file): 0 kB\n"
               << "SReclaimable: 0 kB\nSwapFree: " << swap*1024 << " kB\n"
               << "MemAvailable: " << available*1024 << " kB\n";
        std::istringstream mem(fields.str()), psi(std::string("full avg10=") + pressure + " avg60=0.00\n"),
                           used(std::to_string(gtt*mib));
        return !ggml_vk_sparse_kv_admission(mem, psi, used, "109216", growth*mib, 102*mib, reserve, copy*mib);
    }
};

int main() {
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
