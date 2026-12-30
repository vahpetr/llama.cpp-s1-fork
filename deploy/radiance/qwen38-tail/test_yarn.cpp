// SPDX-License-Identifier: Apache-2.0
// Q38 host calculation. Use the actual parser and architecture header on the same positions.
// Geometry from qwen3.8-next-flash-uncensored-iqr-v4.rad, SHA-256 9de65002f36036fa…
#include "rad_arch.h"
#include "format/rope_override.h"
#include <cassert>
#include <cstdio>

// Host fixture for the read-only metadata dictionary. No builder tracing.
extern "C" const char* rad_meta_gets(const RadModelMeta* m, const char* key, const char* dflt) {
    for (int i = 0; i < m->n_kv; ++i)
        if (std::strcmp(m->kv_key[i], key) == 0) return m->kv_val[i];
    return dflt;
}

static RadYarn coefficients(bool enabled, int64_t capacity) {
    std::vector<std::string> k{"text_config.rope_parameters.rope_type",
        "text_config.rope_parameters.rope_theta", "text_config.rope_parameters.partial_rotary_factor",
        "text_config.max_position_embeddings", "text_config.head_dim"};
    std::vector<std::string> v{"default", "10000000", "0.25", "262144", "256"};
    rad::RopeSpec spec;
    std::string why;
    assert(rad::rope_spec_parse(enabled ? "yarn:4" : "", &spec));
    assert(rad::rope_override_group(k, v, spec, "", 262144, &why));
    std::vector<const char*> keys, values;
    for (size_t i = 0; i < k.size(); ++i) {
        keys.push_back(k[i].c_str());
        values.push_back(v[i].c_str());
    }
    RadModelMeta m{};
    m.n_kv = (int)k.size();
    m.kv_key = keys.data();
    m.kv_val = values.data();
    rad::arch::Geom g{};
    g.max_ctx = capacity;
    g.theta = 1.0e7f;
    assert(rad::arch::yarn_from(g, &m, "", 64) == RAD_OK);
    assert(g.rope_scale == 1.0f);
    return g.yarn;
}
struct Phase { float frequency, c, s; };

static Phase row(const RadYarn& y, int p, int i) {
    // Same expression as gen_qk_norm_rope_gate.hip:240–249. std::cos/sin are host libm.
    const float inv = y.frequency(1.0f / std::pow(1.0e7f, (float)(2*i) / 64.0f), i);
    return {inv, std::cos((float)p * inv) * y.magnitude, std::sin((float)p * inv) * y.magnitude};
}

int main() {
    const auto a = coefficients(false, 262144), b = coefficients(true, 1048576);
    assert(a.factor == 0 && a.magnitude == 1 && b.factor == 4 && b.low == 14 && b.high == 22);
    assert(std::fabs(b.magnitude - (1.0 + 0.1 * std::log(4.0))) < 1e-7);
    std::printf("rot=64 orig=262144 factor=%g low=%g high=%g magnitude=%.9g\n", b.factor, b.low, b.high, b.magnitude);
    int changed = 0, pairs = 0;
    for (const int p : {0, 1, 63, 512, 2431, 262143, 262144}) {
        for (int i = 0; i < 32; ++i) {
            const auto one = row(a, p, i), four = row(b, p, i);
            const auto native_long = row(coefficients(false, 1048576), p, i);
            const auto scaled_short = row(coefficients(true, 262144), p, i);
            assert(native_long.c == one.c && native_long.s == one.s);
            assert(scaled_short.c == four.c && scaled_short.s == four.s);
            assert(i > 14 || one.frequency == four.frequency);
            assert(i < 22 || one.frequency / 4.0f == four.frequency);
            assert(i <= 14 || i >= 22 || (one.frequency / 4 < four.frequency && four.frequency < one.frequency));
            if (four.c != one.c || four.s != one.s) ++changed;
            ++pairs;
            if ((p == 2431 && (i == 0 || i == 14 || i == 18 || i == 22 || i == 31))
                || (i == 22 && (p < 2 || p >= 262143)))
                std::printf("p=%d i=%d ratio=%.6f cos=%.9g/%.9g sin=%.9g/%.9g\n", p, i,
                    four.frequency / one.frequency, one.c, four.c, one.s, four.s);
        }
    }
    assert(changed == pairs);
    std::printf("native vs yarn:4 changed=%d/%d, capacity-only changes=0\n", changed, pairs);
}
