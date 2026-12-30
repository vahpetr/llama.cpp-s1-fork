// [TAG_RAD1_CPU] Optional bridge to unmodified Radiance 9de96b5f test oracles.
#include "rad1-qwen38.h"

#include "format/encoding.h"
#include "lq_grid.h"
#include "rad_gpu_iqr.h"
#include "runtime/cputail_state.h"

#include <algorithm>

namespace q38 {

floats upstream_decode(const rad1_matrix & m) {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, m.scheme.c_str());
    rad_enc_copy_str(e.transform, m.transform.c_str());
    const void * data[RAD_ENC_MAX_PLANES]{};
    for (auto & p : m.planes) {
        data[e.n_planes] = p.data.data();
        auto & a = e.plane[e.n_planes++];
        rad_enc_copy_str(a.role, p.role.c_str());
        a.dtype = p.dtype;
        a.kind = p.kind;
        a.block[0] = p.br;
        a.block[1] = p.bc;
        a.extent[0] = p.er;
        a.extent[1] = p.ec;
    }
    floats out(m.rows*m.cols);
    // [TAG_RAD1_BLOCKS] Trunk tensors also have slot zero, including I8.
    if (m.scheme == "trellis") {
        require(lq::grid_tcq_decode(&e, m.rows, m.cols, data, 0, m.rows, out.data()) == RAD_OK,
                "grid_tcq_decode failed");
    } else {
        rad::EncodedView v;
        rad::enc_view(e, m.rows, m.cols, data, &v);
        require(rad::enc_decode_rows(v, 0, m.rows, out.data()) == RAD_OK, "enc_decode_rows failed");
    }
    return out;
}

void upstream_project(const device_weights & w, bool gate, size_t rows, size_t cols,
                      const activations & a, float * out, size_t batch) {
    using namespace rad_gpu_iqr;
    int count = 0;
    const auto * kernels = rad::ct_trellis_kernels(&count);
    require(count && kernels[0].level == 3 && avx2() && __builtin_cpu_supports("fma"), "need AVX2+FMA");
    rad::CtFmtParams fp{};
    fp.gu_word = word(Form{kTrellisMad, 4, 0, 16, 0, kRowF32, 7, 0});
    rad::CtJob job{};
    job.gu  = job.dn  = uintptr_t(w.codes.data());
    job.gus = job.dns = uintptr_t(w.scales.data());
    require(batch <= 16, "batch > 16");
    const int8_t * q[16];
    const float * s[16];
    for (size_t b = 0; b < batch; ++b) {
        q[b] = a.codes.data() + b*cols;
        s[b] = a.scales.data() + b*cols/128;
    }
    rad::CtRows ar{q, nullptr, s, int(batch), 0};
    float scratch[16*rad::kCtChunkMax];
    const size_t chunk = gate ? 128 : 64;
    for (size_t r = 0; r < rows; r += chunk) {
        (gate ? kernels[0].gu : kernels[0].dn)(job, r, r+chunk, rows, cols, ar, fp, scratch);
        for (size_t b = 0; b < batch; ++b) {
            std::copy_n(scratch + b*rad::kCtChunkMax, chunk, out + b*rows + r);
        }
    }
}

} // namespace q38
