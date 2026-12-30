// [TAG_RAD1_CPU] Optional bridge to unmodified Radiance 9de96b5f.
// Separate translation units keep libhalo's private namespaces distinct.
#include "rad1-qwen38-hip.h"
#include <stdexcept>

#ifdef Q38_DONOR_GU
#include "halo_moe_iqr.hip"

void q38_donor_gu(q38_args v) {
    using fmt = FormT<kTrellisMad, 4, 0, 16, 0, kRowF32>;
    const IqrCls c{v.tables, v.tables+1, 1280, 2560, 640, 0};
    // launch_form for one sorted token, wide K, two parts and two classes.
    moe_iqr_kernel<fmt, 4, 1, false, 1, 1, HaloUnchained><<<dim3(1, 80), 128>>>(
        v.a, v.scale, c, c, c, c, v.route, v.route+1, v.y, nullptr,
        1, 640, 1, 0, 2560, 20, 1280, (2u << 8) | 2u, 8, uint32_t((1ull << 32)/40 + 1));
}
#else
#include "halo_moe_gemv.hip"

void q38_donor_dn(q38_args v) {
    const Cls c{v.tables, v.tables+1, 0, 0, 2560, 640, 320, 10};
    const Route r{v.a, v.scale, v.route, v.route+1, v.y, 1, 2560, 1, 1, 640, 5, 2560, 128, 1, 1, 1};
    static const Lv table = [] {
        Lv t{};
        if (!lv_of(&t)) {
            throw std::runtime_error("donor W4NL table");
        }
        return t;
    }();
    moe_w4nl_gemv_kernel<HaloUnchained, false><<<20, 256>>>(r, c, c, table);
}
#endif
