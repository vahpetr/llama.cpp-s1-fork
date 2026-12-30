/* gen_dflash_conv_body.h -- DFlash2 grouped dynamic depthwise convolution device math. */
#pragma once
#include "gen_common.h"

typedef unsigned int gen_u32;
typedef gen_u32 gen_u32x4 __attribute__((ext_vector_type(4)));

union GenV8 { gen_u32x4 v; gen_u16 h[8]; };

template <int TAPS, int GROUP>
__device__ __forceinline__ void gen_dflash_conv_body(
    const gen_u16* __restrict__ x, const gen_u16* __restrict__ delta,
    const gen_u16* __restrict__ base, gen_u16* __restrict__ out,
    int H, int dpitch, int NG, int vpr, int blockmask, int t, int hv) {
    if (hv >= vpr) return;

    const unsigned off = ((unsigned)hv & 0xFFFFFu) * 8u;
    const unsigned g   = off / (unsigned)GROUP;

    const gen_u16* __restrict__ xrow = x + (long)t * H;
    gen_u16*       __restrict__ orow = out + (long)t * H;
    const gen_u16* __restrict__ drow = delta + (long)t * dpitch;

    GenV8 x0; x0.v = *(const gen_u32x4*)(xrow + off);
    GenV8 b0; b0.v = *(const gen_u32x4*)(base + off);
    const float d0 = gen_bf2f(drow[g]);

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        acc[j] = (gen_bf2f(b0.h[j]) + d0) * gen_bf2f(x0.h[j]);

#pragma unroll
    for (int tap = 1; tap < TAPS; ++tap) {
        const gen_u16* __restrict__ xprev = xrow - (long)tap * H;
        const gen_u16* __restrict__ btap  = base + (long)tap * H;
        const gen_u16* __restrict__ dtap  = drow + (long)tap * NG;
        if ((t & blockmask) >= tap) {
            GenV8 xs; xs.v = *(const gen_u32x4*)(xprev + off);
            GenV8 bt; bt.v = *(const gen_u32x4*)(btap + off);
            const float dt = gen_bf2f(dtap[g]);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] += (gen_bf2f(bt.h[j]) + dt) * gen_bf2f(xs.h[j]);
        }
    }

    GenV8 o;
#pragma unroll
    for (int j = 0; j < 8; ++j) o.h[j] = gen_f2bf(acc[j]);
    *(gen_u32x4*)(orow + off) = o.v;
}
