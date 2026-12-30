# SPDX-License-Identifier: Apache-2.0
"""Derive host-only hooks from the exact 2.14 source; no HIP/driver code."""
from pathlib import Path
src = Path('src')
host = (src / 'libhalo/halo_iqr_layout.cpp').read_text()
hdr = (src / 'kernelcommon/rad_iqr_layout.h').read_text()
def sub(data, old, new):
    if data.count(old) != 1:
        raise ValueError(f'not pinned 2.14 source: {old}')
    return data.replace(old, new)
host = sub(host, '#define RAD_IQR_PFX              halo', '''// Only the internal host copy receives the additional path.
namespace hy41_iqr = halo_iqr;
namespace hy41_enc = halo_enc;
#define hy41_pgeti_or halo_pgeti_or
#define hy41_pgets halo_pgets
extern "C" void r4d_hsimd_iqr_trellis_tile_v2(
    const uint8_t*, int64_t, int, int64_t, uint8_t*);
#define RAD_IQR_PFX              hy41''')
host = sub(host, '#include "rad_iqr_layout.h"', '#include "hy41_layout.h"')
call = '                iqr_trellis_tile(rows, rb, B, g.nkb, d + rt * g.nkb * ub);'
hdr = sub(hdr, call, '''                if (f.kind == kTrellisMad && B == 4 && g.N == 3072 && g.K == 1536 &&
                    g.nkb == 12 && rb == 768 && __builtin_cpu_supports("x86-64-v3")) {
                    r4d_hsimd_iqr_trellis_tile_v2(rows, rb, B, g.nkb, d + rt * g.nkb * ub);
                } else {
    ''' + call + '''
                }''')
(src/'libhalo/hy41_layout.h').write_text(hdr)
(src/'libhalo/hy41_layout.cpp').write_text(host)
