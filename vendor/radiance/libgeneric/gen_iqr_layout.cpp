/* gen_iqr_layout.cpp -- the IQR weight layout hooks for libgeneric's moe_gemm_q row
 * (gen_moe_iqr.hip). The implementation is kernelcommon/rad_iqr_layout.h, the one libr4d, libhalo
 * and libr3d instantiate, so an expert is stored in exactly their bytes; the tags are libr4d's
 * ("r4d.iqr.*"), as gen_layout.cpp's are, so a selection mixing this library's row with libr4d's
 * shares one stored weight. The symbols take the prefix `geniq` (gen_iqr.h's `gen_iqr` namespace
 * is a different, embedding-only helper). */
#include "gen_plugin.h"
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "rad_gpu_iqr.h"
#include "rad_gpu_enc.h"

namespace geniq_iqr {
using namespace rad_gpu_iqr;
constexpr uint32_t GENIQ_DT_IQR_W = RAD_GPU_DT_IQR_W;
constexpr uint32_t GENIQ_DT_IQR_S = RAD_GPU_DT_IQR_S;
/* The forms gen_moe_iqr.hip decodes (IQR-V4's feed-forward form) and the V1 tables the shared
 * embedding / logits hooks accept; a form outside them is refused at load, by name. */
RAD_GPU_IQR_HD constexpr bool built(uint32_t w) {
    return rad_gpu_iqr::built_v4(w) || rad_gpu_iqr::built_v1_table(w);
}
}  // namespace geniq_iqr
using geniq_iqr::GENIQ_DT_IQR_W;
using geniq_iqr::GENIQ_DT_IQR_S;
namespace geniq_enc { using namespace rad_gpu_enc; }

static inline long long geniq_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return rad_param_geti(p, n_p, k, dflt);
}
static inline const char* geniq_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

#define RAD_IQR_PFX              geniq
#define RAD_IQR_UPFX             GENIQ
#define RAD_IQR_TAG_PFX          "r4d"
#define RAD_IQR_USE_HSIMD_PAR    0
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 1

#include "rad_iqr_layout.h"
