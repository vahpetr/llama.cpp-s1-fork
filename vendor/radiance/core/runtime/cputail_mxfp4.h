/* cputail_mxfp4.h -- the CPU tail's kernel for NemoChonk's routed experts: OCP MXFP4 weights (e2m1
 * nibbles, one E8M0 exponent a row and 32 of K), ungated, clamped relu^2, E4M3 activations under
 * one power-of-two scale a 32 of K. One expert, one token row, is
 *
 *   h   = w1 (N1 x K1) . a                       a: the card's own quant_act_fp8 32/ue8m0 codes
 *   y   = relu2_clamped(h)                       tanh clamp at `limit`, bf16 after the tanh, bf16 after the square
 *   q,s = quant_act_fp8 32/ue8m0 (y)             E4M3 codes, a power-of-two scale a 32
 *   out = bf16( w2 (N2 x K2) . (q,s) )           K2 == N1; the gather weights it later
 *
 * and it follows what the card computes for these experts: libr4d/r4d_moe_mxfp4.hip (mx_relu2c_f32,
 * mx_quant32_from_lds) and libref/ref_quant.cpp.
 *
 * Exactness. The dot product of a 32-block is an exact integer (activation codes in units of 2^-10,
 * weights doubled): the AVX2 level and the scalar level add the same eight integer lane sums and
 * agree bit for bit, and so does every thread split. Only the f32 additions across blocks round, in
 * one fixed order (eight lanes, then a fixed fold), which differs from the card's order by about
 * 1e-7 of the row. Block sums stay below 2^25 and even, so their f32 image is exact.
 *
 * No state, no allocation: every function works on the caller's buffers, so the pool's workers can
 * split a job by output rows (a multiple of 32 for the first projection).
 *
 * Levels: 0 scalar (the reference, same lane order), 1 AVX2 (+FMA). */
#pragma once
#include <cstddef>
#include <cstdint>

namespace rad {
namespace ctmx {

constexpr int kGroup   = 32;    /* K per activation scale and per E8M0 exponent */
constexpr int kMaxRows = 16;    /* token rows a job: the tail's pass bound */
constexpr int kLevels  = 2;
enum Level { kScalar = 0, kAvx2 = 1 };

/* One projection of one expert, in the pool's byte layout (the card reads the same bytes):
 * codes [N][K/2] bytes, element 2j in the low nibble of byte j; E8M0 [N][K/32] bytes. */
struct Wt {
    const uint8_t* codes = nullptr;
    const uint8_t* e8m0 = nullptr;
    int64_t code_pitch = 0;     /* bytes a row of codes */
    int64_t scale_pitch = 0;    /* bytes a row of exponents */
    int     N = 0, K = 0;       /* K a multiple of 32 */
};

/* A token row's activation for one K, prepared by prep_planes: a = hi * 256 + lo in units of 2^-10
 * (exact for every finite E4M3 code), and the scale of each 32. */
struct Planes {
    const int16_t* lo = nullptr;
    const int16_t* hi = nullptr;
    const float*   sa = nullptr;
};

/* The clamped relu^2 the experts apply (rad_block_latent_moe.h: limit 16, round 1). */
struct Relu2 {
    float limit = 16.0f;
    int   round = 1;            /* bf16 after the tanh, as `routed_round` */
};

/* The highest level this CPU executes; level() is that unless force_level (tests) lowered it. The
 * tail's own selection (ct_isa, RADIANCE_CPU_TAIL_ISA, the RADIANCE_CPU_ISA cap) decides which level
 * the pool asks for; this unit only refuses a level the CPU cannot run. */
int detect_level();
int level();
int force_level(int lvl);
const char* level_name(int lvl);

/* E4M3 codes q[0..K) and their scales to the two int16 planes lo[], hi[] (K entries each). A NaN
 * code (S1111111) is read as 0; the count of them is returned so the caller can say so. */
int prep_planes(const uint8_t* q, int K, int16_t* lo, int16_t* hi);

/* The dot products of rows [n0, n1) of `w` against `nr` (1..kMaxRows) prepared activation rows:
 * out[r * ld + (n - n0)] f32. Rows of `w` are independent, so any split gives the same bits. */
void dot_rows(int lvl, const Wt& w, int n0, int n1, int nr, const Planes* a, float* out, int ld);

/* The pool's AVX2 kernels read an activation row as one f32 plane instead of the two int16 planes:
 * K entries, the E4M3 value times 2^-11 (the block's unit, exact), each 32 laid out as the four
 * 8-lane vectors the block sum takes: elements 2j, 2j+1, 16+2j, 17+2j of the block at [j], [8+j],
 * [16+j], [24+j]. The layout is local to a 32, so a row can be prepared a range of blocks at a time.
 * NaN codes read as 0 and are counted, as prep_planes. */
int prep_f32(const uint8_t* q, int K, float* p);

/* dot_rows on prep_f32 planes `a[r]` with scales `sa[r]`, for a CPU at kAvx2 (the caller checks
 * detect_level()). The bits are dot_rows': a lane's four products and every partial sum of them are
 * even integers below 2^25 times 2^-11, exact in f32, so the block sum is the integer one whatever
 * the order, and the scale step is the same fma in the same order. FMA on f32 lanes instead of four
 * pmaddwd and the int32 fix-up, two weight rows a pass, and the row's scale products from memory. */
void dot_rows_f32(const Wt& w, int n0, int n1, int nr, const float* const* a, const float* const* sa,
                  float* out, int ld);

/* v[0..cols) (cols a multiple of 32) to the card's activation quantiser (quant_act_fp8 32/ue8m0): codes to
 * q[0..cols), power-of-two scales to s[0..cols/32). */
void quant_row(const float* v, int cols, uint8_t* q, float* s);

/* h[0..cols) (cols a multiple of 32) through relu2_clamped and the per-32 E4M3 quantiser: codes to
 * q[0..cols), scales to s[0..cols/32). One token row. */
void relu2_quant_row(const float* h, int cols, const Relu2& p, uint8_t* q, float* s);

/* f32 rows to bf16 (round to nearest even, NaN kept quiet). */
void to_bf16(const float* x, int n, uint16_t* out);

/* The whole expert for one token row on one thread: the reference composition of the above, used by
 * the tests and by a pool that does not split. `scratch_h` holds w1.N floats, `scratch_q` w1.N
 * bytes, `scratch_s` w1.N / 32 floats, `scratch_lo` and `scratch_hi` w1.N int16 each; `a` are the
 * first projection's planes. out gets w2.N bf16 values. */
void expert_row(int lvl, const Wt& w1, const Wt& w2, const Planes& a, const Relu2& p, float* scratch_h,
                uint8_t* scratch_q, float* scratch_s, int16_t* scratch_lo, int16_t* scratch_hi,
                uint16_t* out);

/* ---- one pass (the tail's unit of work) ---------------------------------------------------------
 * A pass is the jobs of one layer: each job is one routed expert and the `n` rows of the pass's edn
 * plane that are routed to it ([row0, row0 + n)); `tok[row]` names the token row of the first
 * projection's activation that edn row reads. The caller owns every buffer (scratch is indexed by
 * edn row), runs prepare_pass once, then every worker t of T calls pass_stage1, all of them meet at a
 * barrier, then every worker calls pass_stage2, and the plane `out` holds the rows. Workers split
 * each job by output rows, so any T gives the same bits. */
struct PassJob {
    Wt  w1, w2;
    int row0 = 0, n = 0;
};
struct Pass {
    int             n_jobs = 0;
    const PassJob*  jobs = nullptr;
    const int32_t*  tok = nullptr;      /* by edn row: the token row it reads */
    const Planes*   act = nullptr;      /* by token row: prepared first-projection activation */
    Relu2           relu2;
    int             lvl = 0;
    /* scratch, one stripe a row of the plane: ld1 >= every job's w1.N */
    int64_t         ld1 = 0;
    float*          h = nullptr;        /* [row][ld1] */
    uint8_t*        q = nullptr;        /* [row][ld1] */
    float*          s = nullptr;        /* [row][ld1 / 32] */
    int16_t*        lo = nullptr;       /* [row][ld1] */
    int16_t*        hi = nullptr;       /* [row][ld1] */
    float*          o = nullptr;        /* [row][ld2] */
    int64_t         ld2 = 0;            /* >= every job's w2.N */
    uint16_t*       out = nullptr;      /* the plane: [row][out_ld] bf16 */
    int64_t         out_ld = 0;
};
/* Item form, for a pool that hands out work by an atomic counter: stage 1 of job j over the 32-column groups
 * [g0, g1), stage 2 over the weight rows [m0, m1). pass_items1 / pass_items2 say how many fixed-size items a
 * job has (item k covers groups [8k, 8k + 8) of w1, rows [48k, 48k + 48) of w2); items of a job are independent. */
constexpr int kItemGroups = 8;
constexpr int kItemRows2  = 48;
inline int pass_items1(const PassJob& j) { return (j.w1.N / kGroup + kItemGroups - 1) / kItemGroups; }
inline int pass_items2(const PassJob& j) { return (j.w2.N + kItemRows2 - 1) / kItemRows2; }
void pass_stage1_item(const Pass& p, int job, int g0, int g1);
void pass_stage2_item(const Pass& p, int job, int m0, int m1);

/* The first projection of worker t of T: rows [t, t+1) / T of every job's w1, then relu^2 and the
 * quantiser on the same 32-column groups, then the second projection's activation planes. */
void pass_stage1(const Pass& p, int t, int T);
/* The second projection of worker t of T (after a barrier over stage 1): rows of every job's w2 to
 * bf16 in the plane. */
void pass_stage2(const Pass& p, int t, int T);

}  // namespace ctmx
}  // namespace rad
