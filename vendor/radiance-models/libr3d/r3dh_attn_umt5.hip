/* Ported from libr4d/r4d_attn_dense_bf16.hip's UMT5 section, verbatim but for the
 * r4d_ -> r3dh_ rename (wave 2, worker F): the UMT5 kernel is pure scalar (no WMMA,
 * no gfx12 intrinsic), so the body is unchanged; libr4d is the control for the row.
 * The file's dense-kernel section is NOT ported -- libr3d serves those geometries
 * from libhalo's halo_attn_dense_bf16.hip, already compiled here. */
#include "rad_umt5_attention.h"
#include "r3dh_args.h"
#include "r3dh_common.h"

#include <hip/hip_runtime.h>
#include <cmath>


namespace {

__device__ __forceinline__ float umt5_round_bf16(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}

// A wave owns one query row and head. Its scores stay in LDS so the
// probabilities can round after the entire segment's f32 softmax.
__global__ __launch_bounds__(32) void umt5_attention(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const int* __restrict__ cu,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ out,
    int rows, int segments, int64_t q_ld, int64_t k_ld, int64_t v_ld,
    int64_t bias_ld, int64_t out_ld) {
    constexpr int hd = rad_umt5::head_width;
    __shared__ float scores[rad_umt5::max_tokens];
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (cu[0] != 0 || cu[segments] != rows) return;
    int lo = 0, hi = segments;
    while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (cu[mid] <= row) lo = mid;
        else hi = mid;
    }
    const int begin = cu[lo], end = cu[lo + 1];
    if (begin < 0 || begin > row || end <= row || end > rows ||
        end - begin > rad_umt5::max_tokens) return;
    const int length = end - begin;
    const int col = head * hd + lane;
    const uint16_t* qr = q + row * q_ld + col;
    const float q0 = bf16_to_f32(qr[0]), q1 = bf16_to_f32(qr[32]);
    for (int j = 0; j < length; ++j) {
        const uint16_t* kr = k + (begin + j) * k_ld + col;
        float dot = q0 * bf16_to_f32(kr[0]) + q1 * bf16_to_f32(kr[32]);
        for (int offset = 16; offset > 0; offset /= 2) dot += __shfl_xor(dot, offset, 32);
        if (lane == 0) {
            const int bucket = rad_umt5::bucket(begin + j - row);
            scores[j] = umt5_round_bf16(umt5_round_bf16(dot) + bf16_to_f32(bias[bucket * bias_ld + head]));
        }
    }
    __syncthreads();
    float max_score = -INFINITY;
    for (int j = lane; j < length; j += 32) max_score = fmaxf(max_score, scores[j]);
    for (int offset = 16; offset > 0; offset /= 2)
        max_score = fmaxf(max_score, __shfl_xor(max_score, offset, 32));
    __syncthreads();
    float sum = 0.0f;
    for (int j = lane; j < length; j += 32) {
        const float weight = expf(scores[j] - max_score);
        scores[j] = weight;
        sum += weight;
    }
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor(sum, offset, 32);
    __syncthreads();
    float value0 = 0.0f, value1 = 0.0f;
    for (int j = 0; j < length; ++j) {
        const float p = umt5_round_bf16(scores[j] / sum);
        const uint16_t* vr = v + (begin + j) * v_ld + col;
        value0 += p * bf16_to_f32(vr[0]);
        value1 += p * bf16_to_f32(vr[32]);
    }
    uint16_t* dst = out + row * out_ld + col;
    dst[0] = f32_to_bf16(value0);
    dst[32] = f32_to_bf16(value1);
}

} // namespace

extern "C" int r3dh_rad_attn_umt5(const RadArgs* a, RadStream stream) {
    const RadTensor* matrices[] = { r3dh_opt(a, 0), r3dh_opt(a, 1), r3dh_opt(a, 2), r3dh_opt(a, 5) };
    const RadTensor *cu = r3dh_opt(a, 3), *bias = r3dh_opt(a, 4);
    for (const RadTensor* matrix : matrices)
        if (!matrix) return R3DH_NO(RAD_E_INVAL);
    if (!cu || !bias) return R3DH_NO(RAD_E_INVAL);
    if (cu->rank != 1 || cu->shape[0] < 2) return R3DH_NO(RAD_E_SHAPE);
    const int64_t heads = r3dh_geti_or(a, "heads", 0), segments = cu->shape[0] - 1;
    int64_t rows = 0;
    const int status = rad_umt5::validate(matrices, cu, bias, heads, segments, rows);
    if (status < 0) return R3DH_NO(status);
    hipLaunchKernelGGL(umt5_attention, dim3(static_cast<unsigned>(rows), static_cast<unsigned>(heads)),
                       dim3(32), 0, (hipStream_t)stream,
                       static_cast<const uint16_t*>(matrices[0]->data),
                       static_cast<const uint16_t*>(matrices[1]->data),
                       static_cast<const uint16_t*>(matrices[2]->data),
                       static_cast<const int*>(cu->data), static_cast<const uint16_t*>(bias->data),
                       static_cast<uint16_t*>(matrices[3]->data),
                       static_cast<int>(rows), static_cast<int>(segments),
                       matrices[0]->stride[0], matrices[1]->stride[0], matrices[2]->stride[0],
                       bias->stride[0], matrices[3]->stride[0]);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}
