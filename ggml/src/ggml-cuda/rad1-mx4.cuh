#pragma once

#include "common.cuh"

bool ggml_hip_rad1_mx4_supported(int device, const ggml_tensor * op);
void ggml_hip_rad1_mx4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_hip_rad1_m5_route_supported(int device, const ggml_tensor * op);
void ggml_hip_rad1_m5_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_hip_rad1_m5_gather_supported(int device, const ggml_tensor * op);
void ggml_hip_rad1_m5_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
