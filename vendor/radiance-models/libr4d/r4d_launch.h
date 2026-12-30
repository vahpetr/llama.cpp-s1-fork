/* r4d_launch.h -- convenience launch and dynamic-LDS macros for libr4d HIP kernels. */
#pragma once
#define R4D_KNAME(...) __VA_ARGS__
#define R4D_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#define R4D_DYN_LDS(type, name) extern __shared__ type name[]
