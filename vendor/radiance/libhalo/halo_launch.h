/* halo_launch.h -- convenience launch and dynamic-LDS macros for libhalo HIP kernels. */
#pragma once
#define HALO_KNAME(...) __VA_ARGS__
#define HALO_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#define HALO_DYN_LDS(type, name) extern __shared__ type name[]
