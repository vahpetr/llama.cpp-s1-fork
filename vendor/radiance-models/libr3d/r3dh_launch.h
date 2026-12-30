/* r3dh_launch.h -- convenience launch and dynamic-LDS macros for libr3d HIP kernels. */
#pragma once
#define R3DH_KNAME(...) __VA_ARGS__
#define R3DH_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#define R3DH_DYN_LDS(type, name) extern __shared__ type name[]
