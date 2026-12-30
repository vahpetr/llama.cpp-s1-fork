// [TAG_RAD1_CPU] DIAG, one preselected expert, fixed shape, device pointers.
#pragma once
#include <cstdint>

struct q38_args {
    const uint8_t * w, * s;
    const int8_t * a;
    const float * scale;
    uint16_t * y;
    const void * const * tables; // [w, s], for unmodified donor kernels
    const int32_t * route;       // sorted[0] = 0, offsets = [0, 1]
};

void q38_donor_gu(q38_args v);
void q38_donor_dn(q38_args v);

void q38_gu(q38_args v);
void q38_gu_control(q38_args v);
void q38_dn(q38_args v);
