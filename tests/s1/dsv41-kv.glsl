// [TAG_DSV41_KV_SHADER] Scalar bit conversions shared by the GLSL kernel
// and its host unit test. The input to each magnitude comparison is positive.
uint dsv_bf16(uint b) {
    return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
}

float dsv_e4m3(uint i) {
    return i < 8u ? float(i) * (1.0 / 512.0)
                  : uintBitsToFloat(((120u + (i >> 3)) << 23) | ((i & 7u) << 20));
}

// Four times the magnitude of an E2M1 value.
uint dsv_quarters(uint i) {
    return i <= 4u ? 2u*i : (i == 5u ? 12u : (i == 6u ? 16u : 24u));
}

// Exact positive F32 bits of (q / 4) * 2^(scale - 127), including subnormals.
// A nonzero input requires q in [1, 24] and an E8M0 scale in [1, 254].
uint dsv_mx_bits(uint q, uint scale) {
    if (q == 0u) return 0u;
    int top = findMSB(q);
    int e = int(scale) + top - 2;
    uint significand = q << uint(23 - top);
    if (e <= 0) return significand >> uint(1 - e);
    if (e >= 255) return 0x7f800000u;
    return (uint(e) << 23) | (significand & 0x7fffffu);
}

// Round a BF16 maximum divided by six to E4M3FN or up to a power of two.
// Comparing to six times a midpoint avoids dependence on division accuracy.
uint dsv_scale(uint peak, bool mx) {
    if (mx) {
        int bias = int(peak >> 23) - 2 + int((peak & 0x7fffffu) > 0x400000u);
        return uint(max(bias, 1));
    }
    uint lo = 1u, hi = 126u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint cut = floatBitsToUint((dsv_e4m3(mid) + dsv_e4m3(mid + 1u)) * 3.0);
        if (peak > cut || (peak == cut && (mid & 1u) != 0u)) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

uint dsv_id(uint b, uint scale, bool mx) {
    uint a = b & 0x7fffffffu;
    uint lo = 0u, hi = 7u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint q = (dsv_quarters(mid) + dsv_quarters(mid+1u)) >> 1;
        uint cut = mx ? dsv_mx_bits(q, scale) : floatBitsToUint(float(q)*0.25*dsv_e4m3(scale));
        if (a > cut || (a == cut && (mid & 1u) != 0u)) lo = mid + 1u;
        else hi = mid;
    }
    return lo | ((b >> 28) & 8u);
}

// Caller checks the exponent before use. Preserve negative zero explicitly.
uint dsv_value(uint id, uint scale, bool mx) {
    if (scale == 0u || scale > (mx ? 254u : 126u)) return 0x7f800000u;
    uint q = dsv_quarters(id & 7u);
    uint value = mx ? dsv_mx_bits(q, scale) : floatBitsToUint(float(q)*0.25*dsv_e4m3(scale));
    return dsv_bf16(value) | ((id & 8u) << 28);
}
