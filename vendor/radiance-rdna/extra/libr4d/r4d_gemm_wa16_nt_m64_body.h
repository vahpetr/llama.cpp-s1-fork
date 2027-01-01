// r4d_gemm_wa16_nt_m64_body.h -- the statements of r4d_gemm_wa16_nt_m64.hip's kernel, included by its
// plain form and by its chained one. A chained block must reach r4d_chain_done on every path and the
// one-row epilogue returns early, so the chained form needs the body as a function. The plain form
// includes the text instead of calling that function: inlined from one, its K loops compile to
// another order of loads and waits. No include guard: it is included three times.
  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int n0 = nt0 * 16;
  const int mt0 = blockIdx.y * MT;
  const int Ks = K / SK;
  const int groups = Ks / WPolicy::kGroup;
  const int kbase = ksplit * Ks;

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  if (n0 < N) {
    unsigned aoff[MT];
#pragma unroll
    for (int i = 0; i < MT; i++)
      aoff[i] = rowGo((unsigned)lda, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
    r4d_gu2 pa[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) pa[i] = (r4d_gu2)(const unsigned long long*)(A + aoff[i]);

    const int kpb = K / WPolicy::kKpb;
    const int nsz = K / WPolicy::kGroup;
    r4d_gw4 pw[NPW];
    r4d_gu1 ph[NPW];
    r4d_gu1 ps[NPW];
    const int ntlast = N / 16 - 1;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int t = (nt0 + j) < ntlast ? (nt0 + j) : ntlast;
      pw[j] = (r4d_gw4)(const uint4v*)(Wq) +
              (size_t)(t * kpb + kbase / WPolicy::kKpb) * WAVE32 + lane;
      if constexpr (WPolicy::kHasHi) {
        ph[j] = (r4d_gu1)(const unsigned*)(Whi) +
                (size_t)(t * kpb + kbase / WPolicy::kKpb) * WAVE32 + lane;
      }
      ps[j] = (r4d_gu1)(const unsigned*)(Wsz) +
              (size_t)(t * nsz + kbase / WPolicy::kGroup) * 16 + (lane & 15);
    }

    constexpr int bpg = WPolicy::kGroup / WPolicy::kKpb;

    for (int g = 0; g < groups; g++) {
      float sc[NPW];
      __half2 nz[NPW];
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        const unsigned sz = ps[j][(size_t)g * 16];
        sc[j] = __half2float(__ushort_as_half((unsigned short)(sz & 0xFFFFu)));
        nz[j] = __half2half2(__ushort_as_half((unsigned short)(sz >> 16)));
      }

      v8f g_acc[NPW][MT];
#pragma unroll
      for (int b = 0; b < bpg; b++) {
        uint4v wv[NPW];
        unsigned hv[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const size_t o = (size_t)(g * bpg + b) * WAVE32;
          wv[j] = NT ? __builtin_nontemporal_load(&pw[j][o]) : pw[j][o];
          if constexpr (WPolicy::kHasHi)
            hv[j] = NT ? __builtin_nontemporal_load(&ph[j][o]) : ph[j][o];
          else
            hv[j] = 0u;
        }
#pragma unroll
        for (int s = 0; s < WPolicy::kStepsPerBlk; s++) {
          const int u = b * WPolicy::kStepsPerBlk + s;
          v8h afrag[MT];
#pragma unroll
          for (int i = 0; i < MT; i++) {
            if constexpr (WPolicy::kAllowBf) afrag[i] = fragA_maybe_bf(pa[i], u, bf);
            else                             afrag[i] = fragA_f16(pa[i], u);
          }
#pragma unroll
          for (int j = 0; j < NPW; j++) {
            const v8h bfrag = WPolicy::dequant(wv[j], hv[j], s, nz[j]);
#pragma unroll
            for (int i = 0; i < MT; i++)
              g_acc[j][i] = u == 0 ? mmah(afrag[i], bfrag, (v8f)(0.f))
                                   : mmah(afrag[i], bfrag, g_acc[j][i]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
          for (int e = 0; e < (ONE ? 1 : 8); e++)
            acc[j][i][e] = fmaf(g_acc[j][i][e], sc[j], acc[j][i][e]);
#pragma unroll
      for (int i = 0; i < MT; i++) pa[i] += (WPolicy::kGroup / 16) * 4;
    }
  }

  const int ncols = WV * NPW;
  const int nthreads = WV * SK * WAVE32;
  if constexpr (ONE) {
    static_assert(MT == 1, "the one-row epilogue needs one row tile");
    if (SK == 1) {
      if (lane < 16) {
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const int n = (nt0 + j) * 16 + lane;
          if (n < N) C[n] = (__hip_bfloat16)(0.f + acc[j][0][0]);
        }
      }
      return;
    }
    if (lane < 16) {
#pragma unroll
      for (int j = 0; j < NPW; j++)
        red[((col_local * NPW + j) * SK + ksplit) * 16 + lane] = acc[j][0][0];
    }
    __syncthreads();
    for (int idx = tid; idx < ncols * 16; idx += nthreads) {
      const int col = idx / 16, n = (blockIdx.x * ncols + col) * 16 + idx % 16;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 16 + idx % 16];
      if (n < N) C[n] = (__hip_bfloat16)v;
    }
    return;
  }

#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int slot = ((col_local * NPW + j) * SK + ksplit) * 256;
#pragma unroll
      for (int e = 0; e < 8; e++) red[slot + e * WAVE32 + lane] = acc[j][i][e];
    }
    __syncthreads();
    for (int idx = tid; idx < ncols * 256; idx += nthreads) {
      const int col = idx >> 8, off = idx & 255;
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      const int l = off & 31;
      const int n = (blockIdx.x * ncols + col) * 16 + (l & 15);
      const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (off >> 5);
      if (n < N && m < M) C[(size_t)m * ldc + n] = (__hip_bfloat16)v;
    }
  }
