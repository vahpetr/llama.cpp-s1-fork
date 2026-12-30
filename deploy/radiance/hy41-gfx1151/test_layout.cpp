// SPDX-License-Identifier: Apache-2.0
// No HIP headers. The two ISA layout laws are documented in the pinned
// kernelcommon/rad_gpu_wmma_gfx11.h and libr4d/r4d_gdn_wmma.h.
#include "rdna35.h"
#include <array>
#include <cassert>
#include <cstdio>

int main() {
    using X = std::array<int, 8>;
    using Y = std::array<int, 16>;
    int seen=0;
    for (int rep=0; rep<15; ++rep) {
        X a[32], b[32], c[32], d[32];
        auto A=[&](int i,int k){return (7*i+11*k+rep)%23-8;};
        auto B=[&](int j,int k){return (13*j-3*k+3*rep)%19+1;};
        auto C=[&](int i,int j){return 17+2*i+31*j-rep;};
        for (int l=0; l<32; ++l) for(int e=0;e<8;++e) {
            const int k=8*(e/4)+4*(l/16)+(e%4);
            a[l][e]=A(l%16,k);
            b[l][e]=B(l%16,k);
            c[l][e]=C(8*(l/16)+e,l%16);
        }
        Y u[32], v[32];
        for (int l=0;l<32;++l) {
            const int h=l/16, j=l%16;
            hyv4::gather(a[j],a[j+16],u[l]);
            hyv4::gather(b[j],b[j+16],v[l]);
            d[l]=hyv4::native_acc(c[j],c[j+16],h);
            for (int e=0;e<8;++e) {
                int i=e%4;
                // Simulate __shfl_xor by evaluating the peer expression
                // with the peer lane's own half index.
                const bool local=e/4==h;
                int t=local ? c[l][2*i+h] : c[l^16][2*i+1-(1-h)];
                assert(t==d[l][e] && t==C(2*e+h,j));
            }
            for (int k=0;k<16;++k) assert(u[l][k]==A(j,k) && v[l][k]==B(j,k));
        }
        for (int l=0;l<32;++l) for (int e=0;e<8;++e) for(int k=0;k<16;++k)
            d[l][e]+=u[2*e+l/16][k]*v[l][k];
        for (int l=0;l<32;++l) {
            const int h=l/16,j=l%16;
            auto got=hyv4::logical_acc(d[j],d[j+16],h);
            for(int e=0;e<8;++e) {
                const int row=8*h+e;
                int expected=C(row,j);
                for (int k=0;k<16;++k) expected+=A(row,k)*B(j,k);
                const int t=e%2==h ? d[l][e/2+4*h] : d[l^16][e/2+4*(1-(1-h))];
                assert(got[e]==t && got[e]==expected);
                ++seen;
            }
        }
    }
    printf("host checked %d logical WMMA outputs including nonzero accumulator\n",seen);
}
