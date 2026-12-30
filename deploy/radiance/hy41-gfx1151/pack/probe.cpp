// SPDX-License-Identifier: Apache-2.0
#include "halo_plugin.h"
#include "rad_format.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
extern "C" decltype(halo_rad_relayout_moe_iqr) hy41_rad_relayout_moe_iqr;
struct Buffer {
    uint8_t* d=nullptr;
    explicit Buffer(size_t n) { assert(posix_memalign((void**)&d,4096,n)==0); }
    ~Buffer() { free(d); }
    void read(int fd,size_t off,size_t n) { assert(pread(fd,d,n,off)==ssize_t(n)); }
};
int main(){
    assert(__builtin_cpu_supports("x86-64-v3"));
    int fd=open("/model.rad", O_RDONLY|O_DIRECT|O_CLOEXEC);
    assert(fd>=0);
    constexpr size_t nb=14680064;
    Buffer head(nb);
    head.read(fd,0,nb);
    auto h=(RadFileHeader*)head.d;
    assert(h->file_bytes==152103153664 && h->dir_count==43661 && h->enc_count==9);
    assert(h->dir_off+h->dir_count*sizeof(RadFileEntry)<=nb && h->plane_off+h->plane_count*sizeof(RadFilePlane)<=nb && h->enc_off+9*sizeof(RadEncoding)<=nb);
    auto weights=(RadFileEntry*)(head.d+h->dir_off);
    auto planes=(RadFilePlane*)(head.d+h->plane_off);
    auto enc=(RadEncoding*)(head.d+h->enc_off)+7;
    int count=0;
    for(int id=0;id<(int)h->dir_count;++id){
        auto& e=weights[id];
        if(e.enc!=7 || (e.layer!=1 && e.layer!=21 && e.layer!=41) || (e.expert!=0 && e.expert!=511))continue;
        assert(e.rank==2 && e.shape[0]==3072 && e.shape[1]==1536 && e.n_planes==5 && e.bytes==2437424);
        Buffer src(2441216);
        src.read(fd,e.offset,2441216);
        RadTensor ts[3]{};
        int sel[3]{0,2,3};
        size_t sizes[3]{2359296,65536,8};
        for(int i=0;i<3;i++){
            int k=sel[i];
            auto& t=ts[i];
            auto& p=planes[e.plane_first+k];
            assert(p.bytes==sizes[i] && p.offset>=e.offset && p.offset+p.bytes<=e.offset+e.bytes);
            t.rank=2;
            t.dtype=enc->plane[k].dtype;
            rad_enc_plane_dims(&enc->plane[k],3072,1536,&t.shape[0],&t.shape[1]);
            t.stride[0]=t.shape[1];t.stride[1]=1;t.data=src.d+p.offset-e.offset;
        }
        RadParam params[]={RAD_INT("N",3072),RAD_INT("K",1536),RAD_INT("N_odd",3072),RAD_INT("K_odd",1536),
            RAD_STR("dtype","i8a8h"),RAD_INT("n_expert",512),RAD_INT("top_k",16),RAD_INT("group",128),RAD_INT("parts",2),RAD_INT("a_group",128)};
        int op=e.expert%2?6:2;
        RadLayout l{};
        assert(halo_rad_layout_moe_iqr(params,10,op,enc,sel,ts,3,&l)==RAD_OK);
        assert(l.bytes>2359296 && l.bytes<2500000);
        Buffer a(l.bytes+64),b(l.bytes+64);
        std::vector<double> trials[2];
        for(int i=0;i<6;i++)for(int j=0;j<2;j++){
            int v=(i+j)%2;
            auto fn=v?hy41_rad_relayout_moe_iqr:halo_rad_relayout_moe_iqr;
            uint8_t* dest=v?b.d:a.d;
            memset(dest,0x55+v,l.bytes+64);
            auto t=std::chrono::steady_clock::now();
            int rc=fn(params,10,op,enc,sel,ts,3,dest,l.bytes);
            double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
            assert(rc==RAD_OK);
            if(i)trials[v].push_back(us);
            for(int k=0;k<64;k++)assert(dest[l.bytes+k]==0x55+v);
            if(j)assert(memcmp(a.d,b.d,l.bytes)==0);
        }
        for(auto& u:trials)std::sort(u.begin(),u.end());
        Buffer restore(2441216);
        RadTensor recovered[3];
        memcpy(recovered,ts,sizeof(ts));
        for(int i=0;i<3;i++)recovered[i].data=restore.d+((uint8_t*)ts[i].data-src.d);
        assert(halo_rad_unrelayout_moe_iqr(params,10,op,enc,sel,b.d,l.bytes,recovered,3)==RAD_OK);
        for(int i=0;i<3;i++) assert(!memcmp(recovered[i].data,ts[i].data,sizes[i]));
        printf("layer=%d expert=%d op=%d bytes=%lld ref_us=%.2f test_us=%.2f exact=6/6 roundtrip=1\n",e.layer,e.expert,op,(long long)l.bytes,trials[0][2],trials[1][2]);
        count++;
    }
    assert(count==6);
    return close(fd);
}
