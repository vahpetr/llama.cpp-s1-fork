// SPDX-License-Identifier: Apache-2.0
// [TAG_RAD1_KV_PREALLOC] Host scheduler, host VMem and Qwen4 group declarations.
// Synthetic token decisions. No model, listener, GPU or privileged access.
#include "engine_priv.h"
#include "mem/kv_prealloc.h"
#include "fleet/config.h"
#include <fstream>
#include <iostream>

using namespace rad;
constexpr int64_t Mi=1<<20;
#define CHECK(x) do { if(!(x)) {std::cerr << "check failed at " << __LINE__ << ": " #x << std::endl; std::abort();} } while(0)
#define OK(call) CHECK((call)==RAD_OK)
static int stripe, stripe_calls;
extern "C" int __real__ZN3rad4Pool6commitEll(Pool*,int64_t,int64_t);
extern "C" int __wrap__ZN3rad4Pool6commitEll(Pool* p,int64_t off,int64_t n) {
    if(++stripe_calls==stripe) return RAD_E_NOMEM;
    return __real__ZN3rad4Pool6commitEll(p,off,n);
}
// Q4 TP1 order and dimensions, including MTP layer 40.
static std::vector<KVGroupInfo> vision() {
    std::vector<KVGroupInfo> groups(1);
    auto add=[&](const char* name,int kind,int type,int heads,int dim,int width,int layers) {
        KVGroupInfo g{};
        g.name=name;
        auto& d=g.decl;
        d.kind=kind; d.dtype=type; d.n_head_kv=heads; d.head_dim=dim;
        if(kind==RAD_KV_FULL) g.block_size=4;
        if(kind==RAD_KV_CONV) d.conv_width=width;
        if(kind==RAD_KV_LINEAR) {d.state_dim[0]=width; d.state_dim[1]=dim;}
        if(layers==11) g.layers={3,7,11,15,19,23,27,31,35,39,40};
        else if(layers==30) {for(int i=0;i<40;++i) if(i%4!=3)g.layers.push_back(i);}
        else g.layers={0};
        groups.push_back(g);
    };
    add("kv_attn",RAD_KV_FULL,RAD_I8,2,256,0,11);
    add("kv_gdn_state",RAD_KV_LINEAR,RAD_F32,32,128,128,30);
    add("kv_gdn_conv",RAD_KV_CONV,RAD_BF16,64,128,4,30);
    add("kv_qsa_tail",RAD_KV_LINEAR,RAD_BF16,1,128,6,11);
    add("kv_ple_tok",RAD_KV_CONV,RAD_I32,1,1,3,1);
    add("kv_ple_conv",RAD_KV_CONV,RAD_BF16,1,8192,10,1);
    add("kv_qsa_bkey",RAD_KV_FULL,RAD_BF16,1,16,0,11);
    groups.back().dense_read=true;
    return groups;
}
using Ids = std::vector<int32_t>;
static void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}
struct Rig {
    Config cfg;
    Program prog;
    Pools pools;
    CheckpointStore ck;
    KVManager kv;
    PrefixCache pc;
    KVBinding<KVManager> k{&kv};
    PCBinding<PrefixCache> c{&pc};
    Scheduler sch;
    RadStream stream = nullptr;
    uint64_t next_id = 1;
    std::map<int, std::pair<uint64_t,int64_t>> contents;

    Rig(int seq, bool flex, int grant=0) {
        cfg.served_model_name = "qwen4";
        cfg.tp = 1;
        cfg.kv_prealloc=flex;
        cfg.placement="all_vram";
        cfg.max_ctx = 1048576;
        cfg.max_seqs = seq;
        cfg.max_tok = 2048;
        cfg.prefix_cache = true;
        cfg.prefix_cache_mib = 0;
        cfg.prefix_exact = false;
        cfg.prefill_span = 1;
        cfg.prefill_span_step = true;
        cfg.ckpt_stage = true;
        cfg.checkpoint_slots = 2;
        cfg.checkpoint_interval = 1024;
        cfg.kv_cache_dtype = "i8";
        cfg.ngram_placement = TablePlacement::Disk;
        cfg.mm_max_patches = 0;
        cfg.n_spec = 2;
        cfg.draft_hybrid = false;
        cfg.draft_depth_adaptive = false;
        cfg.draft_window = DraftWindow::Fixed;
        cfg.draft_coupling = true;
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = 64;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;

        prog.meta.n_ctx_train = cfg.max_ctx;
        prog.meta.n_vocab = 248320;
        prog.meta.arch_id = "qwen4exp";
        prog.meta.n_layers = 40;
        prog.meta.n_embd = 2048;
        prog.drafter.kind = RAD_DRAFT_SERIAL;
        prog.drafter.depth = 2;
        prog.ops.emplace_back();
        prog.buffers.emplace_back();
        prog.kv_groups=vision();
        static const RadParamSpec params[] = {{"M",RAD_P_INT,RAD_REQUIRED,RAD_PROLE_NONE},
                                               {"chunk",RAD_P_INT,RAD_DERIVED,RAD_PROLE_SEQ_CHUNK}};
        static const RadOpSchema schema = {"gdn_chunk_scan",params,2,nullptr,0,"host fixture"};
        OpInfo op;
        op.op = "gdn_chunk_scan";
        op.schema = &schema;
        Band b;
        static RadKernelInfo info{};
        static KernelRow row{&info,"fixture",0,0};
        b.hi = 2048;
        b.dom[RAD_DOMAIN_DEVICE].row = &row;
        b.dom[RAD_DOMAIN_DEVICE].geom.set_i("chunk",64);
        op.bands.push_back(b);
        prog.ops.push_back(op);

        require(device_is_host(), "host only");
        OK(rad_stream_create(&stream,0));
        OK(kv.plan_groups(prog.kv_groups,cfg));
        cfg.vram_kv_mib=grant ? grant : (kv.ceiling(cfg.max_ctx)+1048575)/1048576;
        OK(pools.configure(cfg,0,&rad_malloc_allocator(),&rad_malloc_allocator()));
        require(pools.kv().elastic(),"expected host elastic");
        if(flex) OK(KVPrealloc(kv,pools.kv(),cfg).begin(cfg));
        OK(kv.carve(pools.kv()));
        if(flex) OK(KVPrealloc(kv,pools.kv(),cfg).start());
        OK(ck.open(kv.checkpoint_bytes(),kv.checkpoint_bytes()*2));
        kv.set_checkpoint_store(&ck,0);
        OK(pc.configure(cfg,&kv,cfg.checkpoint_interval));
        OK(sch.init(prog,cfg,&k,&c,{{0,stream,&prog}}));
        require(sch.geometry().quantum == 64 && pc.block_size() == 4 && !kv.ckpt_stage() &&
                kv.checkpoint_slots() == 2, "wrong host geometry");
        sch.set_ckpt_inside(false);
    }
    ~Rig() {
        sch.fini();
        rad_stream_destroy(stream);
    }

    void state(const StepEntry &e, int64_t pos, bool restore) {
        const int ckpt = restore ? e.ckpt_restore : e.ckpt_slot;
        require(ckpt >= 0 && ckpt < 2, "bad slot");
        Ids slots(kv.plans().size(), -1);
        for (auto &p : kv.plans()) if (p.stateful())
            slots[p.index] = kv.state_slot(e.seq,p.index);
        if (restore) {
            require(contents.at(ckpt).second == pos,"stale checkpoint position");
            OK(kv.checkpoint_restore(slots.data(),slots.size(),ckpt,stream));
            OK(rad_stream_sync(stream));
        } else {
            contents[ckpt] = {e.seq,pos};
        }
        for (auto &p : kv.plans()) if (p.stateful()) {
            auto ptr = kv.state_ptr(p.index,0,slots[p.index]);
            require(ptr && p.layer_bytes_per_state() >= 16,"missing state");
            uint32_t tag[] = {uint32_t(contents.at(ckpt).first),uint32_t(pos),uint32_t(p.index),0x633};
            if (restore) require(std::memcmp(ptr,tag,sizeof tag) == 0,"wrong group state");
            else std::memcpy(ptr,tag,sizeof tag);
        }
        if (restore) return;
        if (e.ckpt_tok + 1 < e.n_tokens) {
            OK(kv.checkpoint_stage_rest(slots.data(),slots.size(),stream,[](size_t,int64_t){return false;}));
            OK(kv.checkpoint_stage_out(ckpt,stream));
        } else OK(kv.checkpoint_save(slots.data(),slots.size(),ckpt,stream));
        OK(rad_stream_sync(stream));
        for (auto &p : kv.plans()) if (p.stateful())
            std::memset(kv.state_ptr(p.index,0,slots[p.index]),0xcc,p.layer_bytes_per_state());
    }

};
using Trace=std::vector<std::array<int64_t,8>>;

static Trace scenario(int seq, bool flex, int grant=0) {
    Rig rig(seq,flex,grant);
    auto& k=rig.kv;
    auto& sch=rig.sch;
    auto& p=rig.pools.kv();
    auto floor=p.committed();
    CHECK(KVPrealloc::profile(rig.cfg));
    OK(sch.set_max_in_flight(seq));
    std::unique_ptr<KVPrealloc> g;
    if(flex) g=std::make_unique<KVPrealloc>(k,p,rig.cfg);
    Trace trace;
    int steps=0, pre=0, spec=0, hits=0, batch=0, refusals=0;
    int queued=0, finish=0;
    int64_t peak=floor;
    std::vector<int> cards={0};
    auto prepare=[&] {
        OK(rad_stream_sync(rig.stream));
        if(!g || !g->due()) return;
        TpCardPause pause(cards);
        sch.locked([&]{
            auto allow=[](int64_t){return true;};
            if(!refusals) {
                auto old=k.loan_tokens();
                auto bytes=p.committed();
                CHECK(g->prepare(true,true,allow)==RAD_E_STATE);
                CHECK(g->prepare(false,false,allow)==RAD_E_STATE);
                CHECK(g->trim(false,true)==RAD_E_STATE && g->trim(true,false)==RAD_E_STATE);
                OK(g->prepare(false,true,[](int64_t){return false;}));
                CHECK(g->constrained() && g->valid() && k.loan_tokens()==old && p.committed()==bytes);
                for(stripe=1;stripe<=22;++stripe) {
                    stripe_calls=0;
                    CHECK(g->prepare(false,true,allow)==RAD_E_NOMEM);
                    CHECK(stripe_calls==stripe && old==k.loan_tokens() && g->valid());
                    CHECK(p.committed()==bytes);
                    ++refusals;
                }
                stripe=0;
            }
            OK(g->prepare(false,!tp_step_lock_held(),allow));
            peak=std::max(peak,p.committed());
            CHECK(g->valid());
        });
    };
    auto trim=[&]{
        OK(rad_stream_sync(rig.stream));
        if(!g)return;
        TpCardPause pause(cards);
        sch.locked([&]{
            OK(g->trim(sch.prealloc_idle_locked(),!tp_step_lock_held()));
            CHECK(g->valid());
        });
    };
    auto turn=[&](int count,int seed,int n) {
        std::map<uint64_t,Request*> active;
        for(int j=0;j<count;++j) {
            auto a=std::make_unique<Request>();
            auto id=a->id=rig.next_id++;
            a->max_tokens=8;
            a->history_end=n-5;
            for(int i=0;i<n;++i)a->prompt.push_back(seed+j*20000+int((37LL*i)%10007));
            active[id]=a.get();
            OK(sch.add(std::move(a)));
        }
        while(!active.empty()) {
            CHECK(++steps<300);
            prepare();
            TpStepLock lock(cards,false);
            const auto* b=sch.step();
            CHECK(b && b->n_seq>=1 && b->n_seq<=seq && int(sch.plan().e.size())==b->n_seq);
            OK(rad_stream_sync(rig.stream));
            CHECK(!g || g->valid());
            batch=std::max(batch,int(b->n_seq));
            int waiting=0, running=0;
            for (auto& [id,request]:active) {
                CHECK(request->state==ReqState::Waiting || request->state==ReqState::Running);
                waiting += request->state==ReqState::Waiting;
                running += request->state==ReqState::Running;
            }
            CHECK(running<=seq && running>=b->n_seq);
            if(count==3 && waiting>0) ++queued;
            for(auto& e:sch.plan().e) {
                CHECK(active.at(e.seq)==e.req && e.n_tokens>0 && e.n_tokens<=2048);
                trace.push_back({steps,int64_t(e.seq),e.ctx_len,e.n_tokens,e.n_spec,e.ckpt_slot,e.ckpt_restore,e.is_prefill});
                if(e.ckpt_restore>=0) {
                    CHECK(e.seq==2 && rig.contents.at(e.ckpt_restore).first==1);
                    rig.state(e,e.ctx_len,true);
                    hits+=e.ctx_len;
                }
                if(e.ckpt_slot>=0) rig.state(e,e.ctx_len+e.n_tokens,false);
                if(e.is_prefill)pre+=e.n_tokens;
                spec+=e.n_spec;
            }
            Scheduler::SerialRow sr[3];
            int rounds=2;
            int drafted=sch.serial_begin(&rounds,sr,seq);
            CHECK(drafted>=0 && drafted<=seq);
            (void)sch.serial_batch(0,b->step);
            OK(rad_stream_sync(rig.stream));
            CHECK(!g || g->valid());
            int32_t tok[3]={18,18,18}, accepted[3]={};
            uint8_t eos[3]={};
            Scheduler::StepResult result;
            result.n_seq=b->n_seq; result.token=tok; result.eos=eos; result.n_accepted=accepted;
            OK(sch.commit(result));
            sch.serial_end(drafted?1:0);
            OK(rad_stream_sync(rig.stream));
            CHECK(!g || g->valid());
            for(int j=0;j<drafted;++j) if(active.at(sr[j].seq)->state!=ReqState::Finished) {
                int32_t draft[]={220,15};
                OK(sch.set_draft(sr[j].seq,draft,2));
            }
            for(auto it=active.begin();it!=active.end();) {
                if(it->second->state!=ReqState::Finished){++it;continue;}
                CHECK(it->second->output==Ids(8,18));
                if(count==3) ++finish;
                OK(sch.reap(it->first));
                it=active.erase(it);
            }
        }
        trim();
    };
    turn(1,1111,12293);
    turn(1,1111,12294);
    CHECK(hits==12288 && spec>0);
    sch.reset_prefix_cache();
    trim();
    turn(3,30000,16389);
    auto held=k.held_blocks(1);
    auto kept=p.committed();
    sch.reset_prefix_cache();
    trim();
    CHECK(!k.held_blocks(1) && !k.held_blocks(7) && held>0);
    CHECK(pre+hits==12293+12294+3*16389 && p.committed()==floor);
    CHECK(batch==seq && finish==3 && (seq==3 || queued>0));
    if(g) CHECK(peak>floor && refusals==22);
    std::cout<<"seq="<<seq<<" flex="<<flex<<" batch="<<batch<<" pre="<<pre<<" hits="<<hits
             <<" clients="<<finish<<" waiting_steps="<<queued<<" cap="<<p.reserved_bytes()<<" floor="<<floor<<" peak="<<peak<<" kept="<<kept<<" faults="<<refusals<<std::endl;
    return trace;
}
constexpr int W=1<<20;
static Ids edge(int n,int count,int accept,bool flex) {
    Rig rig(1,flex);
    auto& k=rig.kv;
    auto& p=rig.pools.kv();
    auto& sch=rig.sch;
    CHECK(k.plan(1)->n_blocks==262153 && k.plan(7)->n_blocks==262153);
    CHECK(p.bytes()==12179*Mi && p.reserved_bytes()==12180*Mi);
    auto floor=p.committed();
    OK(sch.set_max_in_flight(1));
    std::vector<int> cards={0};
    std::unique_ptr<KVPrealloc> g;
    if(flex) {
        g=std::make_unique<KVPrealloc>(k,p,rig.cfg);
    }
    auto req=std::make_unique<Request>();
    req->id=1;
    req->max_tokens=count;
    req->ignore_eos=true;
    for(int j=0;j<n;++j)req->prompt.push_back(1000+j%10007);
    auto* r=req.get();
    OK(sch.add(std::move(req)));
    int steps=0,prompt=0,proposed=0,accepted=0,issued=0;
    int full=-1;
    int64_t minimum=INT64_MAX;
    auto free=[&]{return std::min(k.free_blocks(1),k.free_blocks(7));};
    const RadBatch* ahead=nullptr;
    auto allow=[&](int64_t delta){
        // Fixed CPU test allowance for the rounded physical reserve. No real
        // device claim. The Engine additionally checks free VRAM and host.
        return delta>=0 && delta<=256*Mi && p.committed()+delta<=12180*Mi;
    };
    while(r->state!=ReqState::Finished && r->state!=ReqState::Failed) {
        CHECK(steps<3200);
        if(g && sch.locked([&]{return g->due();})) {
            CHECK(!ahead);
            OK(rad_stream_sync(rig.stream));
            TpCardPause pause(cards);
            sch.locked([&]{
                auto cur=k.loan_tokens();
                if(cur==8228) {
                    CHECK(prompt==1038336 && free()==512 && p.committed()==12110*Mi);
                    auto denied_budget=*g;
                    int64_t ask=0;
                    CHECK(denied_budget.prepare(false,true,[&](int64_t delta){
                        ask=delta;
                        return p.committed()+delta<=p.bytes();
                    })==RAD_OK && denied_budget.constrained());
                    CHECK(ask==70*Mi && k.loan_tokens()==cur && g->valid());
                    auto partial=*g;
                    stripe_calls=0;
                    stripe=8;
                    CHECK(partial.prepare(false,true,allow)==RAD_E_NOMEM);
                    CHECK(stripe_calls==8);
                    stripe=0;
                    CHECK(k.loan_tokens()==cur && p.committed()==12110*Mi && g->valid());
                }
                OK(g->prepare(false,!tp_step_lock_held(),allow));
                CHECK(g->valid());
                if(!k.loan_tokens()) {
                    // The last prefill already forecasts MTP2. When this
                    // boundary is the actual prompt end the head owns one
                    // next position. Intermediate chunks own none.
                    const int64_t reserved=k.seq_tokens(1);
                    CHECK(!k.loan_tokens() && prompt==W-2048);
                    CHECK(reserved==prompt+(n==prompt?1:0));
                    CHECK(free()==262153-(reserved+3)/4);
                    CHECK(p.committed()==12180*Mi && !g->due());
                    full=free();
                }
            });
        }
        TpStepLock lock(cards,false);
        const auto* b=ahead;
        if(ahead)sch.promote_next();
        else b=sch.step();
        ahead=nullptr;
        if(!b) {
            CHECK(n>=W && r->state==ReqState::Failed && !steps && !r->n_computed);
            break;
        }
        ++steps;
        CHECK(n<W && b->n_seq==1 && (!g || g->valid()));
        OK(rad_stream_sync(rig.stream));
        const auto e=sch.plan().e.front();
        CHECK(e.req==r && e.ckpt_restore<0 && e.n_tokens>0 && e.n_tokens<=1024);
        CHECK(r->n_computed+e.n_tokens<=W);
        if(e.is_prefill) {
            CHECK(e.ctx_len==prompt && !e.n_spec);
            prompt+=e.n_tokens;
            if(e.produces_token)r->speculation_fixed=true;
        } else proposed+=e.n_spec;
        Scheduler::SerialRow sr;
        int rounds=2;
        int drafted=sch.serial_begin(&rounds,&sr,1);
        CHECK(drafted==0 || drafted==1);
        (void)sch.serial_batch(0,b->step);
        if(!g || sch.locked([&]{return g->can_issue();})) {
            if(drafted)sch.expect_draft(1,2);
            ahead=sch.step_next();
            if(ahead) {
                ++issued;
                CHECK(!g || g->issued_safe());
            }
        }
        OK(rad_stream_sync(rig.stream));
        CHECK(k.seq_tokens(1)<=W);
        minimum=std::min(minimum,free());
        int32_t tok=18,a=std::min<int>(accept,e.n_spec);
        accepted+=a;
        uint8_t eos=0;
        Scheduler::StepResult result;
        result.n_seq=1; result.token=&tok; result.eos=&eos; result.n_accepted=&a;
        OK(sch.commit(result));
        sch.serial_end(drafted?1:0);
        if(drafted && r->state!=ReqState::Finished) {
            int32_t draft[]={18,18};
            OK(sch.set_draft(1,draft,2));
        }
        sch.step_finished();
        OK(rad_stream_sync(rig.stream));
        CHECK(!g || g->valid());
    }
    const auto output=r->output;
    CHECK(!ahead);
    if(n<W) {
        CHECK(r->state==ReqState::Finished && prompt==n &&
                output==Ids(std::min(count,W-n),18) && minimum>=9);
        if(n==W-4) CHECK(proposed>=2 && accepted>=accept);
        if(flex) CHECK(!k.loan_tokens() && full==(n==W-2048?520:521));
    } else CHECK(r->state==ReqState::Failed && output.empty() && !steps);
    OK(sch.reap(1));
    TpCardPause pause(cards);
    if(sch.has_deferred())sch.release_deferred();
    CHECK(sch.reset_prefix_cache()>=0);
    auto peak=p.committed();
    sch.locked([&]{
        CHECK(!k.held_blocks(1) && !k.held_blocks(7));
        if(g) {
            OK(g->trim(sch.prealloc_idle_locked(),!tp_step_lock_held()));
            CHECK(g->valid());
        }
    });
    CHECK(p.committed()==floor);
    std::cout<<"edge="<<n<<" accept="<<accept<<" flex="<<flex<<" output="<<output.size()
             <<" steps="<<steps<<" ahead="<<issued<<" peak="<<peak<<" free="<<full<<std::endl;
    return output;
}
// With a healthy device but no growth budget the scheduler must remain
// available. Exercise real eviction and the terminal running-row refusal.
static void pressure() {
    Rig rig(1,true);
    auto& sch=rig.sch;
    auto& k=rig.kv;
    auto& p=rig.pools.kv();
    KVPrealloc gate(k,p,rig.cfg);
    OK(sch.set_max_in_flight(1));
    const auto floor=p.committed(), loan=k.loan_tokens();
    int optional=0, required=0, steps=0;
    const std::vector<int> cards={0};
    auto turn=[&](int size,bool budget,bool expect_ok) {
        auto request=std::make_unique<Request>();
        Request* r=request.get();
        r->id=rig.next_id++;
        r->max_tokens=4;
        r->ignore_eos=true;
        for(int i=0;i<size;++i) r->prompt.push_back(int(20000*r->id)+i);
        const auto id=r->id;
        OK(sch.add(std::move(request)));
        while(r->state!=ReqState::Finished && r->state!=ReqState::Failed) {
            CHECK(++steps<100);
            if(gate.due()) {
                OK(rad_stream_sync(rig.stream));
                TpCardPause pause(cards);
                sch.locked([&]{
                    const auto free=std::min(k.free_blocks(1),k.free_blocks(7));
                    OK(gate.prepare(false,!tp_step_lock_held(),[&](int64_t){return budget;}));
                    if(!budget) {
                        if(free>=544) ++optional;
                        else ++required;
                        CHECK(p.committed()==floor && k.loan_tokens()==loan && gate.constrained());
                    }
                    CHECK(gate.valid());
                });
            }
            TpStepLock lock(cards,false);
            int status=RAD_OK;
            auto* b=sch.step(&status);
            CHECK(status==RAD_OK && gate.valid());
            if(!b) {
                CHECK(!expect_ok && r->state==ReqState::Failed);
                break;
            }
            CHECK(b->n_seq==1);
            const auto& e=sch.plan().e.front();
            CHECK(e.seq==id && e.ckpt_restore<0);
            if(e.produces_token) r->speculation_fixed=true;
            Scheduler::SerialRow sr;
            int rounds=2;
            int drafted=sch.serial_begin(&rounds,&sr,1);
            CHECK(drafted==0 || drafted==1);
            (void)sch.serial_batch(0,b->step);
            (void)sch.locked([&]{return gate.can_issue();});
            OK(rad_stream_sync(rig.stream));
            int32_t tok=18,a=0;
            uint8_t eos=0;
            Scheduler::StepResult result;
            result.n_seq=1; result.token=&tok; result.eos=&eos; result.n_accepted=&a;
            OK(sch.commit(result));
            sch.serial_end(drafted?1:0);
            if(drafted && r->state!=ReqState::Finished) {
                int32_t draft[]={18,18};
                OK(sch.set_draft(id,draft,2));
            }
            sch.step_finished();
            OK(rad_stream_sync(rig.stream));
            CHECK(gate.valid());
            if(!budget) CHECK(p.committed()==floor && k.loan_tokens()==loan);
        }
        if(expect_ok) CHECK(r->state==ReqState::Finished && r->output==Ids(4,18));
        else CHECK(r->state==ReqState::Failed && r->output.empty());
        OK(sch.reap(id));
        if(sch.has_deferred()) sch.release_deferred();
        CHECK(sch.locked([&]{return sch.prealloc_idle_locked();}));
    };
    turn(5953,false,true);
    CHECK(optional>0);
    const auto before=rig.c.evictions();
    turn(5953,false,true);
    CHECK(rig.c.evictions()>before && required>0);
    turn(16389,false,false);
    turn(129,false,true);
    turn(16389,true,true);
    CHECK(!gate.constrained() && p.committed()>floor && k.loan_tokens()<loan);
    const auto recovered=p.committed();
    TpCardPause pause(cards);
    CHECK(sch.reset_prefix_cache()>=0);
    sch.locked([&]{ OK(gate.trim(sch.prealloc_idle_locked(),!tp_step_lock_held())); });
    CHECK(p.committed()==floor && k.loan_tokens()==loan);
    std::cout<<"pressure optional="<<optional<<" required="<<required<<" steps="<<steps
             <<" recovered="<<recovered<<" floor="<<floor<<std::endl;
}

int main(int argc, char** argv) {
    CHECK(argc==2 && device_is_host() && rad_dev_set(0)==RAD_OK && VMem::supported());
    CHECK(!Config{}.kv_prealloc);
    fleet::FleetConfig fc;
    OK(fleet::load(argv[1],&fc));
    CHECK(fc.models.size()==1);
    auto cfg=fc.models.front().cfg;
    CHECK(cfg.kv_prealloc && cfg.prefix_cache_mib==512 && KVPrealloc::profile(cfg));
    cfg.prefix_cache_mib=0;
    CHECK(KVPrealloc::profile(cfg));
    cfg.tp=2;
    CHECK(!KVPrealloc::profile(cfg));
    for(auto x : std::vector<std::array<int,3>>{{W-4,4,0},{W-4,4,1},{W-4,4,2},
             {W-2048,2048,2},{W,4,0},{W+1,4,0}}) {
        auto stock=edge(x[0],x[1],x[2],false);
        CHECK(!rad_dev_vmem_committed());
        CHECK(stock==edge(x[0],x[1],x[2],true));
        CHECK(!rad_dev_vmem_committed());
    }
    pressure();
    CHECK(!rad_dev_vmem_committed());
    for(int seq : {1,2,3}) {
        auto stock=scenario(seq,false);
        CHECK(!rad_dev_vmem_committed());
        CHECK(stock==scenario(seq,true));
        CHECK(!rad_dev_vmem_committed());
    }
    for(int seq : {1,2,3}) {
        cfg.tp=1;
        cfg.max_seqs=seq;
        cfg.ckpt_stage=true;
        KVManager probe;
        OK(probe.plan_groups(vision(),cfg));
        const int hi=(probe.ceiling(W)+Mi-1)/Mi;
        const int lo=probe.pool_mib_for_tokens(W,hi);
        CHECK(lo>0 && lo<=hi);
        std::cout<<"budget seq="<<seq<<" min="<<lo<<" max="<<hi<<std::endl;
        for(int grant : {lo-1,hi+1}) {
            cfg.vram_weights_mib=1;
            cfg.vram_kv_mib=grant;
            Pools pools;
            OK(pools.configure(cfg,0,&rad_malloc_allocator(),&rad_malloc_allocator()));
            CHECK(KVPrealloc(probe,pools.kv(),cfg).begin(cfg)<0);
            CHECK(!pools.kv().committed());
        }
        if(seq>1) for(int grant : {lo,hi-1}) {
            auto stock=scenario(seq,false,grant);
            CHECK(stock==scenario(seq,true,grant));
            CHECK(!rad_dev_vmem_committed());
        }
    }
    std::cout<<"PASS kv-prealloc"<<std::endl;
}
