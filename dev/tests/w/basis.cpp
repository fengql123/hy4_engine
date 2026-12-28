// Run build/basis-test /path/to/weights. No prompt, routing or SSD state.
#include "device/WeightPolicy.hpp"
// Read a real tile for each code. A basis in the inner matrix tests all
// 256 values, including the windows at the two ends of the ring.
#include "format/Manifest.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/kernels/hy4/draw.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>

using namespace splash;
using namespace splash::metal;
using U = uint32_t;
using B = MetalBuffer;
using M = format::Matrix;
using F = _Float16;
using std::to_string;
using std::string;
template<class T> static T *ptr(const B &b) { return static_cast<T *>(b.contents()); }
static void require(bool ok,const string &s) { if (!ok) throw std::runtime_error(s); }
static constexpr float norm=0.08838834764831845f;
static float sign(U i,U j) { return std::popcount(i&j)%2 ? -1.f : 1.f; }

// FORMAT sections 2 and 3. Read individual bits rather than sharing a
// funnel, permutation table or weight extraction with any GPU kernel.
struct Code {
    U d,n,w,m,r,a,b;
    float scale;
    float value(const U *tile,U i,U o) const {
        U lane=4*(o%8)+i%8/2;
        U at=8*lane+4*(o/8)+2*(i/8)+i%2;
        U end=(at/d+1)*n*d/16;
        U c=0;
        for (U k=0;k<w;++k) {
            U bit=(16*n+end-w+k)%(16*n);
            c=2*c+((tile[bit/32]>>(31-bit%32))&1);
        }
        U p=c*m;
        U v=(at%d)*2<d ? p&a : std::rotl(p,int(r))&b;
        float lo=std::bit_cast<F>(uint16_t(v)), hi=std::bit_cast<F>(uint16_t(v>>16));
        return d==4 ? (at%2 ? hi : lo) : float(F(lo+hi));
    }
};
struct Gate {
    MetalBackend gpu;
    size_t words{},dispatches{},errors{};
    std::set<string> mismatches;
    string label;
    B buffer(size_t n, BufferReach reach=BufferReach::Bound) {
        B b=gpu.allocateBuffer(n,BufferStorage::Shared,"basis",reach);
        std::memset(b.contents(),0,n);
        return b;
    }
    B ones(U k) {
        B b=buffer(2*k);
        std::fill_n(ptr<F>(b),k,F(1));
        return b;
    }
    void run(CommandGraph &g) {
        dispatches+=g.command().dispatches.size();
        (void)gpu.submitCommandAsync(g.command()).wait();
    }
    void check(float got,float ref,U i,U o) {
        // A dot with zero lanes accumulates into positive zero.
        if (std::bit_cast<U>(got)!=std::bit_cast<U>(ref)) {
            ++errors;
            if (mismatches.insert(label).second)
                std::fprintf(stderr,"%s row %u col %u GPU %a expected %a\n",label.c_str(),i,o,got,ref);
        }
        ++words;
    }
    // A late scalar tail must always receive the last visits. Pin the
    // entire order, including the transition between 32-row masks.
    void orderedSlots(U rows,U bins) {
        const U ns=rows*16, stride=(ns+std::min(ns,512u)*7)/8;
        auto ids=buffer(4*ns*bins), desc=buffer(32*512), records=buffer(40*stride*bins);
        std::memset(records.contents(),0xff,records.sizeBytes());
        for (U e=0;e<512;++e) ptr<U>(desc)[8*e+1]=e%13!=0;
        for (U i=0;i<ns*bins;++i) {
            // Two hot experts and 14 distinct rotating picks. The
            // sentinel models slots held for the second dispatch.
            U k=i%16, e=k<2 ? k+1 : 3+(i/16*7+k)%509;
            ptr<U>(ids)[i]=i%11 ? e : UINT32_MAX;
        }
        CommandGraph g;
        g.add("experts/18/e_wide",{ids,desc,records},std::array<U,4>{ns,8,0,stride},
              {bins,1,1},{512,1,1});
        g.specialize(std::array<U,4>{1,1,2,0});
        run(g);
        for (U b=0;b<bins;++b) {
            std::array<std::vector<U>,512> visits;
            for (U i=b*ns;i<(b+1)*ns;++i) {
                U e=ptr<U>(ids)[i];
                if (e<512 && e%13) visits[e].push_back(i);
            }
            const auto *p=ptr<U>(records)+10*stride*b;
            U group=0;
            for (U e=0;e<512;++e) {
                const auto &v=visits[e];
                for (U j=0;j<v.size();++j)
                    require(p[10*(group+j/8)+2+j%8]==v[j],"unstable expert order");
                group+=(v.size()+7)/8;
            }
            for (;group<stride;++group) require(!p[10*group+1],"extra expert group");
        }
    }
    void experts(const format::Manifest &m) {
        constexpr U count=14, h=32;
        format::Layer classes;
        std::set<U> rates;
        auto data=buffer(count*3*2*72*4,BufferReach::Addressed);
        auto table=buffer(8*count),desc=buffer(32*count),items=buffer(8*count*3);
        gpu.setTableReach(table,std::span(&data,1));
        U cursor=0;
        std::vector<float> ref(count*3*h*h);
        for (const auto &[layer,l]:m.experts) for (U e=0;e<l.records.size();++e) {
            if (!l.records[e]) continue;
            auto start=l.desc[e][3], np=l.records[e].width/32;
            auto c=l.cases.at(l.items.at(start)[0]);
            if (!rates.insert(c[1]).second) continue;
            U id=classes.cases.size();
            require(id<count,"unexpected class");
            classes.cases.push_back(c);
            Code code{c[0]?2u:4u,c[1],c[2],c[3],c[4],c[5],c[6],std::bit_cast<float>(c[7])};
            std::printf("expert %u layer %u id %u n %u\n",id,layer,e,c[1]);
            ptr<uint64_t>(table)[id]=data.gpuAddress();
            ptr<format::ExpertDescriptor>(desc)[id]={0,h,0,id*3,0,0,0,0};
            // A panel pair is contiguous in the file. Keep two input tiles
            // from each of gate, up and down, with their original ordering.
            for (U j=0;j<3;++j) {
                auto t=ptr<U>(data)+cursor;
                auto offset=l.items.at(start+j*np)[1];
                l.source->readData(4ull*offset,{reinterpret_cast<uint8_t*>(t),8*c[1]});
                ptr<format::Pair>(items)[3*id+j]={id,cursor};
                for (U i=0;i<h;++i) for (U o=0;o<h;++o) {
                    float v=code.value(t+(2*(i/16)+o/16)*(c[1]/2),i%16,o%16);
                    ref[((id*3+j)*h+i)*h+o]=(0.f+v)*code.scale;
                }
                cursor+=2*c[1];
            }
        }
        require(rates.size()==count,"missing expert class");
        auto defs=classes.definitions();
        std::vector<ExpertProgram> programs{{1,h,defs},{2,h,defs},{18,h,defs},{27,h,defs}};
        gpu.installWeightPrograms(programs);
        // Each group names its own input slots. Program 2 uses the 32-row
        // panel split.
        auto test=[&](U layer,string product,U height,bool kil=false,U paired=0) {
            U groups=(h+height-1)/height, slots=count*groups*height;
            auto x=buffer(slots*h*2), ids=buffer(slots*10*4);
            bool direct=product=="one";
            U ny=0;
            for (U k=0;k<count;++k) for (U j=0;j<groups;++j) {
                U base=(k*groups+j)*height;
                if (direct) ptr<U>(ids)[ny++]=k;
                else {
                    auto g=ptr<U>(ids)+10*ny;
                    g[0]=k; g[1]=height;
                    for (U u=0;u<height;++u) g[10*(u/8)+2+u%8]=base+u;
                    // A wide group owns one record per eight slots. The
                    // second 32-row record selects the other output panel.
                    if (height==32) g[11]=33;
                    ny+=(height+7)/8;
                }
                for (U u=0;u<height;++u) {
                    U r=(j*height+u)%h;
                    U pos=(r/16)*16+4*(r%8/2)+2*(r%16/8)+r%2;
                    ptr<F>(x)[(base+u)*h+pos]=1;
                }
            }
            for (bool down:{false,true}) {
                auto y=buffer(4*slots*h*(down?1:2));
                std::memset(y.contents(),0xff,y.sizeBytes());
                string name="experts/"+to_string(layer)+(down?"/e_down_":"/e_gu_")+product;
                CommandGraph g;
                U sgs=kil?4:2;
                g.add(name,{table,ids,x,y,desc,items},DispatchSize{kil&&!down?2u:1u,ny,1},{32*sgs,1,1});
                g.specialize(std::array<U,5>{1,1,sgs,U(kil),paired});
                g.scratch(kil?32*16*sgs*height:16);
                run(g);
                for (U k=0;k<count;++k) {
                    label=name+" height "+to_string(height)+" n "+to_string(classes.cases[k][1]);
                    for (U i=0;i<h;++i) for (U j=0;j<(down?1u:2u);++j) for (U o=0;o<h;++o) {
                        U slot=k*groups*height+i;
                        check(ptr<float>(y)[((down?slot:2*slot+j)*h)+o],
                              ref[((3*k+(down?2:j))*h+i)*h+o],i,o);
                    }
                }
            }
        };
        for (U rows:{17u,31u,32u,33u,129u,255u,256u}) orderedSlots(rows,rows==256?2:1);
        test(1,"one",1); test(18,"one",1,true);
        for (U r=1;r<=4;++r) {
            test(1,"short",r); test(1,"short",r,false,1); test(18,"short",r,true);
        }
        for (U r=1;r<=8;++r) {
            test(1,"m8",r); test(18,"m8",r); test(27,"m8",r);
        }
        test(2,"m8",32);
        std::printf("MEASURED experts %zu words\n",words);
    }
    struct Tile {
        const M &a;
        Code code;
        std::array<U,48> raw{};
        float q[16][16]{};
        explicit Tile(const M &m):a(m),code{m.code==M::Code::Pair?2u:m.code==M::Code::Quad?4u:1u,
                m.n,m.window,m.mult,m.rot,m.mask,m.mask1,m.custom()?m.factor:4096.f} {
            a.data.read(0,{reinterpret_cast<uint8_t*>(raw.data()),2*m.n});
            for (U i=0;i<16;++i) for (U o=0;o<16;++o) q[i][o]=0.f+code.value(raw.data(),i,o);
        }
        void inject(B b,U index=0) const {
            std::memcpy(ptr<U>(b)+index*a.n/2,raw.data(),2*a.n);
        }
        float had(U i,U j,bool transpose=false) const {
            float v=0;
            for (U k=0;k<16;++k) v+=sign(k,j)*(transpose?q[k][i]:q[i][k]);
            return v;
        }
    };
    // Zeros outside one real tile isolate its contribution. For split
    // kernels check the actual unscaled product before the output transform.
    void matrix(const Tile &t,string name,U r,U width,bool fused=false) {
        U rows=(15/r+1)*r;
        auto x=buffer(rows*128*2),w=buffer(8*8*2*t.a.n),y=buffer(rows*128*4);
        t.inject(w);
        for (U i=0;i<rows;++i) ptr<F>(x)[(i%16)*rows+i]=1;
        std::memset(y.contents(),0xff,y.sizeBytes());
        CommandGraph g;
        std::vector<B> args{x,w,y};
        if (fused) args.push_back(ones(128));
        g.add("trunk/"+name,args,DispatchSize{128/width,rows/r,1},{fused?256u:32u,1,1});
        g.parameterAt(2,std::array<U,8>{128,128,rows,1,8,0,0,rows});
        g.specialize(t.a.constants());
        run(g);
        label=name+" n "+to_string(t.a.n);
        for (U i=0;i<rows;++i) for (U o=0;o<16;++o)
            check(ptr<float>(y)[128*i+o],fused?t.had(i%16,o)*(norm*t.code.scale):t.q[i%16][o],i,o);
    }
    void vector(const Tile &t,string name,U r) {
        bool shared=name.starts_with("t_shared"), qkv=name.starts_with("t_qkv");
        U n=qkv?1024:128, planes=shared?3:qkv?2:1;
        U splits=4,k=128*splits,cg=2;
        auto su=ones(k),sv=ones(n),w=buffer(k/16*(n/16)*2*t.a.n);
        t.inject(w);
        CommandGraph g;
        std::vector<B> results;
        for (U first=0;first<16;first+=r) {
            auto x=buffer(4*k*r),y=buffer(4*r*n*2),part=buffer(4*r*n*splits*planes),ctr=buffer(128);
            for (U j=0;j<r;++j) for (U i=0;i<128;++i)
                ptr<float>(x)[j*k+i]=sign((first+j)%16,i)*norm;
            std::array<U,8> tp{k,n,128,splits,128,cg,0,r};
            if (name.starts_with("t_staged")) {
                auto xp=buffer(k*r*2);
                g.add("trunk/t_stage",{x,su,xp},DispatchSize{k/128,r,1},{32,1,1});
                g.parameterAt(2,tp);
                g.specialize(t.a.constants());
                x=xp;
            }
            results.push_back(part);
            std::vector<B> args{x,w,su,sv,y,part,ctr};
            U grid=n/(cg*32);
            if (shared) args.insert(args.end(),{w,su,sv,w,su,sv,buffer(4*n*r)});
            if (qkv) { args.insert(args.end(),{w,su,sv,buffer(4*n*r)}); grid+=576/(cg*32); }
            g.add("trunk/"+name,args,DispatchSize{grid,splits,shared?3u:1u},{64*cg,1,1});
            g.parameterAt(6,tp);
            g.specialize(t.a.constants());
        }
        run(g);
        label=name+" n "+to_string(t.a.n);
        for (U z=0;z<planes;++z) for (U i=0;i<16;++i) for (U o=0;o<16;++o) {
            U stride=qkv && z ? 576:n;
            float val=ptr<float>(results[i/r])[z*n*r*splits+(i%r)*stride+o];
            check(val,t.q[i][o],i,o);
        }
    }
    // One greedy panel per lane. Group all sixteen basis rows into passes of at most eight lanes.
    void gather(const Tile &t,U lanes) {
        constexpr U k=128,n=128;
        auto su=ones(k),sv=ones(n),w=buffer(k/16*(n/16)*2*t.a.n);
        t.inject(w);
        CommandGraph g;
        std::vector<B> scores,winners;
        for (U first=0;first<16;first+=lanes) {
            U live=std::min(lanes,16-first);
            auto x=buffer(4*k*live),y=buffer(4*n*live),best=buffer(8*live);
            // buffer() zeroes the panel indices and the draws (scale zero selects greedy).
            auto lists=buffer(4*live),draws=buffer(sizeof(Hy4Draw)*live);
            for (U j=0;j<live;++j) for (U i=0;i<k;++i)
                ptr<float>(x)[j*k+i]=sign(first+j,i)*norm;
            g.add("trunk/draft_gather",{x,w,su,sv,y,lists,best,draws},
                  std::array<U,8>{k,n,k,1,k,4,1,1},{1,live,1},{256,1,1});
            g.specialize(t.a.constants());
            scores.push_back(y);
            winners.push_back(best);
        }
        run(g);
        label="draft_gather lanes "+to_string(lanes);
        for (U i=0;i<16;++i) {
            const auto *y=ptr<float>(scores[i/lanes])+(i%lanes)*n;
            for (U o=0;o<n;++o) check(y[o],t.had(i,o)*(norm*t.code.scale),i,o);
            const auto *winner=ptr<U>(winners[i/lanes])+2*(i%lanes);
            const auto *best=std::max_element(y,y+n);
            check(std::bit_cast<float>(winner[0]),*best,i,n);
            require(winner[1]==U(best-y),label+" wrong winning token at row "+to_string(i));
        }
    }
    // Both directions of the latent projection. The first value panel
    // starts at output 192, halfway into its transform block.
    void kv(const Tile &t,string family,U r,bool key) {
        string name="t_kvb_"+family+(key?"key_":"value_")+to_string(r);
        auto w=buffer(32*56*2*t.a.n),su=ones(512),sv=ones(896);
        t.inject(w,key?0:12);
        auto zeros=buffer(2*32*512*4);
        CommandGraph g;
        std::vector<B> results;
        float amp=std::nextafter(norm,1.f);
        require(amp*norm==1.f/128,"unit basis");
        for (U first=0;first<16;first+=r) {
            auto x=buffer(2*r*512*4),y=buffer(2*r*576*4);
            results.push_back(y);
            for (U j=0;j<r;++j) for (U i=0;i<128;++i)
                ptr<float>(x)[2*j*(key?256:512)+i]=sign((first+j)%16,i)*(key?1.f/128:amp);
            g.add("trunk/"+name,{w,su,sv,x,zeros,y},std::array<U,2>{2,r},{1,1,1},{256,1,1});
            g.specialize(t.a.constants());
        }
        run(g);
        label=name+" n "+to_string(t.a.n);
        for (U i=0;i<16;++i) for (U o=0;o<16;++o) {
            float v=t.had(i,o,key)*(norm*t.code.scale);
            check(ptr<float>(results[i/r])[2*(i%r)*(key?576:256)+o],key?v*norm:(0.f-v)*.5f,i,o);
        }
    }
    void embedding(const Tile &t) {
        // Token IDs are the basis in output space. Two input blocks exercise the
        // feedback embedding (a single group signals the last proposal step).
        constexpr U k=256,n=128;
        // A pass's embeddings: a token with the end of its rows in the list of rows. Token j is in the rows j and 31-j.
        auto w=buffer(k/16*(n/16)*2*t.a.n),su=ones(k),sv=ones(n),ids=buffer(16*8),rows=buffer(32*4);
        auto plain=buffer(32*k*4),half=buffer(32*k*2),feedback=buffer(16*k*4);
        t.inject(w);
        CommandGraph g;
        for (U j=0;j<16;++j) {
            ptr<U>(ids)[2*j]=j; ptr<U>(ids)[2*j+1]=2*j+2;
            ptr<U>(rows)[2*j]=j; ptr<U>(rows)[2*j+1]=31-j;
        }
        for (bool halves:{false,true}) {
            g.add(halves?"trunk/t_embed_half":"trunk/t_embed",{w,su,sv,ids,rows,halves?half:plain},
                  std::array<U,4>{k,n,1,0},{1,16,1},{256,1,1});
            g.specialize(t.a.constants());
        }
        std::vector<B> proposals;
        for (U first:{0u,8u}) {
            auto winners=buffer(8*8),tokens=buffer(8*2*8);
            for (U j=0;j<8;++j) ptr<U>(winners)[2*j+1]=first+j;
            g.add("draft_feedback",{winners,tokens,w,su,sv,gpu.view(feedback,first*k*4,8*k*4)},
                  std::array<U,8>{k,n,t.a.n,t.a.mult,t.a.mask,1,0,2},{k/128,8,1},{128,1,1});
            proposals.push_back(tokens);
        }
        run(g);
        for (U j=0;j<16;++j) {
            require(ptr<U>(proposals[j/8])[4*(j%8)]==j,"wrong feedback token");
            for (U i=0;i<16;++i) {
                float a=0;
                for (U o=0;o<16;++o) for (U l=0;l<16;++l)
                    a+=sign(l,i)*sign(o,j)*t.q[l][o]*4096;
                for (U row:{j,31-j}) {
                    label="t_embed"; check(ptr<float>(plain)[k*row+i],a/128,i,j);
                    label="t_embed_half"; check(float(ptr<F>(half)[k*row+i]),float(F(a/128)),i,j);
                }
                label="draft_feedback"; check(ptr<float>(feedback)[k*j+i],a/128,i,j);
            }
        }
    }
    void all(const format::Manifest &m) {
        experts(m);
        Tile head(m.matrices.at("lm_head.weight"));
        for (U lanes=1;lanes<=8;++lanes) gather(head,lanes);
        std::set<U> done,kvDone;
        for (const auto &[name,a]:m.matrices) {
            if (a.scaleGroup || a.group=="embedding") continue;
            bool draft=a.group=="drafter";
            U id=a.rateCode()+U(draft)*1024;
            if (a.group=="kv_b" && kvDone.insert(id).second) {
                Tile t(a);
                for (bool key:{false,true}) {
                    for (U r:{1,2,3,4,5,6,7,8}) kv(t,"",r,key);
                    for (U r:{24,32}) kv(t,"mma_",r,key);
                    for (U r:{8,16}) kv(t,"mmd_",r,key);
                }
                std::printf("MEASURED kv_b %s n %u\n",name.c_str(),a.n);
            }
            if (!done.insert(id).second) continue;
            Tile t(a);
            for (U r:{1,2,3,4,5,6,7,8,16}) {
                vector(t,"t_gemvc_"+to_string(r)+"_2",r);
                if (r>=3 && r<=8) vector(t,"t_staged_"+to_string(r),r);
                if (r<=8 && a.n==96) vector(t,"t_qkv_"+to_string(r),r);
                if (r<=8 && !draft) vector(t,"t_shared_"+to_string(r),r);
            }
            for (U r:{8,10,12,14,16,18,20,22,24,26,28,30,32})
                matrix(t,"t_xmma_"+to_string(r),r,32);
            for (U r:{8,16,24,32}) for (auto [s,u]:kTrunkChains) {
                if (u==8 && r>16) continue;
                matrix(t,"t_xmmb_"+to_string(r)+"_"+to_string(s)+"_"+to_string(u),r,16);
            }
            matrix(t,"t_strip_32",32,16);
            matrix(t,"t_strip_64",64,16);
            matrix(t,"tf16_64_16",64,128,true);
            std::printf("MEASURED matrix %s n %u W%u\n",name.c_str(),a.n,a.window);
        }
        require(done.size()==7 && kvDone.size()==5,"missing matrix code");
        embedding(Tile(m.matrices.at("model.embed_tokens.weight")));
        require(!errors,to_string(errors)+" mismatches in "+to_string(mismatches.size())+" paths");
    }
};
int main(int argc,char **argv) try {
    if (argc!=2) return 2;
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    auto start=std::chrono::steady_clock::now();
    Gate gate;
    gate.all(format::Manifest::load(argv[1]));
    std::printf("PASS basis %zu words %zu dispatches %.3fs\n",gate.words,gate.dispatches,
        std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
} catch (const std::exception &e) {
    std::fprintf(stderr,"basis: %s\n",e.what());
    return 1;
}
