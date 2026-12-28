#include "hy4/Neural.hpp"
#include "ane/ProductText.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <set>

namespace splash::hy4 {
using ane::Surface;
using metal::DispatchSize;
using Element=Surface::Element;
namespace {
constexpr uint32_t up(uint32_t n,uint32_t d) {return (n+d-1)/d;}
constexpr uint64_t kPage=16384;
constexpr uint64_t pages(uint64_t bytes) {return (bytes+kPage-1)/kPage*kPage;}

// The step of the whole numbers a matrix' values become: that of its code, whose values are whole numbers of it up to 127, or 1/32 for QTIP's,
// which lie as densely as a normal distribution's and are rounded.
float valueStep(const format::Matrix &a,float factor) {
    if (!a.custom()) return 1.0f/32;
    const auto half=[](uint32_t bits) {return static_cast<float>(std::bit_cast<_Float16>(static_cast<uint16_t>(bits)));};
    int least=127; float most=0;
    const auto take=[&](float v) {
        if (v==0) return;
        int e=0;
        const auto whole=static_cast<uint32_t>(std::ldexp(std::frexp(std::abs(v),&e),24));
        least=std::min(least,e-24+std::countr_zero(whole));
        most=std::max(most,std::abs(v));
    };
    for (uint32_t c=0;c<1u<<a.window;++c) {
        const uint32_t p=c*a.mult,x=p&a.mask,y=(a.code==format::Matrix::Code::Pair ? p<<3 : std::rotl(p,int(a.rot)))&a.mask1;
        for (const uint32_t v:{x,y}) {
            if (a.code==format::Matrix::Code::Pair) take(static_cast<float>(static_cast<_Float16>(half(v)+half(v>>16))));
            else {take(half(v)); take(half(v>>16));}
        }
    }
    const float step=std::ldexp(factor,least);
    if (!(most*factor<=127*step)) throw std::runtime_error("a trunk code has more than 255 values");
    return step;
}

std::string nameOf(size_t form) {return "f"+std::to_string(form);}
}

Neural::Form Neural::Form::of(const format::Matrix &a,uint32_t most) {
    Form f{0,0,a.out};
    for (uint32_t units=1,fewest=UINT32_MAX;units<=8;++units) for (uint32_t segments=1;segments<=8 && units*segments<fewest;++segments)
        if (const uint32_t all=units*segments;a.in%all==0 && a.in/all%128==0 && a.in/all<=2048 && a.in/units<=most) {
            f.inputs=a.in/units; f.segment=a.in/all; fewest=all;
        }
    while (f.outputs>16384 || (f.outputs>8192 && f.inputs>1536)) f.outputs/=2;
    if (!f.segment || a.blockIn!=128 || (a.blockOut!=128 && a.blockOut!=64) || f.outputs%a.blockOut || a.out%f.outputs ||
        (a.blockOut==64 && (a.in!=f.inputs || a.out!=f.outputs)))
        throw std::invalid_argument("a matrix the Neural Engine's products do not take");
    return f;
}

Neural::Neural(MetalBackend &backend,const Weights &weights,MetalBuffer gates,MetalBuffer queries,MetalBuffer more)
    :backend_(backend),queue_(backend,std::chrono::seconds(2)),gates_(std::move(gates)),queries_(std::move(queries)),more_(std::move(more)) {
    held_.fill(UINT32_MAX);
    std::map<std::vector<uint32_t>,float> known;
    std::set<Form> whole,blocks;
    for (const auto &w:weights.layers) {
        auto &roles=layers_.emplace_back();
        const auto put=[&](Role role,const Hy4Projection &p) {
            if (!p.encoded) throw std::invalid_argument("a plain matrix in a prompt pass");
            const auto &a=*p.encoded->matrix;
            const float factor=a.custom() ? a.factor : 4096.0f;
            auto [at,added]=known.try_emplace(a.constants());
            if (added) at->second=valueStep(a,factor);
            // The gates in halves of their inputs, whose sums n_mixed adds, take a quarter less time than in halves of their outputs. The output
            // product in quarters goes to both the Neural Engine and the processor in even shares.
            const uint32_t most=role==Gate ? a.in/2 : role==Output ? 4096 : 8192;
            roles[role]={&*p.encoded,Form::of(a,most),factor/at->second,at->second*HY4_NEURAL_SUM/std::sqrt(float(a.blockOut))};
            if (role==Gate && (roles[role].units()!=2 || roles[role].parts()!=1)) throw std::invalid_argument("the gates' matrix");
            if (role==Output && roles[role].form.inputs!=4096) throw std::invalid_argument("the attention's output matrix");   // n_mixed
            if (roles[role].units()>kUnits) throw std::invalid_argument("a matrix of too many inputs");
            (byBlock(role) || role==Gate ? blocks : whole).insert(roles[role].form);   // what always goes in blocks
        };
        const auto &a=w.attention;
        put(QueryA,a.queryA); put(KeyA,a.kvA); put(Gate,a.gate); put(QueryB,a.queryB); put(KeyB,a.kvB); put(Output,a.output);
        if (w.ffn.dense) {put(DenseGate,w.ffn.gate); put(DenseUp,w.ffn.up); put(DenseDown,w.ffn.down); continue;}
        put(SharedGate,w.ffn.gate); put(SharedUp,w.ffn.up); put(RoutedDown,w.ffn.routedDown); put(SharedDown,w.ffn.down); put(RoutedUp,w.ffn.routedUp);
    }
    forms_.assign(whole.begin(),whole.end());
    whole_=forms_.size();
    std::ranges::set_difference(blocks,whole,std::back_inserter(forms_));

    // The room: the matrices, then what the products of an attention and those of a feed-forward block share, one after the other: their
    // inputs and sums. The gates' and the queries' sums and what the output product reads and makes lie in the memory given. The next attention
    // begins while a feed-forward block's last two products are still made and read: these lie in the last place of its keys' sums, which has to wait.
    // A dense feed-forward block has no place of its own: its matrices lie over the attention's, its inputs over those of QueryA and KeyA, the sums of
    // its gate and up over the keys', and its down product's inputs and sums where the gates' and the output product's sums were.
    const uint64_t rows=kRows.back();
    std::array<uint64_t,2> ends{};
    uint64_t at=0;
    for (uint32_t r=0;r<kRoles;++r) for (const auto &roles:layers_) if (roles[r].matrix)
        weights_[r].bytes=std::max<uint64_t>(weights_[r].bytes,uint64_t{roles[r].matrix->matrix->in}*roles[r].matrix->matrix->out);
    for (uint32_t r=0;r<DenseGate;++r) {weights_[r].at=at; at+=pages(weights_[r].bytes);}
    weights_[DenseGate].at=weights_[QueryA].at;
    weights_[DenseUp].at=weights_[QueryA].at+pages(weights_[DenseGate].bytes);
    weights_[DenseDown].at=weights_[Output].at;
    steps_={at,kSteps*4ull+rows*(HY4_VALUE_DIMS*64/128)*4};
    at+=pages(steps_.bytes);
    ends={at,at};
    for (uint32_t r=0;r<DenseGate;++r) {
        uint64_t in=0,out=0;
        for (const auto &roles:layers_) if (roles[r].matrix) {
            in=std::max<uint64_t>(in,roles[r].matrix->matrix->in);
            out=std::max<uint64_t>(out,uint64_t{roles[r].matrix->matrix->out}*roles[r].units());
        }
        uint64_t &end=ends[r>=SharedGate];
        const uint64_t each=r==KeyB ? kBlock : rows;
        if (r!=Output) {inputs_[r]={end,pages(each*in)}; end+=inputs_[r].bytes*(r==KeyB ? kBlocks : 1);}
        if (r!=Output && r!=Gate && r!=QueryB) {sums_[r]={end,pages(each*out*2)}; end+=sums_[r].bytes*(r==KeyB ? kKeySums : 1);}
    }
    const uint64_t last=sums_[KeyB].at+(kKeySums-1)*sums_[KeyB].bytes,shift=inputs_[SharedDown].at<last ? last-inputs_[SharedDown].at : 0;
    for (uint32_t r=SharedGate;r<DenseGate;++r) {inputs_[r].at+=shift; sums_[r].at+=shift;}
    ends[1]+=shift;
    for (const auto &roles:layers_) if (inputs_[Gate].at-inputs_[QueryA].at<uint64_t{kBlock}*roles[Output].matrix->matrix->in)
        throw std::invalid_argument("the first factors leave no room for the output product's inputs");   // inputPlace
    for (const auto &roles:layers_) if (const Product &gate=roles[DenseGate],&down=roles[DenseDown];gate.matrix) {
        const uint64_t in=gate.matrix->matrix->in,width=gate.matrix->matrix->out,sums=pages(kBlock*width*2);
        inputs_[DenseGate]={inputs_[QueryA].at,pages(kBlock*in)};
        inputs_[DenseUp]={inputs_[KeyA].at,pages(kBlock*in)};
        sums_[DenseGate]={sums_[KeyB].at,sums};
        sums_[DenseUp]={sums_[KeyB].at+sums,sums};
        inputs_[DenseDown]={gates_.sizeBytes()/2,pages(kBlock*width)};
        sums_[DenseDown]={0,kBlock*uint64_t{down.units()}*down.matrix->matrix->out*2};
        const uint64_t blocks=rows/kBlock;
        if (weights_[DenseUp].at+weights_[DenseUp].bytes>weights_[Output].at || weights_[DenseDown].bytes>weights_[Output].bytes ||
            blocks*inputs_[DenseGate].bytes>inputs_[QueryA].bytes || blocks*inputs_[DenseUp].bytes>inputs_[KeyA].bytes || 2*sums>sums_[KeyB].bytes ||
            blocks*inputs_[DenseDown].bytes>gates_.sizeBytes()/2 || blocks*sums_[DenseDown].bytes>queries_.sizeBytes())
            throw std::invalid_argument("a dense feed-forward block wider than the attention");
    }
    room_=backend.allocateBuffer(std::max(ends[0],ends[1]),metal::BufferStorage::Shared,"neural engine products");
    bytes_=room_.sizeBytes();
    if (!more_) {
        more_=backend.allocateBuffer(gates_.sizeBytes(),metal::BufferStorage::Shared,"neural engine gates");
        bytes_+=more_.sizeBytes();
    }
    ready_=queue_.event();
}

void Neural::load(AwakeClock::duration limit,const std::atomic<bool> &leave) {
    for (size_t s=0;s<kRows.size();++s) {
        std::string text="program(1.3)\n{\n";
        for (size_t f=0;f<(kRows[s]>kBlock ? whole_ : forms_.size());++f) text+=ane::productText(nameOf(f),kRows[s],forms_[f].segment,forms_[f].outputs,forms_[f].segments(),ane::Join::Sum);
        programs_[s]=std::make_unique<ane::Program>(text+"}\n",limit,&leave);
    }
    loaded_.store(true);
}

uint32_t Neural::sizeFor(uint32_t rows) {
    for (uint32_t s=0;s<kRows.size();++s) if (rows<=kRows[s]) return s;
    throw std::out_of_range("more rows than the Neural Engine's products take");
}
MetalBuffer Neural::steps(Role role,uint32_t first,uint32_t units) const {
    const uint64_t each=kRows.back()*kUnits,at=(role==KeyB ? kRoles : role)*each,all=role==KeyB ? kBlocks*kBlock : each;   // KeyB: rows before the pass's too
    return place(steps_,(at+first*units)*4,(all-first*units)*4);
}
MetalBuffer Neural::inputPlace(const Product &p,Role role,const Part &part) const {
    const uint64_t block=part.first/kBlock;
    if (role==KeyB) return place(inputs_[role],inputs_[role].bytes*block,inputs_[role].bytes);
    if (role==Output) {   // over the sums of gates of the block before; the first block's where QueryA's inputs and sums were
        const uint64_t bytes=uint64_t{kBlock}*p.matrix->matrix->in;
        return block ? backend_.view(gates_,block*bytes,bytes) : place(inputs_[QueryA],0,bytes);
    }
    if (role==DenseDown) return backend_.view(gates_,inputs_[role].at+block*inputs_[role].bytes,inputs_[role].bytes);
    if (role>=DenseGate) return place(inputs_[role],block*inputs_[role].bytes,inputs_[role].bytes);
    const uint64_t at=uint64_t{part.first}*p.form.segment;
    return place(inputs_[role],at,inputs_[role].bytes-at);
}
MetalBuffer Neural::sumPlace(const Product &p,Role role,const Part &part,uint32_t evaluation) const {
    const uint64_t block=part.first/kBlock,on=evaluation*Surface::bytes(capacity(role,part),p.form.outputs,Element::Float16);
    if (role==KeyB) return place(sums_[role],sums_[role].bytes*(block%kKeySums)+on,sums_[role].bytes-on);
    if (role==Output) {
        const uint64_t bytes=uint64_t{kBlock}*p.units()*p.matrix->matrix->out*2;
        return backend_.view(queries_,block*bytes+on,bytes-on);
    }
    if (role==DenseDown) return backend_.view(queries_,block*sums_[role].bytes+on,sums_[role].bytes-on);
    if (role>=DenseGate) return place(sums_[role],block%kKeySums*sums_[KeyB].bytes+on,sums_[role].bytes-on);
    const uint64_t at=uint64_t{part.first}*p.form.outputs*2;
    if (role==Gate) {
        const uint64_t half=uint64_t{kRows.back()}*p.form.outputs*2;
        return 2*half<=gates_.sizeBytes() ? backend_.view(gates_,evaluation*half+at,half-at) : backend_.view(evaluation ? more_ : gates_,at,half-at);
    }
    if (role==QueryB) return backend_.view(queries_,at+on,queries_.sizeBytes()-at-on);
    return place(sums_[role],at+on,sums_[role].bytes-at-on);
}

void Neural::unpack(CommandGraph &graph,uint32_t layer,std::initializer_list<Role> roles) {
    graph.together([&] {
        for (const Role r:roles) {
            const Product &p=product(layer,r);
            if (std::exchange(held_[r],layer)==layer) continue;
            if (r>=DenseGate) {   // in the place of others, as they are in its
                held_[r]=UINT32_MAX;
                for (uint32_t over=r==DenseDown ? Output : QueryA;over<(r==DenseDown ? SharedGate : Output);++over) held_[over]=UINT32_MAX;
            }
            const auto &a=*p.matrix->matrix;
            graph.add("neural/n_weights",{p.matrix->tiles,place(weights_[r],0,uint64_t{a.in}*a.out)},
                      Hy4NeuralWeights{a.in,a.out,p.form.segment,p.form.outputs,p.scale},{up(a.out,512),a.in/128,1},{256,1,1});
            graph.specialize(a.constants());
        }
    });
}

// Whether a matrix takes what comes into a branch, and whether its outputs are what a branch gives.
static bool begins(Neural::Role r) {
    return r<=Neural::Gate || (r>=Neural::SharedGate && r<=Neural::RoutedDown) || r==Neural::DenseGate || r==Neural::DenseUp;
}
static bool ends(Neural::Role r) {return r==Neural::Output || r==Neural::SharedDown || r==Neural::RoutedUp || r==Neural::DenseDown;}
void Neural::addInputs(std::vector<MetalBuffer> &buffers,uint32_t layer,const Part &part,std::initializer_list<Role> roles) const {
    const auto each=[&](const auto &of) {for (uint32_t i=0;i<3;++i) buffers.push_back(of(*(roles.begin()+(i<roles.size() ? i : 0))));};
    each([&](Role r) {return product(layer,r).matrix->suh;});
    each([&](Role r) {return inputPlace(product(layer,r),r,part);});
    each([&](Role r) {return steps(r,part.first);});
}
void Neural::inputs(CommandGraph &graph,uint32_t layer,const MetalBuffer &x,const Part &part,std::initializer_list<Role> roles) {
    const Product &first=product(layer,*roles.begin());
    const uint32_t in=first.matrix->matrix->in;
    std::vector<MetalBuffer> buffers{x};
    addInputs(buffers,layer,part,roles);
    graph.add(begins(*roles.begin()) ? "neural/n_inputs_half" : "neural/n_inputs",std::move(buffers),
              Hy4NeuralInputs{in,part.rows,uint32_t(roles.size()),first.form.segment,capacity(*roles.begin(),part)},{1,up(part.rows,8),1},{in/4,1,1});
}
void Neural::between(CommandGraph &graph,const Sums &from,const std::vector<MetalBuffer> &streams,const Hy4AdvanceParams &update,uint32_t layer,
                     const Part &part,std::initializer_list<Role> roles,bool keep) {
    const Role other=from.other.value_or(from.role);
    const Product &last=product(from.layer,from.role),&more=product(from.layer,other),&first=product(layer,*roles.begin());
    const auto &a=*last.matrix->matrix;
    if (a.out!=HY4_HIDDEN || a.blockOut!=128 || first.matrix->matrix->in!=HY4_HIDDEN || (from.other && more.units()!=1) || from.part.rows!=part.rows)
        throw std::invalid_argument("branches that do not meet in one step");
    std::vector<MetalBuffer> buffers{sumPlace(last,from.role,from.part),steps(from.role,from.part.first,last.units()),last.matrix->svh,
                                     sumPlace(more,other,from.part),steps(other,from.part.first),more.matrix->svh};
    buffers.insert(buffers.end(),streams.begin(),streams.end());
    addInputs(buffers,layer,part,roles);
    graph.add("neural/n_between",std::move(buffers),
              Hy4NeuralBetween{{part.rows,a.out,last.units(),capacity(from.role,from.part)*a.out,last.unit},more.unit,update,
                               {HY4_HIDDEN,part.rows,uint32_t(roles.size()),first.form.segment,capacity(*roles.begin(),part)},keep},
              {part.rows,1,1},{384,1,1});
}
void Neural::gatedInputs(CommandGraph &graph,uint32_t layer,uint32_t rows) {
    const Product &gate=product(layer,SharedGate),&upper=product(layer,SharedUp),&down=product(layer,SharedDown);
    const uint32_t in=down.matrix->matrix->in;
    graph.add("neural/n_gated",{sumPlace(gate,SharedGate,rows),steps(SharedGate),gate.matrix->svh,sumPlace(upper,SharedUp,rows),steps(SharedUp),
                                upper.matrix->svh,down.matrix->suh,inputPlace(down,SharedDown,rows),steps(SharedDown)},
              Hy4NeuralGated{gate.unit,upper.unit,{in,rows,1,down.form.segment,capacity(SharedDown,rows)}},{1,up(rows,8),1},{in/4,1,1});
}
void Neural::mixedInputs(CommandGraph &graph,uint32_t layer,const Part &part,const MetalBuffer &values) {
    const Product &gate=product(layer,Gate),&out=product(layer,Output);
    const auto &a=*out.matrix->matrix;
    if (part.rows>kBlock) throw std::out_of_range("a block of the output product");
    graph.add("neural/n_mixed_"+std::to_string(a.mixGroup),
              {sumPlace(gate,Gate,part),steps(Gate,part.first),gate.matrix->svh,values,out.matrix->signs,out.matrix->permutation,out.matrix->suh,
               inputPlace(out,Output,part),steps(Output,part.first,out.units()),sumPlace(gate,Gate,part,1)},
              Hy4NeuralMixed{part.rows,a.in,gate.form.outputs,capacity(Gate,part)*gate.form.outputs,out.form.segment,kBlock,out.form.inputs,gate.unit},
              {up(part.rows,2),a.in/out.form.inputs,1},{256,1,1});
}
void Neural::denseInputs(CommandGraph &graph,uint32_t layer,const Part &part,const MetalBuffer &room) {
    const Product &gate=product(layer,DenseGate),&upper=product(layer,DenseUp),&down=product(layer,DenseDown);
    const uint32_t in=down.matrix->matrix->in;
    const Hy4NeuralWide p{{part.rows,in,gate.form.outputs,kBlock*gate.form.outputs,down.form.segment,kBlock,down.form.inputs,gate.unit},upper.unit};
    const auto peaks=place(steps_,kSteps*4ull,uint64_t{kBlock}*(in/128)*4);
    if (part.rows>kBlock || room.sizeBytes()<uint64_t{kBlock}*in*2) throw std::out_of_range("a dense down product's room");
    graph.add("neural/n_gated_wide",{sumPlace(gate,DenseGate,part),steps(DenseGate,part.first),gate.matrix->svh,sumPlace(upper,DenseUp,part),
                                     steps(DenseUp,part.first),upper.matrix->svh,down.matrix->suh,room,peaks},p,{up(part.rows,8),up(in,1024),1},{256,1,1});
    graph.add("neural/n_round",{room,peaks,inputPlace(down,DenseDown,part),steps(DenseDown,part.first,down.units())},p.gate,
              {in/down.form.segment,part.rows,1},{32,1,1});
}

Neural::Point Neural::ready(CommandGraph &graph) {
    const Point p=queue_.next(ready_);
    graph.signal(p.event,p.value);
    return p;
}

const std::vector<ane::Program::Binding> &Neural::bindings(const Product &p,Role role,const Part &part) {
    const Form &f=p.form;
    const uint32_t size=sizeFor(part.rows),rows=kRows[size],room=capacity(role,part),units=p.units(),parts=p.parts();
    auto &made=bindings_[Key{role,part.first,room,size,f,units*parts}];
    if (!made.empty()) return made;
    if (part.first%kBlock || (byBlock(role) ? 0 : part.first)+rows>room) throw std::out_of_range("a part of a product");
    const auto &program=*programs_[size];
    const uint32_t procedure=program.procedure(nameOf(std::ranges::find(forms_,f)-forms_.begin()));
    const uint64_t piece=uint64_t{f.segment}*f.outputs;
    const auto x=inputPlace(p,role,part);
    const auto over=[&](const MetalBuffer &all,uint64_t index,uint32_t width,Element e) {
        return Surface::over(backend_.view(all,index*Surface::bytes(room,width,e),Surface::bytes(rows,width,e)),rows,width,e);
    };
    std::vector<ane::Program::Binding> all;
    for (uint32_t u=0;u<units;++u) for (uint32_t o=0;o<parts;++o) {
        std::vector<Surface> in;
        for (const std::string &name:program.inputs(procedure)) {
            const uint32_t s=u*f.segments()+uint32_t(std::stoul(name.substr(1)));
            in.push_back(name[0]=='w' ? Surface::over(place(weights_[role],(uint64_t{o}*units*f.segments()+s)*piece,piece),f.segment,f.outputs,Element::Int8)
                                      : over(x,s,f.segment,Element::Int8));
        }
        all.push_back(program.bind(procedure,in,over(sumPlace(p,role,part,u*parts+o),0,f.outputs,Element::Float16)));
    }
    return made=std::move(all);
}

void Neural::note(Role role,const Part &part,uint32_t evaluation,uint32_t evaluations,const Point &end) {
    for (uint32_t b=part.first/kBlock;b*kBlock<part.first+part.rows;++b) {
        auto &waits=waits_[role][b];
        waits.resize(evaluations);
        waits[evaluation]=end;
    }
}
void Neural::run(uint32_t layer,Role role,const Part &part,uint32_t evaluation,std::vector<Point> after) {
    const auto &all=bindings(product(layer,role),role,part);
    auto &events=events_[role][part.first/kBlock];
    while (events.size()<all.size()) events.push_back(queue_.event());
    const Point end=queue_.next(events[evaluation]);
    if (lately_[0]) after.push_back(*lately_[0]);
    lately_={lately_[1],end};
    queue_.add(all[evaluation],std::move(after),end);
    note(role,part,evaluation,all.size(),end);
}
void Neural::run(uint32_t layer,Role role,const Part &part,std::vector<Point> after) {
    for (uint32_t e=0;e<evaluations(layer,role);++e) run(layer,role,part,e,after);
}

namespace {
// Calls `go` once all points are reached.
void whenReached(std::vector<ane::Queue::Point> points,std::function<void()> go) {
    if (points.empty()) return go();
    const auto p=points.back();
    points.pop_back();
    p.event.notify(p.value,[points=std::move(points),go=std::move(go)] {whenReached(points,go);});
}
}

void Neural::runOnUnits(uint32_t layer,std::span<const Share> shares,std::vector<Point> after) {
    struct Job {cpu::MatrixUnits::Product product; Point end; std::array<MetalBuffer,3> memory;};
    std::vector<Job> jobs;
    for (const Share &s:shares) {
        const Product &p=product(layer,s.role);
        const Form &f=p.form;
        const uint32_t room=capacity(s.role,s.part),units=p.units(),parts=p.parts(),unit=s.evaluation/parts,out=s.evaluation%parts;
        const uint64_t in=Surface::bytes(room,f.segment,Element::Int8),matrix=uint64_t{f.segment}*f.outputs*f.segments();
        const auto x=inputPlace(p,s.role,s.part),y=sumPlace(p,s.role,s.part,s.evaluation),w=place(weights_[s.role],(uint64_t{out}*units+unit)*matrix,matrix);
        auto &ends=unitEnds_[s.role][s.part.first/kBlock];
        while (ends.size()<units*parts) ends.push_back({backend_.newSharedEvent(),0});
        Point &end=ends[s.evaluation];
        ++end.value;
        jobs.push_back({{static_cast<const int8_t *>(x.contents())+uint64_t{unit}*f.segments()*in,in,static_cast<const int8_t *>(w.contents()),
                         static_cast<_Float16 *>(y.contents()),
                         s.part.rows,f.segment,f.segments(),f.outputs},end,{x,y,w}});
        note(s.role,s.part,s.evaluation,units*parts,end);
    }
    if (jobs.empty()) return;
    whenReached(std::move(after),[units=units_,jobs=std::move(jobs)] {
        for (const Job &j:jobs) {
            try {units->start(std::span(&j.product,1),[j] {j.end.event.signal(j.end.value);});}
            catch (const std::exception &e) {
                std::fprintf(stderr,"The processor's matrix units: %s\n",e.what());
                std::abort();   // the sums are missing, and nothing else would compute them
            }
        }
    });
}
void Neural::wait(CommandGraph &graph,Role role,uint32_t first) const {
    for (const Point &p:waits_[role][first/kBlock]) graph.wait(p.event,p.value);
}

void Neural::occupy(CommandGraph &graph,uint32_t layer,Role role,const Part &part,uint32_t evaluations) const {
    // The kernel's steps for an evaluation and for a row of it. Measured on an M4 Pro, whose GPU takes about 12 ns for one at its highest clock.
    constexpr uint32_t each=9600,row=79;
    graph.add("neural/n_occupy",{sumPlace(product(layer,role),role,part)},evaluations*(each+row*kRows[sizeFor(part.rows)]),{1,1,1},{1,1,1});
}

void Neural::rows(CommandGraph &graph,uint32_t layer,Role role,const MetalBuffer &y,const Part &part) const {
    const Product &p=product(layer,role);
    const auto &a=*p.matrix->matrix;
    graph.add((ends(role) ? "neural/n_halves_" : "neural/n_floats_")+std::to_string(a.blockOut),
              {sumPlace(p,role,part),steps(role,part.first,p.units()),p.matrix->svh,y},
              Hy4NeuralSums{part.rows,a.out,p.units(),capacity(role,part)*a.out,p.unit},{a.out/a.blockOut,up(part.rows,8),1},{32,1,1});
}
void Neural::queries(CommandGraph &graph,uint32_t layer,const Part &part,const MetalBuffer &positions,const MetalBuffer &frequencies,bool turned,
                     const MetalBuffer &back) const {
    const Product &p=product(layer,QueryB);
    const uint32_t heads=p.matrix->matrix->out/HY4_QUERY_HEAD;
    const Hy4NeuralQueries q{part.rows,heads,turned,p.unit};
    if (back) graph.add("neural/n_queries_paired",{sumPlace(p,QueryB,part),steps(QueryB,part.first),p.matrix->svh,positions,frequencies,back},q,
                        {up(heads,8),up(part.rows,2),1},{32,1,1});
    else graph.add("neural/n_queries",{sumPlace(p,QueryB,part),steps(QueryB,part.first),p.matrix->svh,positions,frequencies},q,
                   {up(heads,16),part.rows,1},{32,1,1});
}
void Neural::keys(CommandGraph &graph,uint32_t layer,const Part &part,const Products::Ring &ring) const {
    const Product &p=product(layer,KeyB);
    const uint32_t out=p.matrix->matrix->out;
    if (ring.slot%8 || part.rows%8) throw std::invalid_argument("a block of keys starts within 8 slots");
    graph.add("neural/n_keys",{sumPlace(p,KeyB,part),steps(KeyB,part.first),p.matrix->svh,ring.keys,ring.values,ring.steps},
              Hy4NeuralKeys{part.rows,out,p.form.outputs,kBlock*p.form.outputs,ring.slot,ring.mask,p.unit},{out/896,part.rows/8,1},{224,1,1});
}

} // namespace splash::hy4
