// Derived from Splash (Apache-2.0): runtime/main.mm at upstream commit d40c250f. Modified for the Hy4 engine.
#include "hy4/Activation.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/kernels/hy4/hy4_abi.h"
#import <Foundation/Foundation.h>
#include "engine/FdTransport.hpp"
#include "engine/CacheDirectory.hpp"
#include "engine/DiskLabels.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>
#include <functional>
#include "device/KernelTable.hpp"
#include <cstdio>
#include "engine/MemoryGovernor.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/StreamedMemoryPlan.hpp"
#include "engine/KvPageTier.hpp"
#include "hy4/Runtime.hpp"
#include "ops/ExecutionPlans.hpp"
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <libproc.h>
#include <csignal>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <numeric>

namespace {
using namespace splash;
using namespace splash::engine;
using Limits=model::ExecutionLimits;
namespace fs=std::filesystem;
namespace w=splash::hy4;

// How many chunks of a prompt go through a pass's layers one after the other where the store holds `room` of all experts' bytes: as many as it takes until
// the drive brings the missing ones while the chunks are computed. An M4 Pro's reads between a sixth and a fifth of all experts in the time of a chunk.
uint32_t promptBlocks(uint64_t room,uint64_t all) {
    return std::min<uint32_t>(w::Target::kGroupBlocks,1+uint32_t(5.4*(1-double(room)/all)));
}
// The most layers they do so together: their experts stay until the last chunk has used them, in a third of the room, beside those of the next layers.
uint32_t promptLayers(const prefetch::StorePlan &plan,size_t width,uint64_t room) {
    uint64_t largest=0;
    for (auto at=plan.sizes.begin();at<plan.sizes.end();at+=width) largest=std::max(largest,std::accumulate(at,at+width,uint64_t{0}));
    return std::clamp<uint64_t>(room/3/largest,1,w::Target::kGroupLayers);
}
struct Options {
    fs::path root,cacheRoot;
    bool persistent=false;
    uint32_t context=65536,lanes=Limits::defaultLanes;
    uint64_t limit=0,expert=0,disk=UINT64_MAX,writes=0;
    double share=0.5,idle=600; // --decode-share: Splash's default (user 12-21: back to the fork's 0.5; the flag stays)
    bool retain=true,verifyAll=false;
    Options(int argc,char **argv) {
        if (argc<5 || std::string_view(argv[1])!="serve-native")
            throw std::invalid_argument("expected serve-native WEIGHT_DIRECTORY CONTEXT MEMORY [DISK]");
        root=fs::canonical(argv[2]);
        if (std::string_view(argv[3])!="auto") context=std::stoul(argv[3]);
        if (std::string_view(argv[4])!="auto") limit=std::stoull(argv[4]);
        int n=5;
        if (n<argc && argv[n][0]!='-') disk=std::stoull(argv[n++]);
        while (n<argc) {
            std::string flag=argv[n++];
            // Routing penalty: --expert-cache-bias may stand without a value (turned on: 0.2).
            if (flag=="--expert-cache-bias" && (n>=argc || std::string_view(argv[n]).starts_with("--"))) {
                setenv("HY4_EXPERT_BIAS","on",1);
                continue;
            }
            if (n>=argc) throw std::invalid_argument("missing value "+flag);
            std::string value=argv[n++];
            if (flag=="--max-concurrent-requests") lanes=std::stoul(value);
            else if (flag=="--expert-memory") {
                retain=value!="off";
                if (retain && value!="auto") expert=std::stoull(value);
            } else if (flag=="--max-cache-disk-writes") writes=std::stoull(value);
            else if (flag=="--persistent-cache") persistent=value=="on";
            else if (flag=="--cache-dir") cacheRoot=fs::absolute(value);
            else if (flag=="--verify-rows") verifyAll=value=="all";
            else if (flag=="--decode-share") share=std::stod(value);
            else if (flag=="--idle-release") idle=value=="off"?INFINITY:std::stod(value);
            else if (flag=="--relaunch-context") context=std::stoul(value);
            // Lossy, 0.2 by default: the flag sets HY4_EXPERT_BIAS before anything reads it.
            else if (flag=="--expert-cache-bias") setenv("HY4_EXPERT_BIAS",value.c_str(),1);
            else throw std::invalid_argument("unsupported Hy4 option "+flag);
        }
        if (!context || !lanes || lanes>Limits::maximumBatchWidth || context>SPLASH_MAXIMUM_CONTEXT_TOKENS)
            throw std::invalid_argument("invalid context or lane count");
    }
};

// the saved kernel table's key: device (name, GPU family, cores), OS build, engine build (this
// executable's bytes), weight file (manifest), the calibrated row range. Another key re-measures.
std::string hexDigest(NSData *data) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes,(CC_LONG)data.length,digest);
    std::string out;
    for (auto byte:std::span(digest,8)) {
        static constexpr char hex[]="0123456789abcdef";
        out+=hex[byte>>4]; out+=hex[byte&15];
    }
    return out;
}
std::string kernelTableKey(const Options &o,const DeviceCapabilities &device,uint32_t maxRows) {
    char build[64]={};
    size_t size=sizeof build;
    if (sysctlbyname("kern.osversion",build,&size,nullptr,0)) std::snprintf(build,sizeof build,"unknown");
    NSString *exe=[[NSBundle mainBundle] executablePath];
    NSData *binary=exe?[NSData dataWithContentsOfFile:exe options:NSDataReadingMappedIfSafe error:nil]:nil;
    NSData *manifest=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:(o.root/"manifest.json").c_str()]];
    std::string key=device.deviceName+"/family"+std::to_string(device.appleGpuFamily)+"/cores"+
                    std::to_string(device.gpuCoreCount)+"/os"+build+"/engine"+(binary?hexDigest(binary):"unknown")+
                    "/weights"+(manifest?hexDigest(manifest):"unknown")+"/rows"+std::to_string(maxRows)+
                    "/maxall/v1";
    for (auto &c:key) if (c==' ' || c=='\n') c='_';
    return key;
}

std::string cacheNamespace(const Options &o,const kv::Layout &layout,const metal::WeightPolicy &policy,uint32_t tile) {
    NSMutableData *data=[NSMutableData data];
    for (auto name:{"manifest.json","tokenizer/config.json"}) {
        auto path=o.root/name;
        NSData *bytes=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        if (!bytes) throw std::runtime_error("cannot identify Hy4 installation");
        [data appendData:bytes];
    }
    // This version binds the cache to the target's KV representation and
    // checkpoint semantics. Change it if either layout or math changes.
    std::string version="hy4-mla-f32-v3/"+std::to_string(layout.bytesPerModelPage());
    version+="/float/"+std::to_string(tile);
    version+="/p1i-c/1024";
    version+="/p1i-wide-v1";
    if (policy.projection.matrixEdge)
        version+="/edges-"+std::to_string(policy.projection.matrixEdge)+"-"+
                 std::to_string(policy.projection.linearEdge);
    version+="/kvb-direct/matrix-eight";
    if (policy.splitAttentionRows==16) version+="/tc16";
    version+="/strip-tail-v2/"+std::to_string(policy.stripRows);
    version+="/kv8/pages-int8-lr";
    if (w::kvPack4()) version+="/slim-pack4m";
    // Routing penalty: decode under the routing penalty writes different KV; never share pages with exact routing.
    if (w::expertBias()>0) version+="/ebias-"+std::to_string(w::expertBias());
    // a measured kernel choice can change the arithmetic of decode rows (and of a prompt's short tail):
    // pages written under another table are not shared.
    if (auto &table=metal::KernelTable::instance(); table.active() && table.departures())
        version+="/ktable-"+table.digest();
    [data appendBytes:version.data() length:version.size()];
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes,data.length,digest);
    std::string ns;
    for (auto byte:std::span(digest,16)) {
        static constexpr char hex[]="0123456789abcdef";
        ns+=hex[byte>>4]; ns+=hex[byte&15];
    }
    return ns;
}

// SIGTERM, SIGINT and SIGHUP end the transport loop instead of killing the
// process, so the normal destructors run. An inherited ignored SIGHUP (nohup)
// stays ignored. Ignore SIGPIPE so that a closed
// parent pipe surfaces as EPIPE, which ends the transport as a shutdown.
std::atomic<engine::FdTransport *> gShutdownTransport{nullptr};

void requestShutdownFromSignal(int) {
  const int savedErrno = errno;
  if (engine::FdTransport *transport =
          gShutdownTransport.load(std::memory_order_acquire)) {
    transport->requestShutdown();
  }
  errno = savedErrno;
}

// Keep shutdown idempotent through process teardown. Detach the transport before
// it is destroyed. Later stop signals remain harmless until process exit.
class ShutdownSignals final {
public:
  explicit ShutdownSignals(engine::FdTransport &transport) {
    gShutdownTransport.store(&transport, std::memory_order_release);
    struct sigaction action {};
    action.sa_handler = requestShutdownFromSignal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    for (const int number : {SIGTERM, SIGINT, SIGHUP}) {
      struct sigaction inherited {};
      if (number == SIGHUP && sigaction(number, nullptr, &inherited) == 0 &&
          inherited.sa_handler == SIG_IGN)
        continue;
      sigaction(number, &action, nullptr);
    }
    std::signal(SIGPIPE, SIG_IGN);
  }
  ShutdownSignals(const ShutdownSignals &) = delete;
  ShutdownSignals &operator=(const ShutdownSignals &) = delete;
  ~ShutdownSignals() {
    gShutdownTransport.store(nullptr, std::memory_order_release);
  }
};

int serve(const Options &options) {
    FdTransport transport(STDIN_FILENO,STDOUT_FILENO);
    ShutdownSignals signals(transport);
    auto m=format::Manifest::load(options.root);
    // Manifest::load already requires a digest match to the explicitly pinned private pack.
    if (m.name!=w::Descriptor::weight)
        throw std::invalid_argument("expected the Hy4 manifest");
    auto config=options.root/"tokenizer/config.json";
    NSData *json=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:config.c_str()]];
    NSDictionary *text=json?[NSJSONSerialization JSONObjectWithData:json options:0 error:nil][@"text_config"]:nil;
    if (!text || [text[@"vocab_size"] unsignedIntValue]!=m.descriptor.vocabulary ||
        [text[@"max_position_embeddings"] unsignedIntValue]<options.context || !text[@"eos_token_id"])
        throw std::runtime_error("missing or inconsistent Hy4 tokenizer configuration");
    uint32_t eos=[text[@"eos_token_id"] unsignedIntValue];
    metal::MetalBackend gpu;
    auto &device=gpu.capabilities();
    auto policy=metal::WeightPolicy::select(device);
    auto tile=w::tileCapacity(policy);
    std::cerr<<"MEASURED resolved tile strip fixed "<<tile<<" "<<policy.stripRows
             <<" 0\n";
    uint64_t requested=0;
    if (const char *raw=std::getenv("HY4_MEMORY_LIMIT_BYTES")) {
        const std::string_view value(raw);
        const char *end=raw+value.size();
        const auto parsed=std::from_chars(raw,end,requested);
        if (parsed.ec!=std::errc{} || parsed.ptr!=end || !requested)
            throw std::invalid_argument("HY4_MEMORY_LIMIT_BYTES requires a positive decimal byte count");
    }
    const uint64_t detected=device.physicalMemoryBytes;
    if (!detected) throw std::runtime_error("missing physical memory size");
    const auto physical=requested?std::min(detected,requested):detected;
    auto limit=EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes,options.limit,physical);
    // An explicit Metal budget may tighten the whole-process ceiling, but
    // may never bypass the host margin on a memory-limited installation.
    if (requested)
        limit=std::min(limit,EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes,0,physical));
    // An optional lower cap leaves memory for other workloads.
    if (const char *safe=std::getenv("HY4_SHARED_METAL_LIMIT"))
        limit=std::min<uint64_t>(limit,std::stoull(safe));
    std::vector<metal::ExpertProgram> programs;
    for (auto &[i,l]:m.experts) programs.push_back({i,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs);
    // The weight pipelines of the kernels the policy selects now. Called again once the measured kernel table has
    // changed that selection: only the pipelines the table adds are created then.
    const auto prepareWeightPipelines=[&] {
        return ops::ExecutionPlans{policy,m,tile}.prepare(gpu);
    };
    {
        auto [classes,plans]=prepareWeightPipelines();
        std::cerr<<"MEASURED startup row classes and weight pipelines "<<classes<<" "<<plans<<"\n";
        // Prepare the attention pipelines for decode, verify blocks, drafting, short histories and prefill.
        std::vector<metal::ComputeDispatch> attention;
        for (const char *name:{"hy4_mla_attend_tc_q8l","hy4_mla_attend_tcw_q8l",
                               "hy4_mla_w1_q8l","hy4_mla_draft_q8l","hy4_mla_merge","hy4_kv_int8",
                               "p1_short_q8","p1_short16_q8","p1_short8_q8","p1_range_q8",
                               "win_gather_q8","win_turn","win_pair","win_codes","win_weights","win_values","pick_absorb","pick_absorb_plain","pick_weights","pick_values",
                               "pick_expand","hy4_kv_basis","hy4_kv_basis_f32","hy4_kv_basis_half","hy4_kv_unpack",
                               "plain_product_half_bf16","plain_product_half_half","plain_product_half_f32","to_half_f32","to_half_bf16",
                               "p1_advance","p1_advance_f32","p1_advance_head","p1_update","p1_rms_half_f32",
                               "p1_tokenHistory_half","p1_history"}) {
            metal::ComputeDispatch d;
            d.pipelineName=name;
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            attention.push_back(std::move(d));
        }
        // The constant-free step kernels a drafted decode creates by its first passes (rows 1-8, index, drafter,
        // sampling, residual stream): 52-60 pipelines, 43-86 ms cold.
        // p1_absorb_edge, p1_expand_edge, p1_linear_edge (a prompt's last rows, e.g. the 40-row tail
        // of an 8,232-token prompt) and p1_absorb_r8 (8-row verify) were late in every run
        // (17 ms cold shader cache, 0.5 ms warm).
        // host_step_wait is the backend's own (created by its first host step, 0.1-0.2 ms).
        for (const char *name:{"hy4_scatter","hy4_add","hy4_choose","draft_spread","draft_norms","draft_correct",
                               "draft_feedback","hy4_hyper_post","hy4_index_pending","hy4_index_pool",
                               "hy4_index_score","hy4_index_score_prefill","hy4_index_select","hy4_linear_bf16w_f32_bf16",
                               "hy4_linear_dec8_bf16w_f32_f32","hy4_rope","hy4_route","hy4_swiglu","p1_absorb",
                               "p1_absorb64","p1_absorb_edge","p1_absorb_r4","p1_absorb_r6","p1_absorb_r8","p1_collapse",
                               "p1_expand","p1_expand64","p1_expand_edge","p1_expand_r2",
                               "p1_expand_r4","p1_index_heads","p1_index_key","p1_index_query1","p1_index_query2",
                               "p1_index_query3","p1_index_query4","p1_index_query5","p1_index_query7",
                               "p1_index_step_1","p1_index_step_2","p1_index_step_3","p1_index_step_4",
                               "p1_index_step_5","p1_index_step_6","p1_index_step_7","p1_index_step_8","p1_linear","p1_linear64","p1_linear_edge",
                               "p1_mix","p1_mix_rows","p1_qk_ready","p1_residual","p1_rms_bf16_bf16","p1_rms_bf16_f32",
                               "p1_rms_f32_f32","p1_streams","p1_tokenHistory","state_copy"}) {
            metal::ComputeDispatch d;
            d.pipelineName=name;
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            attention.push_back(std::move(d));
        }
        // Prepare all lane-batched decode stages.
        for (const char *name:{"hy4_kv_int8_lanes","hy4_mla_attend_tc_q8l_lanes","hy4_mla_attend_tcw_q8l_lanes",
                               "hy4_mla_w1_q8l_lanes","hy4_index_pool_lanes","hy4_index_pending_lanes",
                               "hy4_index_select_lanes","p1_index_step_1_lanes","p1_index_step_2_lanes",
                               "p1_index_step_3_lanes","p1_index_step_4_lanes","p1_index_step_5_lanes",
                               "p1_index_step_6_lanes","p1_index_step_7_lanes","p1_index_step_8_lanes"}) {
            metal::ComputeDispatch d;
            d.pipelineName=name;
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            attention.push_back(std::move(d));
        }
        if (w::kvPack4())
            for (std::string name:{std::string("hy4_kv_basis"),std::string("hy4_kv_basis_f32"),std::string("hy4_kv_pack"),std::string("hy4_kv_pack_mean"),std::string("hy4_kv_unpack"),
                                   std::string("hy4_kv_need"),std::string("hy4_kv_gather"),std::string("hy4_mla_attend_tc_q8lg"),
                                   std::string("hy4_mla_attend_tc_q8lp"),
                                   std::string("hy4_mla_attend_tc_q8lp_lanes")}) {
                metal::ComputeDispatch d;
                d.pipelineName=name;
                d.threadgroups={1,1,1}; d.threadsPerThreadgroup={name=="hy4_kv_pack_mean"?96u:name=="hy4_kv_need"||name=="hy4_kv_gather"||name=="hy4_mla_attend_tc_q8lg"?128u:name.starts_with("hy4_kv")?64u:32u,1,1};
                attention.push_back(std::move(d));
            }
        if (w::expertBias()>0) {
            metal::ComputeDispatch d;
            d.pipelineName="hy4_route_bias";
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            attention.push_back(std::move(d));
        }
        gpu.preparePipelines(attention);
        // Warm batched absorb and edge projection for concurrent passes above eight rows.
        for (const char *name:{"p1_absorb_r8","p1_linear_edge"}) {
            metal::ComputeDispatch d;
            d.pipelineName=name;
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            try {
                gpu.preparePipelines(std::span(&d,1));
            } catch (const std::exception &error) {
                if (std::string_view(error.what()).find("unknown Metal function")==std::string_view::npos) throw;
            }
        }
        std::cerr<<"MEASURED startup attention and step pipelines "<<attention.size()<<"\n";
    }
    const uint32_t ssdReaders=16;
    std::cerr<<"MEASURED ssd readers "<<ssdReaders<<"\n";
    auto readers=std::make_shared<model::SsdReaders>(ssdReaders);
    // The store starts with its first chunk. What it may grow to and what it keeps follow once the rest of the engine is
    // in memory (boundExperts).
    auto plan=prefetch::StorePlan::make(m,limit,device.maxBufferLengthBytes);
    // The ENGC key is (routed layer - 1, expert). Validate every position,
    // including holes, before handing the flat size table to the pool.
    std::map<uint32_t,size_t> classes;
    size_t index=0;
    for (const auto &[layer,l]:m.experts) {
        if (index!=size_t(layer-1)*m.descriptor.experts || l.records.size()!=m.descriptor.experts)
            throw std::invalid_argument("nonrectangular routed directory");
        for (const auto &r:l.records) {
            auto size=plan.sizes.at(index++);
            if (size!=prefetch::Record{{},r.offset,r.size}.slotBytes())
                throw std::logic_error("slot and expert disagree");
            ++classes[size];
        }
    }
    if (index!=plan.sizes.size()) throw std::logic_error("unexpected extra slot");
    std::cerr<<"MEASURED installation "<<m.name<<" bytes "<<m.bytes<<" slots "<<index
             <<" sizes "<<classes.size()<<" least "<<plan.leastBytes<<" all "<<plan.allBytes<<"\n";
    for (auto [size,count]:classes) std::cerr<<"MEASURED slot "<<size<<" count "<<count<<"\n";
    if (!options.retain) plan.bound(plan.leastBytes,plan.leastBytes);
    prefetch::ExpertStore store(gpu,*readers,m,plan,options.retain);
    // Runtime::forward requests all logits only for decode. A prefill
    // calls collapse once per lane with one row. Retain general callers'
    // full-tile default, including all-row validation tools.
    // A decode pass holds at most lanes x the drafter's rows (the sure
    // row and DFly2's proposals); narrowLate stays as the narrow kernel's
    // row tile, not a cap. targetVerifyRows stays only because the protocol
    // announces simulation blocks of that many tokens (maxSimulationTokens).
    const uint32_t laneRows=std::max<uint32_t>(m.descriptor.draftBlock,1);
    const uint32_t passRows=std::max<uint32_t>({policy.narrowLate,options.lanes*laneRows,Limits::targetVerifyRows});
    w::Products products(gpu,m,tile,passRows);
    const auto beforeWeights=gpu.memoryStats().allocatedBytes;
    w::Weights weights(gpu,m,products,tile,options.context);
    auto nonexpert=gpu.memoryStats().allocatedBytes-beforeWeights;
    w::Target target(gpu,weights,products,store,options.root,tile);
    const auto targetScratch=gpu.memoryStats().allocatedBytes-beforeWeights-nonexpert;
    // kernel selection measured on this device (HY4_KERNEL_SELECT=measured, the default) for 1..the most
    // rows a decode pass holds, reused from the saved table when its key matches (HY4_KERNEL_RECALIBRATE=1
    // measures again). Its buffers are released before the memory report.
    {
        auto &table=metal::KernelTable::instance();
        if (table.measuredMode()) {
            const auto started=std::chrono::steady_clock::now();
            const auto key=kernelTableKey(options,device,passRows);
            std::string path;
            if (const char *p=std::getenv("HY4_KERNEL_TABLE"); p && *p) path=p;
            else if (const char *home=std::getenv("HOME"); home && *home) {
                std::error_code ignored;
                fs::create_directories(fs::path(home)/"Library/Caches/hy4",ignored);
                char name[32];
                std::snprintf(name,sizeof name,"ktable-%016llx.txt",(unsigned long long)std::hash<std::string>{}(key));
                path=(fs::path(home)/"Library/Caches/hy4"/name).string();
            }
            const char *again=std::getenv("HY4_KERNEL_RECALIBRATE");
            const bool reuse=!(again && std::string_view(again)=="1") && !path.empty() && table.load(path,key);
            if (reuse) {
                table.activate();
                std::cerr<<"MEASURED kernel table loaded "<<path<<" units "<<table.units()<<" departures "
                         <<table.departures()<<" digest "<<table.digest()<<" seconds "
                         <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"\n";
            } else {
                const bool experts=options.retain;
                const auto memoryBefore=gpu.memoryStats();
                const auto c=target.calibrateKernels(passRows,experts);
                const auto memoryAfter=gpu.memoryStats();
                const bool saved=!path.empty() && table.save(path,key);
                // where the calibration's time went, and what it held beyond the planned buffers (the
                // device-wide peak covers the pipelines of the variants it tried).
                std::cerr<<"MEASURED kernel calibration split trunk_s "<<c.familySeconds[0]<<" router_s "<<c.familySeconds[1]
                         <<" kvb_s "<<c.familySeconds[2]<<" expert_s "<<c.familySeconds[3]<<" rows_1_16_s "<<c.lowRowSeconds
                         <<" rows_17_up_s "<<c.highRowSeconds<<" extra_bytes "<<c.extraBytes
                         <<" allocated_before "<<memoryBefore.allocatedBytes<<" allocated_after "<<memoryAfter.allocatedBytes
                         <<" device_before "<<memoryBefore.deviceCurrentAllocatedBytes
                         <<" device_after "<<memoryAfter.deviceCurrentAllocatedBytes
                         <<" device_peak "<<memoryAfter.devicePeakAllocatedBytes<<"\n";
                std::cerr<<"MEASURED kernel calibration rows "<<passRows<<" seconds "<<c.seconds
                         <<" warm_seconds "<<c.warmSeconds<<" expert_load_seconds "<<c.expertLoadSeconds
                         <<" units "<<c.units<<" decisions "<<c.decisions<<" changed "<<c.changed
                         <<" submits "<<c.submits<<" timings "<<c.timings<<" departures "<<table.departures()
                         <<" digest "<<table.digest()<<" saved "<<(saved?path:std::string("no"))<<"\n";
            }
            {
                const auto began=std::chrono::steady_clock::now();
                const auto plans=prepareWeightPipelines().second;
                std::cerr<<"MEASURED startup weight pipelines with the kernel table "<<plans<<" seconds "
                         <<std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count()<<"\n";
            }
        } else std::cerr<<"MEASURED kernel selection compiled (seed row)\n";
    }
    // Target has packed the index pooling parameters into its own GPU
    // buffer. These four startup sources have no subsequent reader.
    {
        const auto before=gpu.memoryStats().allocatedBytes;
        for (auto &layer:weights.layers) if (auto &index=layer.attention.indexer) {
            index->keyValue={}; index->keyGate={}; index->positions={}; index->keyNorm={};
        }
        const auto saved=before-gpu.memoryStats().allocatedBytes;
        nonexpert-=saved;
        std::cerr<<"MEASURED allocation index_sources_released "<<saved<<"\n";
    }
    auto layout=w::pagesFor(m);
    if (w::expertBias()>0) {
        char text[64];
        std::snprintf(text,sizeof text,"expert bias %.2f (lossy)",double(w::expertBias()));
        std::cerr<<"MEASURED "<<text<<"\n";
    }
    uint64_t lookupBytes=0,bank=0,fileBytes=0;
    for (auto &layer:weights.layers) if (layer.tokenHistory)
        lookupBytes+=layer.tokenHistory->lookup.capacity()*sizeof(int32_t);
    for (auto &pair:m.experts) {
        for (auto &r:pair.second.records) bank+=r.size;
        fileBytes+=pair.second.source->bytes();
    }
    const uint64_t hostHeld=target.tokenHistoryBytes()+(requested?lookupBytes:0);
    std::cerr<<"MEASURED capacity requested "<<requested<<" detected "<<detected<<" physical "<<physical
             <<" budget "<<limit
             <<" nonexpert "<<nonexpert<<" held "<<hostHeld<<"\n";
    MemoryGovernor governor(gpu,limit,EngineMemoryPolicy::hostAvailableReserveBytes(physical),
        EngineMemoryPolicy::hostSpareReserveBytes(physical),queryHostMemory,0,hostHeld);
    const auto claim=governor.ledger().open({.cls=ClaimClass::Floor});
    auto scope=std::make_unique<MemoryGovernor::Scope>(governor,claim);
    auto extent=layout.minimumExtentPages();
    auto count=uint32_t(limit/layout.bytesPerModelPage()/extent)*extent;
    kv::PageStorage pages(gpu,governor.allocationAdmission(),layout,count,extent);
    // Full pages leaving every window are coded into packed Slim ones by the GPU, between commands (PageStorage).
    struct PackCounters {uint64_t pages=0,commands=0; double gpuSeconds=0,wallSeconds=0;} packed;
    if (layout.packedSlim) {
        static constexpr size_t most=64;
        auto moves=gpu.allocateBuffer(most*2*sizeof(SplashKvPage),metal::BufferStorage::Shared,"kv-pack-moves");
        const Hy4PackParams params{extent,uint32_t(extent*layout.bytesPerLayerPage()),layout.regions(kv::PageForm::Slim),0};
        pages.setPacker([&gpu,&pages,&packed,moves,params](std::span<const kv::PageCopy> copies) {
            for (size_t at=0;at<copies.size();at+=most) {
                const auto part=copies.subspan(at,std::min(most,copies.size()-at));
                pages.writeMoves(part,moves);
                metal::CommandGraph graph;
                graph.add("hy4_kv_pack_mean",{moves},params,{2,uint32_t(part.size())*params.regions,1},{96,1,1});
                graph.add("hy4_kv_pack",{moves},params,{5,kv::kPageTokens,uint32_t(part.size())*params.regions},{64,1,1});
                const auto time=gpu.submitCommandAsync(graph.command()).wait();
                packed.pages+=part.size(); ++packed.commands;
                packed.gpuSeconds+=time.gpuSeconds; packed.wallSeconds+=time.wallSeconds;
            }
        });
        std::cerr<<"MEASURED packed slim pages: bytes full "<<layout.bytesPerModelPage()<<" slim "
                 <<layout.bytesPerModelPage(kv::PageForm::Slim)<<"\n";
    }
    KvPool pool(pages,Limits::runwayPages(extent,options.lanes));
    // Splash's memory plan (engine::planStreamedMemory): the KV of one request of --max-context tokens has its room, and the
    // experts take the rest. Where all of them fit, they stay. Otherwise the store gives chunks back to KV down to 85% of
    // its size, and grows again as memory allows. A size of --expert-memory is the store's, exactly.
    // promptPages: those of a prompt command's rows.
    struct ExpertRoom {uint64_t cap,floor,rest;};
    const auto planExperts=[&](uint32_t promptPages) {
        const auto held=gpu.refreshMemoryStats();
        const uint64_t least=store.state().currentBytes;
        // Neither experts nor KV: it stays while the engine runs.
        const uint64_t rest=std::max(held.allocatedBytes,held.deviceCurrentAllocatedBytes)+hostHeld-least-
                            pages.actualAllocatedBytes();
        StreamedMemoryInputs in;
        in.hardBudgetBytes=limit;
        // An extent more for KV than Splash counts: beside its window a lane keeps the first pages of its prompt Full, and
        // the last command's until the next one packs them. And two Slim ones: where several conversations open at once,
        // packing fills those before a Full extent is empty, and without room for them the store gives up a whole chunk.
        in.fixedBytes=rest+uint64_t(extent)*(layout.bytesPerModelPage()+
                                             (layout.packedSlim?2*layout.bytesPerModelPage(kv::PageForm::Slim):0));
        in.kvLayout=layout;
        in.windowTokens=in.requestedContextTokens=options.context;
        in.experts={plan.allBytes,least,{options.expert?StreamedSetting::Mode::Size:StreamedSetting::Mode::Auto,options.expert}};
        in.groupPages=promptPages;
        in.lanes=options.lanes;
        const auto result=planStreamedMemory(in);
        if (!result.plan) throw std::runtime_error(result.error);
        const auto &planned=*result.plan;
        const uint64_t cap=planned.expertBytes?planned.expertBytes:plan.allBytes;
        const uint64_t floor=!planned.expertBytes?cap:planned.expertFloorBytes?planned.expertFloorBytes:
                             uint64_t(planned.expertFloorShare*double(cap));
        return ExpertRoom{cap,floor,rest};
    };
    // Where not all experts fit, several chunks of a prompt go through a few layers together, so that each expert is read once for all of them.
    const uint64_t room=planExperts(0).cap;
    const bool turns=options.retain && prefetch::cachePolicy()==prefetch::CachePolicy::Cost && room<plan.allBytes;
    const uint32_t blocks=turns ? promptBlocks(room,plan.allBytes) : 1,groupLayers=promptLayers(plan,m.descriptor.experts,room);
    const uint32_t promptPages=blocks>1 ? blocks*Limits::prefillTokenBudget/kv::kPageTokens : 0;
    target.group(blocks);
    std::cerr<<"MEASURED prompt chunks together "<<blocks<<" layers "<<groupLayers<<" bytes "<<target.groupBytes(blocks)<<" experts in turn "<<turns<<"\n";
    std::shared_ptr<model::DiskBudget> budget;
    std::unique_ptr<CacheDirectory> directory;
    std::shared_ptr<model::SlotFile> kvFile,states;
    std::unique_ptr<KvPageTier> tier;
    auto remote=std::getenv("HY4_REMOTE_SOCKET");
    if (remote && *remote && (!options.persistent || !std::getenv("HY4_REMOTE_STAGING")))
        throw std::invalid_argument("remote tier needs a persistent cache and a staging directory");
    auto volume=fs::space(fs::temp_directory_path());
    auto floor=std::min<uint64_t>(volume.capacity/20,10*kGiB);
    auto available=volume.available-std::min<uint64_t>(floor,volume.available);
    auto quota=options.disk==UINT64_MAX ? std::min<uint64_t>(available/4,32*kGiB) :
                                         std::min<uint64_t>(available,options.disk);
    using File=model::SlotFile;
    if (quota<File::slotBytesFor(kv::SlotFormat(layout).payloadBytes())+File::slotBytesFor(sizeof(uint32_t))) quota=0;
    if (quota) {
        kv::SlotFormat format(layout);
        budget=std::make_shared<model::DiskBudget>(quota);
        if (options.writes) budget->setWriteBudget(options.writes);
        model::SlotFile::Options opt{.segments=format.segments(),.deferWrites=readers->criticalBusyProbe()};
        auto kvBytes=File::slotBytesFor(format.payloadBytes());
        auto stateBytes=File::slotBytesFor(sizeof(uint32_t));
        if (options.persistent) {
            auto ns=cacheNamespace(options,layout,policy,tile);
            auto root=options.cacheRoot.empty()?options.root.parent_path()/"prefix-cache":options.cacheRoot;
            directory=CacheDirectory::open(root,ns,std::chrono::milliseconds(0));
            if (!directory) throw std::runtime_error("Hy4 cache directory already in use");
            auto raw=std::as_bytes(std::span(ns));
            std::vector<std::byte> tag(raw.begin(),raw.end());
            kvFile=std::make_shared<File>(kvBytes,budget,
                File::Persistence{directory->kvSlots(),directory->kvRecords(),tag,kvSlotLabelBytes(true)},opt);
            states=std::make_shared<File>(stateBytes,budget,
                File::Persistence{directory->stateSlots(),directory->stateRecords(),tag,sizeof(StateLabel)});
        } else {
            kvFile=std::make_shared<File>(kvBytes,budget,opt);
            states=std::make_shared<File>(stateBytes,budget);
        }
        tier=std::make_unique<KvPageTier>(pages,format,kvFile,readers);
    }
    const uint32_t headPages=layout.packedSlim ? 4u : 0u;
    Cache cache(pool,tier.get(),budget,std::nullopt,
        CacheWindowPolicy{layout.windowPages(),layout.slimmable(),kvWindowFloorPages(layout,promptPages)+headPages,headPages,
                          layout.packedSlim});
    if (directory) {
        std::vector<PersistedKv> blocks;
        std::vector<PersistedState> points;
        for (auto &record:kvFile->records())
            blocks.push_back({record.label,[&tier,record]{return tier->adopt(record);}});
        for (auto &record:states->records())
            points.push_back({record.label,[states,record](uint32_t n){return w::Boundary::adopt(states,n,record);}});
        auto adopted=cache.adopt(std::move(blocks),std::move(points));
        kvFile->finishAdoption(); states->finishAdoption();
        std::cerr<<"MEASURED restored blocks states "<<adopted.blocks<<" "<<adopted.states<<"\n";
    }
    const auto control=std::getenv("HY4_DRAFT");
    bool draft=control?std::string_view(control)=="1":options.verifyAll;
    w::Runtime model(gpu,weights,target,store,pages,{options.lanes,eos,nullptr,draft,options.verifyAll,states,tile,blocks,groupLayers,turns});
    // The first window trim needs somewhere to write its packed pages: that extent is there before the experts take theirs.
    if (layout.packedSlim) static_cast<void>(pool.fillRunway(kv::PageForm::Slim));
    auto boundExperts=[&] {
        const auto [cap,floor,rest]=planExperts(promptPages);
        store.bound(cap,floor);
        // As at a restore, only critical pressure keeps the store from its floor.
        const auto taking=governor.ledger().open({.cls=ClaimClass::Floor});
        {
            const MemoryGovernor::Scope scope(governor,taking);
            while (store.state().currentBytes<store.state().floorBytes && store.grow(governor.allocationAdmission())) {}
        }
        governor.ledger().close(taking);
        const auto state=store.state();
        std::cerr<<"MEASURED expert plan cap "<<state.capBytes<<" floor "<<state.floorBytes<<" of "<<plan.allBytes
                 <<" rest "<<rest<<" kv_room "<<limit-rest-state.capBytes<<"\n";
    };
    auto growAndReport=[&](double now) {
        const auto pressure=querySystemMemoryPressure().value_or(MemoryPressure::Normal);
        if (options.retain) boundExperts();
        governor.growToTargets(now,pressure);
        const auto used=gpu.refreshMemoryStats();
        const uint64_t storage=store.state().currentBytes;
        const auto kvBytes=pages.actualAllocatedBytes();
        const uint64_t named=nonexpert+targetScratch+storage+kvBytes;
        if (named>used.allocatedBytes || !bank || !fileBytes) throw std::logic_error("invalid memory ledger");
        const uint64_t driver=std::max(used.deviceCurrentAllocatedBytes,used.allocatedBytes)-used.allocatedBytes;
        const auto charged=used.allocatedBytes+driver+hostHeld;
        const auto kvPages=(uint64_t(options.context)+kv::kPageTokens-1)/kv::kPageTokens;
        const auto laneBytes=((kvPages+extent-1)/extent)*extent*layout.bytesPerModelPage();
        std::cerr<<"MEASURED memory requested "<<requested<<" limit "<<limit
                 <<" weights_including_draft "<<nonexpert<<" scratch "<<targetScratch
                 <<" context "<<options.context<<" kv_one_lane "<<laneBytes<<" kv "<<kvBytes
                 <<" other_metal "<<used.allocatedBytes-named<<" driver "<<driver
                 <<" token_history "<<target.tokenHistoryBytes()
                 <<" lookup_charged "<<(requested?lookupBytes:0)<<" host "<<hostHeld
                 <<" store "<<storage<<" bank "<<bank<<" share_ppm "<<1000000*storage/bank
                 <<" expert_files "<<fileBytes<<" file_share_ppm "<<1000000*storage/fileBytes
                 <<" charged "<<charged<<" slack "<<(charged<limit?limit-charged:0)<<"\n";
        if (requested && charged>requested) throw std::runtime_error("whole engine exceeds memory limit");
    };

    governor.ledger().addPool(store);
    // the TokenHistory read-ahead goes to a start before any store chunk (a rebuild-only unit).
    if (auto *history=target.tokenHistoryPool()) {
        target.onTokenHistoryHeld([&governor](int64_t bytes){governor.changeHostHeld(bytes);});
        governor.ledger().addPool(*history);
    }
    NativeLoopConfig loop;
    loop.engine.maxContext=options.context;
    std::cerr<<"MEASURED replay alignment "<<loop.engine.replayAlignment<<" tail "<<loop.engine.replayTailAlignment<<"\n";
    loop.engine.vocabularySize=m.descriptor.vocabulary;
    loop.engine.decodeShare=options.share;
    loop.engine.maxImagePatches=0;
    connectToGovernor(loop.engine,governor);
    loop.engine.weights=WeightResidencyConfig{&store,governor.allocationAdmission(),1000*options.idle};
#ifdef HY4_BACKEND_BENCHMARK
    scope.reset();
    governor.ledger().close(claim);
    if (directory) throw std::invalid_argument("benchmark uses transient caches");
    std::cerr<<"MEASURED budget "<<limit<<" disk "<<quota<<"\n";
    // From here every pipeline created is one a pass waited for: logged "late pipeline: NAME" and counted.
    gpu.beginServing();
    int status=splash::benchmark::run(loop.engine,cache,model,store,gpu,m,growAndReport);
    std::cerr<<"MEASURED late pipelines "<<gpu.pipelinesCreatedWhileServing()<<"\n";
    const auto memory=gpu.refreshMemoryStats();
    const auto charged=std::max(memory.allocatedBytes,memory.deviceCurrentAllocatedBytes)+hostHeld;
    const auto experts=store.state().currentBytes;
    const auto kvBytes=pages.actualAllocatedBytes();
    const auto named=nonexpert+experts+kvBytes;
    if (named>charged) throw std::logic_error("memory accounting overlap");
    std::cerr<<"MEASURED consumers charged "<<charged<<" store "<<experts<<" kv "<<kvBytes
             <<" other "<<charged-named<<" metal "<<memory.allocatedBytes
             <<" device "<<memory.deviceCurrentAllocatedBytes<<"\n";
    return status;
#else
    protocol::ProtocolLimits limits;
    limits.maxPromptTokens=limits.maxLogicalOutputTokens=options.context;
    limits.maxSimulationTokens=Limits::targetVerifyRows;
    limits.maxMaskWords=((m.descriptor.vocabulary+31)/32)*(1+limits.maxSimulationTokens);
    NativeRuntime runtime(loop,cache,model,transport.outputSink(),limits);
    scope.reset();
    governor.ledger().close(claim);
    growAndReport(runtime.monotonicMilliseconds());
    runtime.serveStatus([&]{
        auto bytes=store.completed(),decode=store.decodeBytes();
        auto info=runtime.statusSnapshot();
        auto residency=runtime.weightsSnapshot();
        rusage_info_v4 usage{};
        bool metered=proc_pid_rusage(getpid(),RUSAGE_INFO_V4,reinterpret_cast<rusage_info_t *>(&usage))==0;
        // The HTTP server discards a status without its schema version. Ready as Splash's runtimeStatusJson: a healthy
        // GPU, no critical host pressure and the Metal bytes within the budget.
        const uint64_t allocated=gpu.memoryStats().allocatedBytes;
        const bool ready=gpu.healthy() && governor.snapshot().pressure!=MemoryPressure::Critical && allocated<=limit;
        std::ostringstream out;
        out<<std::boolalpha<<"{\"schema_version\":"<<protocol::kStatusSchemaVersion<<",\"ready\":"<<ready
           <<",\"maximum_context_tokens\":"<<info.maximumContextTokens
           <<",\"model\":\""<<m.name<<"\",\"allocated_bytes\":"<<allocated
           <<",\"process_disk_read\":"<<(metered?std::to_string(usage.ri_diskio_bytesread):"null")
           <<",\"expert_bytes\":"<<store.state().currentBytes<<",\"expert_floor_bytes\":"<<store.state().floorBytes
           <<",\"expert_cap_bytes\":"<<store.state().capBytes<<",\"disk_quota\":"<<quota
           <<",\"expert_demand\":"<<bytes.demand<<",\"expert_hit\":"<<bytes.hit
           <<",\"expert_read\":"<<bytes.read<<",\"decode_demand\":"<<decode.demand
           <<",\"decode_hit\":"<<decode.hit<<",\"decode_read\":"<<decode.read
           <<",\"decode_ready\":"<<decode.ready<<",\"decode_speculative\":"<<decode.speculative
           <<",\"decode_experts\":"<<decode.experts<<",\"decode_experts_in_memory\":"<<decode.inMemory
           <<",\"decode_wait_ms\":"<<1000*decode.waitSeconds<<",\"decode_tokens\":"<<store.decodeTokens()
           <<",\"expert_retries\":"<<bytes.retries
           <<",\"expert_speculative\":"<<bytes.speculative<<",\"expert_used\":"<<bytes.used
           <<",\"expert_ready\":"<<bytes.ready
           // Logging only: KV pages by form, to see whether pages behind the window are trimmed
           // to Slim before the expert store shrinks.
           <<",\"kv_bytes\":"<<pool.allocatedBytes()<<",\"kv_extent_pages\":"<<pool.extentPages()
           <<",\"kv_full_extents\":"<<pool.allocatedExtents(kv::PageForm::Full)
           <<",\"kv_slim_extents\":"<<pool.allocatedExtents(kv::PageForm::Slim)
           <<",\"kv_full_active\":"<<uint64_t(pool.allocatedExtents(kv::PageForm::Full))*pool.extentPages()-pool.reusablePages(kv::PageForm::Full)
           <<",\"kv_slim_active\":"<<uint64_t(pool.allocatedExtents(kv::PageForm::Slim))*pool.extentPages()-pool.reusablePages(kv::PageForm::Slim)
           <<",\"kv_pack_pages\":"<<packed.pages<<",\"kv_pack_commands\":"<<packed.commands
           <<",\"kv_pack_gpu_ms\":"<<packed.gpuSeconds*1e3<<",\"kv_pack_wall_ms\":"<<packed.wallSeconds*1e3
           <<",\"max_context_tokens\":"<<info.maximumContextTokens
           <<",\"submitted\":"<<info.submitted<<",\"completed\":"<<info.completed
           <<",\"active\":"<<info.activeRequests.size()<<",\"failed\":"<<info.failed
           <<",\"cache_hits\":"<<info.cacheHits<<",\"cold_misses\":"<<info.coldMisses
           <<",\"reused_tokens\":"<<info.reusedTokens<<",\"deduplicated_kv_tokens\":"<<info.deduplicatedKvTokens
           <<",\"state_captures\":"<<info.stateCaptures<<",\"disk_state_publications\":"<<info.diskStatePublications
           <<",\"weights\":{\"released\":"<<residency.released<<",\"restoring\":"<<residency.restoring
           <<",\"restores\":"<<residency.restores<<",\"restore_failures\":"<<residency.restoreFailures<<"}}";
        return out.str();
    });
    std::cerr<<"MEASURED family limit allocated experts disk "<<device.appleGpuFamily<<" "<<limit<<" "
             <<gpu.memoryStats().allocatedBytes<<" "<<store.state().currentBytes<<" "<<quota<<"\n";
    if (directory) directory->beginServing();
    gpu.beginServing();  // a pipeline created from here on is logged "late pipeline: NAME" and counted in status
    // The expert store's empty places are filled while no request is there (ExpertStore::fill).
    const auto wake=transport.controlNotifier();
    transport.setControlHandler([&] {
        if (runtime.idle()) store.fill(wake);
        return true;
    });
    wake();
    runtime.announceReady({options.lanes,options.context,false,m.descriptor.vocabulary,{eos},limits.maxSimulationTokens+1});
    auto status=transport.run(runtime);
    std::cerr<<"MEASURED late pipelines "<<gpu.pipelinesCreatedWhileServing()<<"\n";  // serving total, as the benchmark path
    if (directory && runtime.engineHealthy()) {
        if (!transport.runFlush(runtime,std::chrono::seconds(10)))
            std::cerr<<"persistent flush incomplete\n";
        auto end=AwakeClock::now()+std::chrono::seconds(10);
        cache.closePersistentTier(end);
        kvFile->seal(end); states->seal(end);
        auto kvSync=kvFile->synchronize({}),stateSync=states->synchronize({});
        if (!kvSync->wait() || !stateSync->wait()) throw std::runtime_error("cache synchronization");
        directory->endProbation();
        directory->close();
    } else if (directory) directory->engineFailed();
    auto c=store.counters();
    std::cerr<<"MEASURED demand hit read "<<c.demand<<" "<<c.hit<<" "<<c.read<<"\n";
    if (!runtime.engineHealthy()) std::cerr<<runtime.engineFailure()<<"\n";
    return int(status);
#endif
}
}
int main(int argc,char **argv) {
    std::signal(SIGPIPE,SIG_IGN);
    @autoreleasepool {
        try { return serve(Options(argc,argv)); }
        catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
    }
}
