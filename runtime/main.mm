// Derived from Splash (Apache-2.0): runtime/main.mm at upstream commit d40c250f. Modified for the Hy4 F4s engine.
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

namespace {
using namespace splash;
using namespace splash::engine;
using Limits=model::ExecutionLimits;
namespace fs=std::filesystem;
namespace w=splash::hy4;
struct Options {
    fs::path root,cacheRoot;
    bool persistent=false;
    uint32_t context=65536,lanes=Limits::defaultLanes;
    uint64_t limit=0,expert=0,disk=UINT64_MAX,writes=0;
    double share=0.5,idle=600; // --decode-share: Splash's default (user 12-21: back to the fork's 0.5; the flag stays)
    bool retain=true,verifyAll=false,integer=false;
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
            else if (flag=="--activations") integer=value=="int8";
            else if (flag=="--idle-release") idle=value=="off"?INFINITY:std::stod(value);
            else if (flag=="--relaunch-context") context=std::stoul(value);
            // Lossy, off by default: the flag sets HY4_EXPERT_BIAS before anything reads it.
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
                    "/max"+(std::getenv("HY4_CALIB_MAX_ROWS")?std::string(std::getenv("HY4_CALIB_MAX_ROWS")):std::string("all"))+
                    "/v1"+(std::getenv("HY4_CALIB_EXPERTS") && std::string_view(std::getenv("HY4_CALIB_EXPERTS"))=="0"?"-noexperts":"");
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
    std::string version=(w::fullPrecision()?"f4s-mla-f32-v3/":"f4s-mla-bf16-v3/")+std::to_string(layout.bytesPerModelPage());
    version+=(policy.integerPrefill?"/int8/":"/float/")+std::to_string(tile);
    if (w::p1Arithmetic()) version+="/p1i-c/"+std::to_string(w::mixThreads());
    if (w::projectionMode()=="matrix") version+="/mla64";
    if (w::projectionMode()=="core") version+="/mla64-range";
    if (policy.matrixRouter) version+="/p1i-wide-v1";
    if (policy.projection.matrixEdge)
        version+="/edges-"+std::to_string(policy.projection.matrixEdge)+"-"+
                 std::to_string(policy.projection.linearEdge);
    if (policy.directKV) version+="/kvb-direct";
    if (policy.verifyMatrix) version+="/matrix-eight";
    if (policy.splitAttentionRows==16) version+="/tc16";
    version+="/strip-tail-v2/"+std::to_string(policy.stripRows);
    if (policy.fixedStripSplits)
        version+="/strip-reductions-and-tails";
    version+=w::affineKv()?"/kv8":"/kv16";
    if (w::kvInt8()) version+="/pages-int8-lr";  // one scale for the latent, one for the rope key
    if (w::kvPack4()) version+="/slim-pack4m";
    if (w::kvQdq()) version+="/pages-bf16-qdq";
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
#ifndef HY4_PROBE
    if (!w::p1Arithmetic() || w::mixThreads()!=1024 || (w::projectionMode()!="0" && w::projectionMode()!="ref"))
        throw std::invalid_argument("the Hy4 server requires P1i arithmetic with the original stream reduction");
#endif
    auto m=format::Manifest::load(options.root);
    if (m.name!=w::Descriptor::weight)
        throw std::invalid_argument("expected the F4s manifest");
    auto config=options.root/"tokenizer/config.json";
    NSData *json=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:config.c_str()]];
    NSDictionary *text=json?[NSJSONSerialization JSONObjectWithData:json options:0 error:nil][@"text_config"]:nil;
    if (!text || [text[@"vocab_size"] unsignedIntValue]!=m.descriptor.vocabulary ||
        [text[@"max_position_embeddings"] unsignedIntValue]<options.context || !text[@"eos_token_id"])
        throw std::runtime_error("missing or inconsistent Hy4 tokenizer configuration");
    uint32_t eos=[text[@"eos_token_id"] unsignedIntValue];
    metal::MetalBackend gpu;
    auto &device=gpu.capabilities();
    auto policy=metal::WeightPolicy::select(device,options.integer);
    auto tile=w::tileCapacity(policy);
    std::cerr<<"MEASURED resolved tile strip fixed "<<tile<<" "<<policy.stripRows
             <<" "<<policy.fixedStripSplits<<"\n";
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
    // Leave room for the OS and compiler below the shared Mac's external wired watchdog.
    if (const char *safe=std::getenv("HY4_SHARED_METAL_LIMIT"))
        limit=std::min<uint64_t>(limit,std::stoull(safe));
    std::vector<metal::ExpertProgram> programs;
    for (auto &[i,l]:m.experts) programs.push_back({i,l.hidden,l.definitions()});
    gpu.installWeightPrograms(programs,policy.integerPrefill);
    auto warm=std::getenv("HY4_WARMUP");
    if (!warm || std::string_view(warm)!="0") {
        auto direct=std::getenv("HY4_DIRECT_BF16");
        auto [classes,plans]=ops::ExecutionPlans{policy,m,tile}.prepare(gpu,direct && std::string_view(direct)=="1");
        std::cerr<<"MEASURED startup row classes and weight pipelines "<<classes<<" "<<plans<<"\n";
        // Attention pipelines the KV format's default kernels select (decode, verify blocks, drafter, short
        // history, prefill tile): created here, not by the first pass that needs them (a fresh engine's first
        // verify passes otherwise paid 0.7-1.8 s of compilation; THROUGHPUT3_A4.md).
        std::vector<metal::ComputeDispatch> attention;
        const std::string q=w::kvSuffix(), l=w::kvInt8()?"l":"";
        for (std::string name:{"hy4_mla_attend_tc"+q+l,std::string(w::kvInt8()?"hy4_mla_attend_tcw_q8l":"hy4_mla_attend_tcw"),
                               "hy4_mla_w1"+q+l,"hy4_mla_draft"+q+l,std::string("hy4_mla_merge"),
                               std::string(w::kvInt8()?"hy4_kv_int8":"hy4_kv_affine"),
                               "p1_short"+q,"p1_short16"+q,"p1_short8"+q,"p1_range"+q}) {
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
        for (const char *name:{"f4s_scatter","hy4_add","hy4_best_blocks","hy4_best_finish","hy4_dfly_rows",
                               "hy4_gated_add","hy4_hyper_post","hy4_index_pending","hy4_index_pool",
                               "hy4_index_score","hy4_index_score_prefill","hy4_index_select","hy4_linear_bf16w_f32_bf16",
                               "hy4_linear_dec8_bf16w_f32_f32","hy4_rope","hy4_route","hy4_swiglu","p1_absorb",
                               "p1_absorb64","p1_absorb_edge","p1_absorb_r4","p1_absorb_r6","p1_absorb_r8","p1_collapse","p1_embed_column",
                               "p1_embed_row","p1_embed_select","p1_expand","p1_expand64","p1_expand_edge","p1_expand_r2",
                               "p1_expand_r4","p1_index_heads","p1_index_key","p1_index_query1","p1_index_query2",
                               "p1_index_query3","p1_index_query4","p1_index_query5","p1_index_query7",
                               "p1_index_step_1","p1_index_step_2","p1_index_step_3","p1_index_step_4",
                               "p1_index_step_5","p1_index_step_6","p1_index_step_7","p1_index_step_8","p1_linear","p1_linear64","p1_linear_edge",
                               "p1_mix","p1_qk_ready","p1_residual","p1_rms_bf16_bf16","p1_rms_bf16_f32",
                               "p1_rms_f32_f32","p1_streams","p1_tokenHistory","state_copy"}) {
            metal::ComputeDispatch d;
            d.pipelineName=name;
            d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
            attention.push_back(std::move(d));
        }
        // LANE: the lane-batched kernels (HY4_LANE_BATCH, hy4/Target.cpp), only when they can run.
        if (const char *e=std::getenv("HY4_LANE_BATCH"); !e || !*e || std::string_view(e)!="0")
            for (const char *name:{"hy4_kv_int8_lanes","hy4_mla_attend_tc_q8l_lanes","hy4_mla_attend_tcw_q8l_lanes",
                                   "hy4_mla_w1_q8l_lanes","hy4_index_pool_lanes","hy4_index_pending_lanes",
                                   "hy4_index_select_lanes","p1_index_step_1_lanes","p1_index_step_2_lanes",
                                   "p1_index_step_3_lanes","p1_index_step_4_lanes","p1_index_step_5_lanes",
                                   "p1_index_step_6_lanes","p1_index_step_7_lanes","p1_index_step_8_lanes"}) {
                metal::ComputeDispatch d;
                // the table form's names (HY4_LANE_TABLE=1, *_lt) where it has one.
                d.pipelineName=w::laneTableOn() && std::string_view(name)!="hy4_index_select_lanes"
                                   ? std::string(name)+"_lt" : std::string(name);
                d.threadgroups={1,1,1}; d.threadsPerThreadgroup={32,1,1};
                attention.push_back(std::move(d));
            }
        if (w::kvPack4())
            for (std::string name:{std::string("hy4_kv_basis"),std::string("hy4_kv_basis_f32"),std::string("hy4_kv_pack"),std::string("hy4_kv_pack_mean"),std::string("hy4_kv_unpack"),
                                   std::string("hy4_kv_need"),std::string("hy4_kv_gather"),std::string("hy4_mla_attend_tc_q8lg"),
                                   std::string("hy4_mla_attend_tc_q8lp"),
                                   std::string(w::laneTableOn()?"hy4_mla_attend_tc_q8lp_lanes_lt":"hy4_mla_attend_tc_q8lp_lanes")}) {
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
        if (auto e=std::getenv("HY4_ATTENTION_WARMUP"); !e || std::string_view(e)!="0") {
            gpu.preparePipelines(attention);
            // Kernels only some trees build (R12's batched absorb / edge projection past 8 rows): warmed where present.
            // They were the only late pipelines of wide concurrent passes.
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
        }
        std::cerr<<"MEASURED startup attention and step pipelines "<<attention.size()<<"\n";
    }
    // Measurement switch: HY4_SSD_READERS sets the SSD reader threads (16 as before; the fork's
    // kSsdReaders is 32) for the 16 / 32 comparison; nothing else changes.
    const uint32_t ssdReaders=[]{const char *v=std::getenv("HY4_SSD_READERS");
        const auto n=v && *v ? uint32_t(std::strtoul(v,nullptr,10)) : 16u; return std::clamp(n,1u,64u);}();
    std::cerr<<"MEASURED ssd readers "<<ssdReaders<<"\n";
    auto readers=std::make_shared<model::SsdReaders>(ssdReaders);
    if (auto mode=std::getenv("HY4_CACHE_POLICY"); mode && std::string_view(mode)=="fixed") {
        if (!options.expert || options.expert>limit/2)
            throw std::invalid_argument("fixed pool diagnostic requires --expert-memory within half the Metal budget");
    }
    const auto overridePlaces=std::getenv("HY4_STAGING_PLACES");
    const auto automaticPlaces=std::max<uint64_t>(2,128*physical/detected);
    uint64_t places=overridePlaces?std::stoull(overridePlaces):automaticPlaces;
    if (places<2 || places>m.descriptor.experts)
        throw std::invalid_argument("staging places outside expert range");
    if (requested) places=std::min(places,automaticPlaces);
    auto plan=prefetch::StorePlan::make(m,options.expert?std::min(options.expert,limit):limit,
                                         device.maxBufferLengthBytes,places);
    // The ENGC key is (routed layer - 1, expert). Validate every position,
    // including holes, before handing the flat size table to the pool.
    std::map<uint32_t,size_t> classes;
    size_t index=0;
    for (const auto &[layer,l]:m.experts) {
        if (index!=size_t(layer-1)*m.descriptor.experts || l.records.size()!=m.descriptor.experts)
            throw std::invalid_argument("nonrectangular routed directory");
        for (const auto &r:l.records) {
            auto size=plan.sizes.at(index++);
            if (size!=prefetch::Record{0,{},r.offset,r.size}.slotBytes(plan.slotBlock))
                throw std::logic_error("slot and expert disagree");
            ++classes[size];
        }
    }
    if (index!=plan.sizes.size()) throw std::logic_error("unexpected extra slot");
    std::cerr<<"MEASURED installation "<<m.name<<" bytes "<<m.bytes<<" slots "<<index
             <<" sizes "<<classes.size()<<" floor "<<plan.floorBytes<<"\n";
    for (auto [size,count]:classes) std::cerr<<"MEASURED slot "<<size<<" count "<<count<<"\n";
    const uint64_t stagingBytes=places*(uint64_t(plan.largest)+32768);
    std::cerr<<"MEASURED host staging places bytes "<<places<<" "<<stagingBytes<<"\n";
    if (!options.retain) {
        plan.capBytes=plan.floorBytes;
        plan.chunks.resize(1);
    }
    prefetch::ExpertStore store(gpu,*readers,m,plan,prefetch::Config::environment(),options.retain);
    // Runtime::forward requests all logits only for decode. A prefill
    // calls collapse once per lane with one row. Retain general callers'
    // full-tile default, including all-row validation tools.
    // R11: a decode pass holds at most lanes x the drafter's rows (the sure
    // row and DFly2's proposals); narrowLate stays as the narrow kernel's
    // row tile, not a cap. targetVerifyRows stays only because the protocol
    // announces simulation blocks of that many tokens (maxSimulationTokens).
    const uint32_t laneRows=std::max<uint32_t>(m.descriptor.draftBlock,1);
    w::Products products(gpu,m,tile,policy.integerPrefill,
        requested?std::max<uint32_t>({policy.narrowLate,options.lanes*laneRows,Limits::targetVerifyRows,
                                     splash::hy4::decodePassRows(policy.narrowLate,options.lanes,laneRows)}):0);
    const auto beforeWeights=gpu.memoryStats().allocatedBytes;
    w::Weights weights(gpu,m,products,tile,options.context);
    auto nonexpert=gpu.memoryStats().allocatedBytes-beforeWeights;
#ifdef HY4_PROBE
    auto fixture=std::getenv("HY4_PROBE_DIR");
    w::Target target(gpu,weights,products,store,fixture?fixture:"build/probe",tile,true);
#else
    w::Target target(gpu,weights,products,store,options.root,tile);
#endif
    const auto targetScratch=gpu.memoryStats().allocatedBytes-beforeWeights-nonexpert;
    // kernel selection measured on this device (HY4_KERNEL_SELECT=measured, the default) for 1..the most
    // rows a decode pass holds, reused from the saved table when its key matches (HY4_KERNEL_RECALIBRATE=1
    // measures again). Its buffers are released before the memory report.
    {
        auto &table=metal::KernelTable::instance();
        const uint32_t passRows=std::max<uint32_t>({policy.narrowLate,options.lanes*laneRows,Limits::targetVerifyRows,
                                     splash::hy4::decodePassRows(policy.narrowLate,options.lanes,laneRows)});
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
                const char *e=std::getenv("HY4_CALIB_EXPERTS");
                const bool experts=!(e && std::string_view(e)=="0") && !std::getenv("HY4_PRIME") && options.retain;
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
        } else std::cerr<<"MEASURED kernel selection compiled (seed row)\n";
    }
    // Target has packed the index pooling parameters into its own GPU
    // buffer. These four startup sources have no subsequent reader.
    if (requested) {
        const auto before=gpu.memoryStats().allocatedBytes;
        for (auto &layer:weights.layers) if (auto &index=layer.attention.indexer) {
            index->keyValue={}; index->keyGate={}; index->positions={}; index->keyNorm={};
        }
        const auto saved=before-gpu.memoryStats().allocatedBytes;
        nonexpert-=saved;
        std::cerr<<"MEASURED allocation index_sources_released "<<saved<<"\n";
    }
    auto layout=w::pagesFor(m);
    const char *tailFlag=std::getenv("HY4_PROMPT_TAIL");
    // Limit host copies to the byte cost of one KV extent. Charge it
    // before choosing the expert and page split, even while still empty.
    const size_t tailBytes=(tailFlag && std::string_view(tailFlag)=="0") ? 0 :
        size_t(layout.minimumExtentPages())*layout.bytesPerModelPage();
    std::cerr<<"MEASURED prompt tail budget "<<tailBytes<<"\n";
    if (w::expertBias()>0) {
        char text[64];
        std::snprintf(text,sizeof text,"expert bias %.2f (lossy)",double(w::expertBias()));
        std::cerr<<"MEASURED "<<text<<"\n";
    }
    uint64_t lookupBytes=0,bank=0,fileBytes=0;
    std::vector<const void *> expertFiles;
    for (auto &layer:weights.layers) if (layer.tokenHistory)
        lookupBytes+=layer.tokenHistory->lookup.capacity()*sizeof(int32_t);
    for (auto &pair:m.experts) {
        for (auto &r:pair.second.records) bank+=r.size;
        for (const auto &src:pair.second.sources)
            if (src && std::find(expertFiles.begin(),expertFiles.end(),src.get())==expertFiles.end()) {
                fileBytes+=src->bytes();
                expertFiles.push_back(src.get());
            }
    }
    const uint64_t hostHeld=stagingBytes+target.tokenHistoryBytes()+tailBytes+(requested?lookupBytes:0);
    std::cerr<<"MEASURED capacity requested "<<requested<<" detected "<<detected<<" physical "<<physical
             <<" budget "<<limit<<" staging "<<stagingBytes<<" places "<<places
             <<" nonexpert "<<nonexpert<<" held "<<hostHeld<<"\n";
    MemoryGovernor governor(gpu,limit,EngineMemoryPolicy::hostAvailableReserveBytes(physical),
        EngineMemoryPolicy::hostSpareReserveBytes(physical),queryHostMemory,0,hostHeld);
    const auto claim=governor.ledger().open({.cls=ClaimClass::Floor});
    auto scope=std::make_unique<MemoryGovernor::Scope>(governor,claim);
    auto extent=layout.minimumExtentPages();
    auto count=uint32_t(limit/layout.bytesPerModelPage()/extent)*extent;
    // The numeric cache test can force real demotions without filling
    // the whole Mac with KV. Use the production runway as a lower bound.
    if (const auto *pages=std::getenv("HY4_TEST_KV_PAGES")) {
        auto cap=std::stoull(pages)/extent*extent;
        if (cap<Limits::runwayPages(extent,options.lanes) || cap>count)
            throw std::invalid_argument("invalid KV test page budget");
        count=static_cast<uint32_t>(cap);
        std::cerr<<"MEASURED limited KV pages "<<count<<" extent "<<extent
                 <<" bytes per page "<<layout.bytesPerModelPage()<<"\n";
    }
    kv::PageStorage pages(gpu,governor.allocationAdmission(),layout,count,extent);
    // Full pages leaving every window are coded into packed Slim ones by the GPU, between commands (PageStorage).
    struct PackCounters {uint64_t pages=0,commands=0; double gpuSeconds=0,wallSeconds=0;} packed;
    // HY4_KV_PACK_CHECK=1 (benchmark): each packed page decoded on the CPU against its INT8 source; the error over the
    // source's energy, latent and rope (0.0054 of what is left once the mean is taken).
    struct PackError {double latent=0,latentAll=0,rope=0,ropeAll=0; uint64_t tokens=0;} packError;
    const auto *checkFlag=std::getenv("HY4_KV_PACK_CHECK");
    const bool packCheck=checkFlag && std::string_view(checkFlag)=="1";
    const auto checkPack=[&pages,&packError,layout](const kv::PageCopy &copy) {
        const auto code=[](const uint8_t *row,uint32_t ring,uint32_t j) {
            const auto nibble=[&](uint32_t n){n%=ring; return uint32_t(row[n/2]>>(n%2*4)&15);};
            const uint32_t state=(nibble(j)|nibble(j+1)<<4|nibble(j+2)<<8)&1023;
            const uint16_t p=uint16_t(state*15029u+51326u);
            return (int(int8_t(p))+int(int8_t(p>>8)))>>1;
        };
        for (uint32_t layer=0;layer<layout.attentionLayers;++layer) {
            if (layout.windowed(layer)) continue;
            const auto from=pages.layerSpans(copy.from,layer), to=pages.layerSpans(copy.to,layer);
            for (uint32_t t=0;t<kv::kPageTokens;++t) {
                const auto *k=reinterpret_cast<const int8_t *>(from[0].data())+t*HY4_KV_SLOT;
                const auto *v=reinterpret_cast<const int8_t *>(from[2].data())+t*HY4_KV_SLOT;
                const float ls=reinterpret_cast<const float *>(from[1].data())[t],rs=reinterpret_cast<const float *>(from[3].data())[t];
                const auto *codes=reinterpret_cast<const uint8_t *>(to[0].data())+t*HY4_KV_SLOT;
                const auto *scales=reinterpret_cast<const __fp16 *>(to[1].data())+2*t;
                const auto *means=reinterpret_cast<const uint32_t *>(to[2].data())+t/16*72;
                const auto *meanScales=reinterpret_cast<const __fp16 *>(to[3].data())+t/16*2;
                float unit[2]; int shift[2],r[2];
                for (int part=0;part<2;++part) {
                    const float ratio=float(meanScales[part])/float(scales[part]);
                    shift[part]=1+(ratio>15.8f)+(ratio>47.5f);
                    unit[part]=float(scales[part])*float(1<<shift[part]);
                    r[part]=int(std::lrint(ratio*8.0f));
                }
                for (uint32_t d=0;d<HY4_LATENT+HY4_ROPE_DIMS;++d) {
                    const bool rope=d>=HY4_LATENT;
                    const uint32_t in=(rope?d-HY4_LATENT:d)%128, m=in/32, i=in%4, n=in%32/4;
                    const auto *row=codes+(rope?256:d/128*64);
                    const double x=double(d<HY4_KV_SLOT?k[d]:v[d-HY4_KV_SLOT])*(rope?rs:ls);
                    const int mean=int(means[d/32*4+d%4]>>(d%32/4*4)&15)-8;
                    const double y=int8_t((8*code(row,rope?64:128,32*m+8*i+n)+mean*r[rope]+(4<<shift[rope]))>>(shift[rope]+3))*double(unit[rope]);
                    (rope?packError.rope:packError.latent)+=(x-y)*(x-y);
                    (rope?packError.ropeAll:packError.latentAll)+=x*x;
                }
                ++packError.tokens;
            }
        }
    };
    if (layout.packedSlim) {
        static constexpr size_t most=64;
        auto moves=gpu.allocateBuffer(most*2*sizeof(SplashKvPage),metal::BufferStorage::Shared,"kv-pack-moves");
        const Hy4PackParams params{extent,uint32_t(extent*layout.bytesPerLayerPage()),layout.regions(kv::PageForm::Slim),0};
        pages.setPacker([&gpu,&pages,&packed,moves,params,packCheck,checkPack,&packError](std::span<const kv::PageCopy> copies) {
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
            if (packCheck) {
                for (const auto &copy:copies) checkPack(copy);
                std::cerr<<"MEASURED kv pack check tokens "<<packError.tokens<<" latent "
                         <<packError.latent/std::max(packError.latentAll,1e-30)<<" rope "
                         <<packError.rope/std::max(packError.ropeAll,1e-30)<<" pages "<<packed.pages<<" gpu_ms "
                         <<packed.gpuSeconds*1e3<<" wall_ms "<<packed.wallSeconds*1e3<<"\n";
            }
        });
        std::cerr<<"MEASURED packed slim pages: bytes full "<<layout.bytesPerModelPage()<<" slim "
                 <<layout.bytesPerModelPage(kv::PageForm::Slim)<<"\n";
    }
    KvPool pool(pages,Limits::runwayPages(extent,options.lanes));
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
    // Packed Slim pages: the first tokens of a chain keep their INT8 page (HY4_KV_HEAD_PAGES, benchmark; 32 tokens each).
    const uint32_t headPages=!layout.packedSlim ? 0 : []{
        const auto *e=std::getenv("HY4_KV_HEAD_PAGES");
        return e && *e ? uint32_t(std::stoul(e)) : 4u;
    }();
    Cache cache(pool,tier.get(),budget,std::nullopt,
        CacheWindowPolicy{layout.windowPages(),layout.slimmable(),kvWindowFloorPages(layout,0)+headPages,headPages});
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
    ::hy4::RouteRecorder trace{};
    std::unique_ptr<FILE,decltype(&std::fclose)> file(nullptr,std::fclose);
    std::unique_ptr<FILE,decltype(&std::fclose)> byRow(nullptr,std::fclose);
    if (auto path=std::getenv("HY4_ROUTE_FILE")) {
        file.reset(std::fopen(path,"wbx"));
        trace={file.get()};
        if (!file || !trace.header(1,m.descriptor.layers-1,m.descriptor.experts))
            throw std::runtime_error("cannot open new route trace");
#ifdef HY4_BACKEND_BENCHMARK
        byRow.reset(std::fopen((std::string(path)+".rows").c_str(),"wbx"));
        if (!byRow) throw std::runtime_error("cannot open row trace");
        trace.byRow=byRow.get();
        store.captureRows();
#endif
    }
    const auto control=std::getenv("HY4_DRAFT");
    bool draft=control?std::string_view(control)=="1":options.verifyAll;
    w::Runtime model(gpu,weights,target,store,pages,{options.lanes,eos,file?&trace:nullptr,draft,options.verifyAll,states,tailBytes,tile});
    // The expert budget is elastic. KV pages replace store chunks through
    // the original governor. Charge driver allocations once, by difference.
    auto reportPlan=[&] {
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
                 <<" staging "<<stagingBytes
                 <<" token_history "<<target.tokenHistoryBytes()<<" tail "<<tailBytes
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
    // HY4_MEMORY_LOG=1 prints the ledger's claim decisions
    // (the fork's decision log, never wired here); off by default.
    if (const char *memoryLog=std::getenv("HY4_MEMORY_LOG"); memoryLog && std::string_view(memoryLog)=="1")
        governor.ledger().setDecisionLog([](std::string_view line){
            std::fprintf(stderr,"MEASURED %.*s\n",static_cast<int>(line.size()),line.data());});
    NativeLoopConfig loop;
    loop.engine.maxContext=options.context;
    // A cached prompt resumes at the fork's KV-page granularity (Engine.hpp
    // defaults: one 32-token page, no sub-tile steps), so a warmed request
    // re-prefills at most one page plus its final token. HY4_REPLAY_TILE=1
    // restores the earlier 512-token tile alignment for comparison.
    if (const char *flag=std::getenv("HY4_REPLAY_TILE"); flag && std::string_view(flag)=="1") {
        loop.engine.replayAlignment=policy.fixedStripSplits?policy.stripRows:tile;
        loop.engine.replayTailAlignment=policy.stripRows;
    }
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
    int status=splash::benchmark::run(loop.engine,cache,model,store,gpu,governor,m,reportPlan);
    std::cerr<<"MEASURED late pipelines "<<gpu.pipelinesCreatedWhileServing()<<"\n";
    const auto memory=gpu.refreshMemoryStats();
    const auto charged=std::max(memory.allocatedBytes,memory.deviceCurrentAllocatedBytes)+hostHeld;
    const auto experts=store.state().currentBytes;
    const auto kvBytes=pages.actualAllocatedBytes();
    const auto named=nonexpert+experts+kvBytes+stagingBytes;
    if (named>charged) throw std::logic_error("memory accounting overlap");
    std::cerr<<"MEASURED consumers charged "<<charged<<" store "<<experts<<" kv "<<kvBytes
             <<" other "<<charged-named<<" metal "<<memory.allocatedBytes
             <<" device "<<memory.deviceCurrentAllocatedBytes<<"\n";
    if (file && std::fclose(file.release())) throw std::runtime_error("cannot complete route trace");
    if (byRow && std::fclose(byRow.release())) throw std::runtime_error("cannot complete row trace");
    return status;
#else
    protocol::ProtocolLimits limits;
    limits.maxPromptTokens=limits.maxLogicalOutputTokens=options.context;
    limits.maxSimulationTokens=Limits::targetVerifyRows;
    limits.maxMaskWords=((m.descriptor.vocabulary+31)/32)*(1+limits.maxSimulationTokens);
    NativeRuntime runtime(loop,cache,model,transport.outputSink(),limits);
    scope.reset();
    governor.ledger().close(claim);
    governor.growToTargets(runtime.monotonicMilliseconds(),querySystemMemoryPressure().value_or(MemoryPressure::Normal));
    reportPlan();
    if (auto counts=std::getenv("HY4_PRIME"); counts && *counts) {
        auto started=std::chrono::steady_clock::now();
        store.prime(counts);
        auto c=store.completed();
        std::cerr<<"MEASURED priming bytes evictions seconds "<<c.read<<" "<<c.evictions<<" "
                 <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"\n";
    }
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
           <<",\"expert_bytes\":"<<store.state().currentBytes<<",\"disk_quota\":"<<quota
           <<",\"expert_demand\":"<<bytes.demand<<",\"expert_hit\":"<<bytes.hit
           <<",\"expert_read\":"<<bytes.read<<",\"decode_demand\":"<<decode.demand
           <<",\"decode_hit\":"<<decode.hit<<",\"decode_read\":"<<decode.read
           <<",\"expert_staged\":"<<bytes.staged<<",\"expert_retries\":"<<bytes.retries
           <<",\"expert_speculative\":"<<bytes.speculative<<",\"expert_ready\":"<<bytes.ready
           <<",\"expert_direct\":"<<bytes.direct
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
    std::cerr<<"MEASURED demand hit read staged "<<c.demand<<" "<<c.hit<<" "<<c.read<<" "<<c.staged<<"\n";
    if (!runtime.engineHealthy()) std::cerr<<runtime.engineFailure()<<"\n";
    if (file && std::fclose(file.release())) throw std::runtime_error("cannot complete route trace");
    return int(status);
#endif
}
}
int main(int argc,char **argv) {
    std::signal(SIGPIPE,SIG_IGN);
    // Set the serving default before any engine threads start. Explicit
    // choices, including 0 for the inherited policy, take precedence.
    if (setenv("HY4_ROW_CHOOSER","2",0)) {
        std::cerr<<"cannot initialize HY4_ROW_CHOOSER\n";
        return 1;
    }
    @autoreleasepool {
        try { return serve(Options(argc,argv)); }
        catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
    }
}
