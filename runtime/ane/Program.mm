// Derived from Splash (Apache-2.0): runtime/ane/Program.mm at upstream commit d40c250f. Modified for the Hy4 engine.
#import "ane/Program.hpp"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <sys/qos.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>

// The private AppleNeuralEngine interface this file uses.
@protocol Hy4AneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol Hy4AneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos error:(NSError **)error;
@end
@protocol Hy4AneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol Hy4AneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weights perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError *error))handler;
@end
@protocol Hy4AneEvents
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)symbol eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end

namespace splash::ane {
namespace {

// Each method declared above as the framework must define it: its class, '+' for a class method or '-' for an instance
// method, its selector, and the type encoding its declaration implies on arm64, without the frame offsets. A method
// whose encoding differs takes or returns other types than declared.
struct Signature final { const char *owner; char kind; const char *selector; const char *types; };
constexpr Signature kSignatures[] = {
    {"_ANEModel", '+', "modelAtURL:key:", "@@:@@"},
    {"_ANEModel", '-', "modelAttributes", "@@:"},
    {"_ANEClient", '+', "sharedConnection", "@@:"},
    {"_ANEClient", '-', "compileModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "compiledModelExistsFor:", "B@:@"},
    {"_ANEClient", '-', "purgeCompiledModel:", "v@:@"},
    {"_ANEClient", '-', "loadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "unloadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"},
    {"_ANEIOSurfaceObject", '+', "objectWithIOSurface:", "@@:^{__IOSurface=}"},
    {"_ANERequest", '+', "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:",
     "@@:@@@@@@@@@"},
    {"_ANERequest", '-', "setCompletionHandler:", "v@:@?"},
    {"_ANESharedWaitEvent", '+', "waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"},
    {"_ANESharedSignalEvent", '+', "signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"},
    {"_ANESharedEvents", '+', "sharedEventsWithSignalEvents:waitEvents:", "@@:@@"},
};

// User-initiated work goes ahead of what background clients queue; it does not cut short an evaluation already running.
constexpr unsigned kQos = QOS_CLASS_USER_INITIATED;

[[noreturn]] void fail(const char *what, NSError *error) {
  throw std::runtime_error(std::string("Neural Engine ") + what + " failed" +
                           (error ? std::string(": ") + error.description.UTF8String : std::string()));
}

// Runs `body`, which messages the private interface, and throws an Objective-C exception it raises as a
// std::runtime_error naming `step`: handlers of std::exception do not catch an NSException.
template <class F> decltype(auto) guarded(const char *step, F &&body) {
  @try {
    return std::forward<F>(body)();
  } @catch (NSException *exception) {
    throw std::runtime_error([NSString stringWithFormat:@"Neural Engine %s raised %@: %@", step, exception.name, exception.reason].UTF8String);
  }
}

// The private interface's classes, the service's client and the queue its work for every Program runs on, one at a time.
struct Api final {
  __strong id<Hy4AneClient> client = nil;
  Class<Hy4AneModel> model = nil;
  Class<Hy4AneSurface> surface = nil;
  Class<Hy4AneEvents> events = nil, signalEvent = nil, waitEvent = nil;
  Class<Hy4AneRequest> request = nil;
  __strong dispatch_queue_t queue = nil;
};

Api resolve() {
  if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
    const char *reason = dlerror();
    throw std::runtime_error(std::string("AppleNeuralEngine does not load: ") + (reason ? reason : "no reason"));
  }
  for (const Signature &s : kSignatures) {
    Class owner = NSClassFromString(@(s.owner));
    if (!owner) throw std::runtime_error(std::string("AppleNeuralEngine lacks ") + s.owner);
    const SEL selector = sel_registerName(s.selector);
    Method method = s.kind == '+' ? class_getClassMethod(owner, selector) : class_getInstanceMethod(owner, selector);
    const std::string name = std::string(1, s.kind) + "[" + s.owner + " " + s.selector + "]";
    if (!method) throw std::runtime_error("AppleNeuralEngine lacks " + name);
    const char *encoding = method_getTypeEncoding(method);
    std::string types = encoding ? encoding : "";
    std::erase_if(types, [](char c) { return c >= '0' && c <= '9'; });
    if (types != s.types) throw std::runtime_error("AppleNeuralEngine changed " + name);
  }
  const auto named = [](const char *name) { return NSClassFromString(@(name)); };
  Api api;
  api.model = named("_ANEModel");
  api.surface = named("_ANEIOSurfaceObject");
  api.events = named("_ANESharedEvents");
  api.signalEvent = named("_ANESharedSignalEvent");
  api.waitEvent = named("_ANESharedWaitEvent");
  api.request = named("_ANERequest");
  Class client = named("_ANEClient");
  id shared = [(Class<Hy4AneClient>)client sharedConnection];
  if (![shared isKindOfClass:client]) throw std::runtime_error("AppleNeuralEngine lacks a shared connection");
  api.client = shared;
  api.queue = dispatch_queue_create("hy4.ane", DISPATCH_QUEUE_SERIAL);
  return api;
}

// The private interface, resolved on first use; one that fails is not tried again. Never destroyed: work on the
// service's queue may use it while the process exits.
const Api &api() {
  static const auto *const resolved = new std::variant<Api, std::string>([]() -> std::variant<Api, std::string> {
    @autoreleasepool {
      try {
        return guarded("interface lookup", resolve);
      } catch (const std::exception &error) {
        return std::string(error.what());
      }
    }
  }());
  if (const std::string *failure = std::get_if<std::string>(resolved)) throw std::runtime_error(*failure);
  return std::get<Api>(*resolved);
}

// Runs `body` on the service's queue and waits for it at most `limit`, and not once `leave` is set; rethrows what it
// throws. `body` holds what it uses: it runs to its end after the caller stopped waiting.
void runOnQueue(const Api &api, AwakeClock::duration limit, std::function<void()> body, const std::atomic<bool> *leave = nullptr) {
  struct Outcome final { std::mutex mutex; std::condition_variable changed; bool finished = false; std::exception_ptr failure; };
  const auto outcome = std::make_shared<Outcome>();
  dispatch_async(api.queue, ^{
    std::exception_ptr failure;
    @autoreleasepool {
      try {
        body();
      } catch (...) {
        failure = std::current_exception();
      }
    }
    std::lock_guard lock(outcome->mutex);
    outcome->finished = true;
    outcome->failure = failure;
    outcome->changed.notify_all();
  });
  std::unique_lock lock(outcome->mutex);
  const auto end = AwakeClock::now() + limit;
  while (!outcome->changed.wait_for(lock, std::chrono::milliseconds(100), [&] { return outcome->finished; })) {
    if (leave && leave->load()) throw std::runtime_error("no longer wanted");
    if (AwakeClock::now() >= end) throw std::runtime_error("the Neural Engine's service did not answer in time");
  }
  if (outcome->failure) std::rethrow_exception(outcome->failure);
}

uint32_t elementBytes(Surface::Element element) noexcept { return element == Surface::Element::Int8 ? 1 : 2; }

std::string hex(std::string_view text) {   // its FNV-1a hash
  uint64_t hash = 14695981039346656037ULL;
  for (const char c : text) hash = (hash ^ static_cast<uint8_t>(c)) * 1099511628211ULL;
  char name[17];
  std::snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(hash));
  return name;
}

bool holds(const std::filesystem::path &file, std::string_view text) {
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  if (!in || static_cast<uint64_t>(in.tellg()) != text.size()) return false;
  std::string contents(text.size(), '\0');
  in.seekg(0);
  return in.read(contents.data(), static_cast<std::streamsize>(contents.size())) && contents == text;
}

// Writes `file` whole: another process may read it at the same time.
void writeWhole(const std::filesystem::path &file, std::string_view text) {
  const std::filesystem::path partial = file.string() + "." + std::to_string(getpid()) + ".partial";
  std::ofstream out(partial, std::ios::binary);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.close();
  std::error_code error;
  if (out) std::filesystem::rename(partial, file, error);
  if (!out || error) {
    std::filesystem::remove(partial, error);
    throw std::runtime_error("unable to write " + file.string());
  }
}

} // namespace

std::filesystem::path cacheDirectory() {
  char path[PATH_MAX];
  const size_t size = confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof path);
  if (!size || size > sizeof path) throw std::runtime_error("macOS names no per-user cache directory");
  return std::filesystem::path(path) / "hy4-ane";
}

std::optional<std::string> unavailable() {
  try {
    static_cast<void>(api());
  } catch (const std::exception &error) {
    return error.what();
  }
  return std::nullopt;
}

uint32_t Surface::rowBytes(uint32_t width, Element element) noexcept { return (width * elementBytes(element) + 63) / 64 * 64; }

uint64_t Surface::bytes(uint32_t rows, uint32_t width, Element element) noexcept {
  const uint64_t page = static_cast<uint64_t>(getpagesize());
  return (uint64_t{rowBytes(width, element)} * rows + page - 1) / page * page;
}

std::string Surface::strides(uint32_t rows, uint32_t width, Element element) {
  const uint64_t stride = rowBytes(width, element) / elementBytes(element), plane = rows * stride;
  return "[" + std::to_string(plane) + ", " + std::to_string(plane) + ", " + std::to_string(stride) + ", 1]";
}

std::string Surface::bufferType(uint32_t rows, uint32_t width, Element element) {
  return std::string("tensor_buffer<") + (element == Element::Int8 ? "int8" : "fp16") + ", shape=[1, 1, " + std::to_string(rows) + ", " +
         std::to_string(width) + "], strides=" + strides(rows, width, element) + ", interleave_factors=[1, 1, 1, 1]>";
}

Surface Surface::over(const metal::MetalBuffer &memory, uint32_t rows, uint32_t width, Element element) {
  const uint32_t stride = rowBytes(width, element);
  const uint64_t size = bytes(rows, width, element), address = reinterpret_cast<uint64_t>(memory.contents());
  if (!address || address % static_cast<uint64_t>(getpagesize()) || memory.sizeBytes() < size)
    throw std::invalid_argument("a Neural Engine matrix needs whole pages of shared memory");
  // One IOSurface for all that take the same matrix: the engine's driver maps each by itself, which takes 0.04 ms a megabyte and
  // slows what runs meanwhile, and keeps few mapped that no evaluation it holds takes.
  static std::mutex mutex;
  static std::map<std::tuple<uint64_t, uint32_t, uint32_t, Element>, std::weak_ptr<void>> made;
  std::lock_guard lock(mutex);
  std::weak_ptr<void> &kept = made[{address, rows, width, element}];
  if (auto same = kept.lock()) return {std::move(same), memory};
  NSDictionary *properties = @{
    (id)kIOSurfaceWidth : @(width),
    (id)kIOSurfaceHeight : @(rows),
    (id)kIOSurfaceBytesPerElement : @(elementBytes(element)),
    (id)kIOSurfaceBytesPerRow : @(stride),
    (id)kIOSurfaceAllocSize : @(size),
    (id)kIOSurfacePixelFormat : @(element == Element::Int8 ? 0x4c303038 : 0x4c303068), // 'L008', 'L00h'
    @"IOSurfaceAddress" : @(address),
  };
  IOSurfaceRef created = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
  if (!created) throw std::runtime_error("no IOSurface over shared memory");
  std::shared_ptr<void> owner(created, [](void *surface) { CFRelease(surface); });
  if (IOSurfaceGetBytesPerRow(created) != stride || IOSurfaceGetAllocSize(created) != size ||
      reinterpret_cast<uint64_t>(IOSurfaceGetBaseAddress(created)) != address)
    throw std::runtime_error("an IOSurface took other memory");
  kept = owner;
  return {std::move(owner), memory};
}

// A procedure's function, and its inputs and output as the model's symbols: names, and indices among all procedures'.
struct Procedure final {
  std::string function;
  std::vector<std::string> inputs;
  std::vector<uint32_t> inputSymbols;
  uint32_t outputSymbol = 0;
};

// A program's state, which the work it queues for the service shares: that work may outlive the Program.
struct Program::Impl {
  explicit Impl(const Api &api) : api(api) {}
  ~Impl() {   // on the service's queue
    if (!loaded) return;
    try {
      guarded("unload", [&] { NSError *error = nil; [api.client unloadModel:model options:@{} qos:kQos error:&error]; });
    } catch (...) {
    }
  }
  void compile() {
    guarded("compilation", [&] {
      NSDictionary *options = @{@"kANEFModelType" : @"kANEFModelMIL", @"kANEFNetPlistFilenameKey" : @"model.mil"};
      NSError *error = nil;
      if (![api.client compileModel:model options:options qos:kQos error:&error]) fail("compilation", error);
    });
  }
  // The service may keep a compilation it cannot load, such as another compiler's: that one is made again.
  void load(bool again) {
    guarded("load", [&] {
      NSError *error = nil;
      if ([api.client loadModel:model options:@{} qos:kQos error:&error]) return;
      if (!again) fail("load", error);
      [api.client purgeCompiledModel:model];
      compile();
      error = nil;
      if (![api.client loadModel:model options:@{} qos:kQos error:&error]) fail("load", error);
    });
    loaded = true;
  }
  [[nodiscard]] std::vector<Procedure> describe();

  const Api &api;
  __strong id model = nil;
  std::vector<Procedure> procedures;
  std::atomic<bool> loaded = false;
};

struct Program::Binding::State final {
  std::shared_ptr<const Program::Impl> program;
  __strong NSNumber *procedure = nil;
  __strong NSArray *inputs = nil, *inputIndices = nil, *outputs = nil, *outputIndices = nil;
  std::vector<Surface> surfaces;
};

std::vector<Procedure> Program::Impl::describe() {
  return guarded("model attributes", [&] {
    // Every value is checked for its kind before it is messaged.
    const auto as = [](Class kind, id value) {
      if (![value isKindOfClass:kind]) throw std::runtime_error("a Neural Engine program does not describe its procedures");
      return value;
    };
    NSDictionary *description = as(NSDictionary.class, ((NSDictionary *)as(NSDictionary.class, [model modelAttributes]))[@"ANEFModelDescription"]);
    NSArray *symbols = as(NSArray.class, description[@"kANEFModelInputSymbolsArrayKey"]);
    NSDictionary *functions = as(NSDictionary.class, description[@"kANEFModelProcedureNameToIDMapKey"]);
    NSArray *entries = as(NSArray.class, description[@"ANEFModelProcedures"]);
    const auto within = [](id index, NSUInteger count) {
      const NSUInteger value = ((NSNumber *)index).unsignedIntegerValue;
      if (value >= count) throw std::runtime_error("a Neural Engine program names an unknown procedure or input");
      return value;
    };
    std::vector<Procedure> result(entries.count);
    for (NSString *function in functions)
      result[within(as(NSNumber.class, functions[function]), entries.count)].function = ((NSString *)as(NSString.class, function)).UTF8String;
    for (NSDictionary *entry in entries) {
      as(NSDictionary.class, entry);
      Procedure &procedure = result[within(as(NSNumber.class, entry[@"ANEFModelProcedureID"]), entries.count)];
      NSArray *outputs = as(NSArray.class, entry[@"ANEFModelOutputSymbolIndexArray"]);
      if (outputs.count != 1) throw std::runtime_error("a Neural Engine procedure has other than one output");
      procedure.outputSymbol = ((NSNumber *)as(NSNumber.class, outputs[0])).unsignedIntValue;
      for (NSNumber *symbol in as(NSArray.class, entry[@"ANEFModelInputSymbolIndexArray"])) {
        const NSUInteger index = within(as(NSNumber.class, symbol), symbols.count);
        procedure.inputSymbols.push_back(static_cast<uint32_t>(index));
        procedure.inputs.emplace_back(((NSString *)as(NSString.class, symbols[index])).UTF8String);
      }
    }
    return result;
  });
}

Program::Program(std::string_view mil, AwakeClock::duration limit, const std::atomic<bool> *leave, const std::filesystem::path &cache)
    // The last owner deletes the state on the service's queue, where a loaded model is unloaded in turn.
    : impl_(new Impl(api()), [](Impl *impl) { dispatch_async(impl->api.queue, ^{ @autoreleasepool { delete impl; } }); }),
      limit_(limit) {
  // The source's hash names its directory, the service's key for the compilation. A source written again would make a
  // kept compilation unloadable, so a directory that holds it is left alone.
  const std::string key = hex(mil);
  const std::filesystem::path directory = cache / key;
  std::filesystem::create_directories(directory);
  const std::string blob(192, '\0');   // the programs have no constants of their own
  if (!holds(directory / "model.mil", mil)) writeWhole(directory / "model.mil", mil);
  if (!holds(directory / "weights.bin", blob)) writeWhole(directory / "weights.bin", blob);
  runOnQueue(impl_->api, limit_, [impl = impl_, directory, key] {
    impl->model = guarded("model creation", [&] {
      return [impl->api.model modelAtURL:[NSURL fileURLWithPath:@(directory.c_str()) isDirectory:YES] key:@(key.c_str())];
    });
    if (!impl->model) fail("model creation", nil);
    const bool compiled = guarded("compiled model lookup", [&] { return bool([impl->api.client compiledModelExistsFor:impl->model]); });
    if (!compiled) impl->compile();
    impl->load(compiled);
    impl->procedures = impl->describe();
  }, leave);
}

Program::~Program() = default;

uint32_t Program::procedure(std::string_view function) const {
  const auto found = std::ranges::find(impl_->procedures, function, &Procedure::function);
  if (found == impl_->procedures.end()) throw std::invalid_argument("a Neural Engine program has no function " + std::string(function));
  return static_cast<uint32_t>(found - impl_->procedures.begin());
}

const std::vector<std::string> &Program::inputs(uint32_t procedure) const { return impl_->procedures.at(procedure).inputs; }

Program::Binding Program::bind(uint32_t procedure, std::span<const Surface> inputs, const Surface &output) const {
  const Procedure &called = impl_->procedures.at(procedure);
  if (inputs.size() != called.inputs.size()) throw std::invalid_argument("Neural Engine procedure input count");
  auto state = std::make_shared<Binding::State>();
  state->program = impl_;
  @autoreleasepool {
    const auto object = [&](const Surface &surface) {
      if (!surface.surface) throw std::invalid_argument("a Neural Engine procedure bound to no surface");
      state->surfaces.push_back(surface);
      return guarded("surface object creation", [&] {
        id result = [impl_->api.surface objectWithIOSurface:(IOSurfaceRef)surface.surface.get()];
        if (!result) fail("surface object creation", nil);
        return result;
      });
    };
    NSMutableArray *objects = [NSMutableArray array], *indices = [NSMutableArray array];
    for (size_t index = 0; index < inputs.size(); ++index) {
      [objects addObject:object(inputs[index])];
      [indices addObject:@(called.inputSymbols[index])];
    }
    state->inputs = [objects copy];
    state->inputIndices = [indices copy];
    state->outputs = @[ object(output) ];
    state->outputIndices = @[ @(called.outputSymbol) ];
    state->procedure = @(procedure);
  }
  return Binding(std::move(state));
}

void Program::enqueue(const Binding &binding, std::span<const Point> after, const Point &then, std::function<void(bool)> done) {
  if (!binding.state_) throw std::invalid_argument("a Neural Engine evaluation of nothing");
  const Binding::State &bound = *binding.state_;
  const Impl &program = *bound.program;
  const Api &api = program.api;
  // The report may come on a thread of the service's before the evaluation is queued, or for one that this throws for,
  // which `done` must not see.
  struct Completion final { std::mutex mutex; std::function<void(bool)> done; std::optional<bool> result; bool queued = false;
    void settle(std::unique_lock<std::mutex> lock) {
      if (!queued || !result) return;
      const auto call = std::exchange(done, nullptr);
      const bool success = *result;
      lock.unlock();
      if (call) call(success);
    }
  };
  @autoreleasepool {
    const auto native = [](const Point &point) {
      id event = (__bridge id)point.event.nativeHandle();
      // The service shares an event by its Mach port, which one that Metal's validation layer wraps lacks.
      if (![event respondsToSelector:NSSelectorFromString(@"eventPort")])
        throw std::runtime_error("the Neural Engine cannot share a Metal event the validation layer wraps");
      return event;
    };
    id signalled = native(then);
    std::vector<id> awaited;
    for (const Point &point : after) awaited.push_back(native(point));
    const auto completion = std::make_shared<Completion>();
    completion->done = std::move(done);
    try {
      guarded("evaluation", [&] {
        NSMutableArray *waits = [NSMutableArray array];
        for (size_t i = 0; i < after.size(); ++i)
          [waits addObject:[api.waitEvent waitEventWithValue:after[i].value sharedEvent:awaited[i] eventType:0]];
        id events = [api.events sharedEventsWithSignalEvents:@[ [api.signalEvent signalEventWithValue:then.value symbolIndex:0 eventType:0 sharedEvent:signalled] ]
                                                  waitEvents:waits];
        id request = [api.request requestWithInputs:bound.inputs inputIndices:bound.inputIndices outputs:bound.outputs
                                      outputIndices:bound.outputIndices weightsBuffer:nil perfStats:nil procedureIndex:bound.procedure
                                       sharedEvents:events transactionHandle:nil];
        if (!events || !request) fail("request creation", nil);
        const auto held = completion;   // a block copies what this lambda has of its own, not what it refers to
        [request setCompletionHandler:^(BOOL success, NSError *) {
          std::unique_lock lock(held->mutex);
          if (!held->result) held->result = success;
          held->settle(std::move(lock));
        }];
        NSError *error = nil;
        if (![api.client evaluateWithModel:program.model options:@{} request:request qos:kQos error:&error]) fail("evaluation", error);
      });
    } catch (...) {
      std::lock_guard lock(completion->mutex);
      completion->done = nullptr;
      throw;
    }
    std::unique_lock lock(completion->mutex);
    completion->queued = true;
    completion->settle(std::move(lock));
  }
}

} // namespace splash::ane
