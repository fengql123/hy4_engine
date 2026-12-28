# Derived from Splash (Apache-2.0): Makefile at upstream commit d40c250f. Modified for the Hy4 engine.
CXX := xcrun -sdk macosx clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4
LINK := -framework Metal -framework Foundation -framework IOKit -framework IOSurface
PYTHON ?= python3
SOURCES := $(wildcard runtime/*/*.cpp runtime/*/*.mm)
OBJECTS := $(addprefix build/,$(addsuffix .o,$(basename $(SOURCES))))
LIB := build/libhy4.a
GATES := $(addprefix build/,$(addsuffix -test,words verify history pass load manifest remote basis index_keys host_steps route))

.PHONY: all gates
all: build/hy4
gates: all $(GATES)

$(LIB): $(OBJECTS)
	xcrun ar rcs $@ $^
build/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@
build/%.o: %.mm
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -MMD -MP -fobjc-arc -c $< -o $@
build/hy4: build/runtime/main.o $(LIB)
	$(CXX) $(CXXFLAGS) $^ $(LINK) -o $@

build/MetalSources.inc: dev/tools/sources.py $(shell find runtime/metal -name '*.metal' -o -name '*.h')
	@mkdir -p build
	$(PYTHON) $< > $@.tmp && mv $@.tmp $@
build/runtime/metal/MetalBackend.o: build/MetalSources.inc
build/runtime/cpu/ExpertPart.o build/runtime/cpu/IndexPart.o build/runtime/cpu/PickPart.o build/runtime/cpu/SumProducts.o: CXXFLAGS += -mcpu=apple-m4
build/runtime/metal/MetalBackend.o: CXXFLAGS += -Ibuild
build/profile-backend.o: runtime/metal/MetalBackend.mm build/MetalSources.inc
	$(CXX) $(CXXFLAGS) -MMD -MP -Ibuild -DSPLASH_BACKEND_INSTRUMENTATION -fobjc-arc -c $< -o $@
include dev/tests/w/pass.mk
build/%-test: dev/tests/w/%.cpp $(LIB)
	$(CXX) $(CXXFLAGS) $^ $(LINK) -o $@

include dev/native.mk
-include $(OBJECTS:.o=.d) build/runtime/main.d build/profile-backend.d

# Only the benchmark variant of Runtime can restore the Part A fixture.
BENCH_FLAGS = -DHY4_BACKEND_BENCHMARK -DSPLASH_BACKEND_INSTRUMENTATION -Wno-deprecated-declarations
-include build/bench-runtime.d
build/bench-runtime.o: runtime/hy4/Runtime.cpp dev/benchmarks/SavedPrefix.hpp $(LIB)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(BENCH_FLAGS) -MMD -MP -c $< -o $@
build/bench-profile.o: dev/benchmarks/decode_profile.mm dev/benchmarks/DispatchReplay.hpp $(LIB)
	$(CXX) $(CXXFLAGS) $(BENCH_FLAGS) -fobjc-arc -c $< -o $@
build/backend-benchmark: dev/benchmarks/backend_benchmark.mm runtime/main.mm build/bench-runtime.o build/bench-profile.o build/profile-backend.o $(LIB)
	$(CXX) $(CXXFLAGS) $(BENCH_FLAGS) -fobjc-arc $(filter-out runtime/main.mm,$^) $(LINK) -o $@
