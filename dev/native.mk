# Derived from Splash (Apache-2.0): dev/native.mk at upstream commit d40c250f. Modified for the Hy4 engine.
T := dev/tests/engine
B := build/cpu
# The engine and native loop suites each share one main.
SUITES := adaptive_chooser engine native_loop engine_memory_plan engine_sim engine_cache cache_directory cache_property \
 disk_space draft_context_plan draw elastic_kv_pool expert_chunk_layout expert_policies expert_store fake_memory json_writer \
 kv_page_cache kv_page_tier_host kv_slot_format memory_audit memory_governor \
 memory_ledger model_boundary native_fd_transport persistent_cache protocol q8_paged_kv \
 ragged_scheduler runtime_metrics runtime_status slot_file slot_recycler sparse_row_store \
 ssd_readers timing_profile weight_residency weight_source
CPU := $(addprefix $(B)/,$(SUITES))
$(foreach s,$(SUITES),$(eval $(B)/$(s): $(wildcard $(T)/$(s)_test.cpp $(T)/$(s)_test.cc)))
$(B)/adaptive_chooser: dev/tests/policy/adaptive_chooser_test.cpp
$(B)/engine: $(filter-out $(T)/engine_cache_test.cpp $(T)/engine_memory_plan_test.cpp $(T)/engine_sim_test.cpp,$(wildcard $(T)/engine_*_test.cpp)) $(T)/engine_test_main.cpp
$(B)/native_loop: $(wildcard $(T)/native_loop_*.cpp)
$(B)/engine_sim $(B)/native_loop $(B)/native_fd_transport $(B)/protocol $(B)/fake_memory: $(T)/ProtocolPeer.cpp
$(B)/timing_profile $(B)/engine $(B)/engine_sim $(B)/ragged_scheduler: $(T)/TimingProfile.cpp
$(B)/native_fd_transport: $(T)/metal_stand_in.cpp
$(CPU): $(LIB) $(wildcard $(T)/*.hpp) dev/native.mk
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -O1 $(filter %.cpp %.cc,$^) $(LIB) $(LINK) -o $@
.PHONY: test-engine-cpu
test-engine-cpu: $(CPU)
	@set -e; for s in $(SUITES); do \
	  set --; case $$s in \
	    protocol) set -- $(T)/protocol_golden.txt;; \
	    runtime_status) set -- $(T)/status_golden.txt $(T)/status_variants_golden.txt;; \
	  esac; echo "RUN $$s"; $(B)/$$s "$$@"; done; echo "PASS $(words $(SUITES)) CPU suites"
