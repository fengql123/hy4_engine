# Files derived from Splash

Splash is licensed under the Apache License 2.0 (see LICENSE and THIRD_PARTY_NOTICES). Source: https://github.com/incoai/splash at commit `d40c250f`.
The table lists the files from that commit. The additional fork file is named below.

| File in this engine | Splash path at d40c250f | Status |
|---|---|---|
| Makefile | Makefile | modified |
| dev/benchmarks/DispatchReplay.hpp | dev/benchmarks/DispatchReplay.hpp | unchanged |
| dev/benchmarks/PrefillWork.hpp | dev/benchmarks/PrefillWork.hpp | unchanged |
| dev/benchmarks/backend_benchmark.mm | dev/benchmarks/backend_benchmark.mm | modified |
| dev/benchmarks/decode_profile.mm | dev/benchmarks/decode_profile.mm | modified |
| dev/native.mk | dev/native.mk | modified |
| dev/tests/engine/AllocationFailure.hpp | dev/tests/engine/AllocationFailure.hpp | unchanged |
| dev/tests/engine/ClaimScope.hpp | dev/tests/engine/ClaimScope.hpp | unchanged |
| dev/tests/engine/EngineHarness.hpp | dev/tests/engine/EngineHarness.hpp | modified |
| dev/tests/engine/EngineTestSupport.hpp | dev/tests/engine/EngineTestSupport.hpp | unchanged |
| dev/tests/engine/FakeElasticPool.hpp | dev/tests/engine/FakeElasticPool.hpp | modified |
| dev/tests/engine/FakeMemory.hpp | dev/tests/engine/FakeMemory.hpp | unchanged |
| dev/tests/engine/GovernedHost.hpp | dev/tests/engine/GovernedHost.hpp | modified |
| dev/tests/engine/HostKvPages.hpp | dev/tests/engine/HostKvPages.hpp | unchanged |
| dev/tests/engine/LandingUnit.hpp | dev/tests/engine/LandingUnit.hpp | unchanged |
| dev/tests/engine/LoopFixture.hpp | dev/tests/engine/LoopFixture.hpp | modified |
| dev/tests/engine/MemoryChecks.hpp | dev/tests/engine/MemoryChecks.hpp | unchanged |
| dev/tests/engine/MemoryPasses.hpp | dev/tests/engine/MemoryPasses.hpp | unchanged |
| dev/tests/engine/ProtocolPeer.cpp | dev/tests/engine/ProtocolPeer.cpp | modified |
| dev/tests/engine/ProtocolPeer.hpp | dev/tests/engine/ProtocolPeer.hpp | unchanged |
| dev/tests/engine/Q8PageFormatReference.hpp | dev/tests/engine/Q8PageFormatReference.hpp | modified |
| dev/tests/engine/TestAdmission.hpp | dev/tests/engine/TestAdmission.hpp | unchanged |
| dev/tests/engine/TestCache.hpp | dev/tests/engine/TestCache.hpp | unchanged |
| dev/tests/engine/TestChecks.hpp | dev/tests/engine/TestChecks.hpp | unchanged |
| dev/tests/engine/TestEngine.hpp | dev/tests/engine/TestEngine.hpp | unchanged |
| dev/tests/engine/TestExecutor.hpp | dev/tests/engine/TestExecutor.hpp | modified |
| dev/tests/engine/TestFiles.hpp | dev/tests/engine/TestFiles.hpp | unchanged |
| dev/tests/engine/TestImmediateTicket.hpp | dev/tests/engine/TestImmediateTicket.hpp | unchanged |
| dev/tests/engine/TestJson.hpp | dev/tests/engine/TestJson.hpp | unchanged |
| dev/tests/engine/TestKvPool.hpp | dev/tests/engine/TestKvPool.hpp | unchanged |
| dev/tests/engine/TestKvTier.hpp | dev/tests/engine/TestKvTier.hpp | unchanged |
| dev/tests/engine/TestMetalMemory.hpp | dev/tests/engine/TestMetalMemory.hpp | modified |
| dev/tests/engine/TestMetalStatistics.hpp | dev/tests/engine/TestMetalStatistics.hpp | unchanged |
| dev/tests/engine/TestModel.hpp | dev/tests/engine/TestModel.hpp | modified |
| dev/tests/engine/TestRegistry.hpp | dev/tests/engine/TestRegistry.hpp | unchanged |
| dev/tests/engine/TestStatus.hpp | dev/tests/engine/TestStatus.hpp | unchanged |
| dev/tests/engine/TestStderr.hpp | dev/tests/engine/TestStderr.hpp | unchanged |
| dev/tests/engine/TestWriteBudget.hpp | dev/tests/engine/TestWriteBudget.hpp | unchanged |
| dev/tests/engine/TimingProfile.cpp | dev/tests/engine/TimingProfile.cpp | modified |
| dev/tests/engine/TimingProfile.hpp | dev/tests/engine/TimingProfile.hpp | modified |
| dev/tests/engine/cache_directory_test.cpp | dev/tests/engine/cache_directory_test.cpp | unchanged |
| dev/tests/engine/cache_property_test.cpp | dev/tests/engine/cache_property_test.cpp | modified |
| dev/tests/engine/disk_space_test.cpp | dev/tests/engine/disk_space_test.cpp | unchanged |
| dev/tests/engine/draft_context_plan_test.cpp | dev/tests/engine/draft_context_plan_test.cpp | unchanged |
| dev/tests/engine/elastic_kv_pool_test.cpp | dev/tests/engine/elastic_kv_pool_test.cpp | unchanged |
| dev/tests/engine/engine_cache_test.cpp | dev/tests/engine/engine_cache_test.cpp | modified |
| dev/tests/engine/engine_checkpoints_test.cpp | dev/tests/engine/engine_checkpoints_test.cpp | modified |
| dev/tests/engine/engine_commands_test.cpp | dev/tests/engine/engine_commands_test.cpp | modified |
| dev/tests/engine/engine_disk_test.cpp | dev/tests/engine/engine_disk_test.cpp | unchanged |
| dev/tests/engine/engine_memory_plan_test.cpp | dev/tests/engine/engine_memory_plan_test.cpp | modified |
| dev/tests/engine/engine_memory_rules_test.cpp | dev/tests/engine/engine_memory_rules_test.cpp | modified |
| dev/tests/engine/engine_memory_test.cpp | dev/tests/engine/engine_memory_test.cpp | modified |
| dev/tests/engine/engine_release_property_test.cpp | dev/tests/engine/engine_release_property_test.cpp | modified |
| dev/tests/engine/engine_requests_test.cpp | dev/tests/engine/engine_requests_test.cpp | modified |
| dev/tests/engine/engine_sim_test.cpp | dev/tests/engine/engine_sim_test.cpp | modified |
| dev/tests/engine/engine_spill_test.cpp | dev/tests/engine/engine_spill_test.cpp | modified |
| dev/tests/engine/engine_test_main.cpp | dev/tests/engine/engine_test_main.cpp | unchanged |
| dev/tests/engine/expert_chunk_layout_test.cpp | dev/tests/engine/expert_chunk_layout_test.cpp | modified |
| dev/tests/engine/fake_memory_test.cpp | dev/tests/engine/fake_memory_test.cpp | modified |
| dev/tests/engine/json_writer_test.cpp | dev/tests/engine/json_writer_test.cpp | unchanged |
| dev/tests/engine/kv_page_cache_test.cpp | dev/tests/engine/kv_page_cache_test.cpp | modified |
| dev/tests/engine/kv_page_tier_host_test.cpp | dev/tests/engine/kv_page_tier_host_test.cpp | modified |
| dev/tests/engine/kv_slot_format_test.cpp | dev/tests/engine/kv_slot_format_test.cpp | modified |
| dev/tests/engine/memory_audit_test.cpp | dev/tests/engine/memory_audit_test.cpp | modified |
| dev/tests/engine/memory_governor_test.cpp | dev/tests/engine/memory_governor_test.cpp | modified |
| dev/tests/engine/memory_ledger_test.cpp | dev/tests/engine/memory_ledger_test.cpp | modified |
| dev/tests/engine/metal_stand_in.cpp | dev/tests/engine/metal_stand_in.cpp | unchanged |
| dev/tests/engine/model_boundary_test.cpp | dev/tests/engine/model_boundary_test.cpp | modified |
| dev/tests/engine/native_fd_transport_test.cpp | dev/tests/engine/native_fd_transport_test.cpp | unchanged |
| dev/tests/engine/native_loop_memory_test.cpp | dev/tests/engine/native_loop_memory_test.cpp | modified |
| dev/tests/engine/native_loop_test_main.cpp | dev/tests/engine/native_loop_test_main.cpp | unchanged |
| dev/tests/engine/native_loop_weights_test.cpp | dev/tests/engine/native_loop_weights_test.cpp | modified |
| dev/tests/engine/native_loop_wire_test.cpp | dev/tests/engine/native_loop_wire_test.cpp | modified |
| dev/tests/engine/persistent_cache_test.cpp | dev/tests/engine/persistent_cache_test.cpp | unchanged |
| dev/tests/engine/protocol_golden.txt | dev/tests/engine/protocol_golden.txt | modified |
| dev/tests/engine/protocol_test.cpp | dev/tests/engine/protocol_test.cpp | modified |
| dev/tests/engine/q8_paged_kv_test.cc | dev/tests/engine/q8_paged_kv_test.cc | modified |
| dev/tests/engine/ragged_scheduler_test.cpp | dev/tests/engine/ragged_scheduler_test.cpp | modified |
| dev/tests/engine/runtime_metrics_test.cpp | dev/tests/engine/runtime_metrics_test.cpp | unchanged |
| dev/tests/engine/runtime_status_test.cpp | dev/tests/engine/runtime_status_test.cpp | modified |
| dev/tests/engine/slot_file_test.cpp | dev/tests/engine/slot_file_test.cpp | unchanged |
| dev/tests/engine/slot_recycler_test.cpp | dev/tests/engine/slot_recycler_test.cpp | modified |
| dev/tests/engine/sparse_row_store_test.cpp | dev/tests/engine/sparse_row_store_test.cpp | modified |
| dev/tests/engine/ssd_readers_test.cpp | dev/tests/engine/ssd_readers_test.cpp | unchanged |
| dev/tests/engine/status_golden.txt | dev/tests/engine/status_golden.json | modified |
| dev/tests/engine/status_variants_golden.txt | dev/tests/engine/status_variants_golden.jsonl | modified |
| dev/tests/engine/timing_profile_test.cpp | dev/tests/engine/timing_profile_test.cpp | modified |
| dev/tests/engine/weight_residency_test.cpp | dev/tests/engine/weight_residency_test.cpp | unchanged |
| dev/tests/engine/weight_source_test.cpp | dev/tests/engine/weight_source_test.cpp | modified |
| dev/tests/server/__init__.py | dev/tests/server/__init__.py | unchanged |
| dev/tests/server/log_lines_golden.txt | dev/tests/server/log_lines_golden.txt | unchanged |
| dev/tests/server/native_peer.py | dev/tests/native_peer.py | modified |
| dev/tests/server/protocol_golden.txt | dev/tests/engine/protocol_golden.txt | modified |
| dev/tests/server/server_fixtures.py | dev/tests/server_fixtures.py | modified |
| dev/tests/server/status_golden.txt | dev/tests/engine/status_golden.json | modified |
| dev/tests/server/status_transport_golden.txt | dev/tests/server/status_transport_golden.json | modified |
| dev/tests/server/test_anthropic_contract.py | dev/tests/server/test_anthropic_contract.py | modified |
| dev/tests/server/test_chat_completions.py | dev/tests/server/test_chat_completions.py | modified |
| dev/tests/server/test_chat_count_tokens.py | dev/tests/server/test_chat_count_tokens.py | modified |
| dev/tests/server/test_chat_templates.py | dev/tests/server/test_chat_templates.py | modified |
| dev/tests/server/test_constraint_cache.py | dev/tests/server/test_constraint_cache.py | modified |
| dev/tests/server/test_crash_trace.py | dev/tests/server/test_crash_trace.py | modified |
| dev/tests/server/test_custom_tools.py | dev/tests/server/test_custom_tools.py | modified |
| dev/tests/server/test_diagnostics.py | dev/tests/server/test_diagnostics.py | modified |
| dev/tests/server/test_fakes.py | dev/tests/server/test_fakes.py | modified |
| dev/tests/server/test_http_body_budget.py | dev/tests/server/test_http_body_budget.py | modified |
| dev/tests/server/test_http_boundaries.py | dev/tests/server/test_http_boundaries.py | modified |
| dev/tests/server/test_http_transport.py | dev/tests/server/test_http_transport.py | modified |
| dev/tests/server/test_ignore_eos.py | dev/tests/server/test_ignore_eos.py | modified |
| dev/tests/server/test_json_codec.py | dev/tests/server/test_json_codec.py | unchanged |
| dev/tests/server/test_json_responses.py | dev/tests/server/test_json_responses.py | modified |
| dev/tests/server/test_judgments.py | dev/tests/server/test_judgments.py | modified |
| dev/tests/server/test_latency_metrics.py | dev/tests/server/test_latency_metrics.py | modified |
| dev/tests/server/test_lru_cache.py | dev/tests/server/test_lru_cache.py | unchanged |
| dev/tests/server/test_memory_release.py | dev/tests/server/test_memory_release.py | modified |
| dev/tests/server/test_native_backend.py | dev/tests/server/test_native_backend.py | modified |
| dev/tests/server/test_output_budget.py | dev/tests/server/test_output_budget.py | modified |
| dev/tests/server/test_output_validation.py | dev/tests/server/test_output_validation.py | modified |
| dev/tests/server/test_preparation.py | dev/tests/server/test_preparation.py | modified |
| dev/tests/server/test_prompt_progress.py | dev/tests/server/test_prompt_progress.py | modified |
| dev/tests/server/test_prompt_tokenization.py | dev/tests/server/test_prompt_tokenization.py | modified |
| dev/tests/server/test_prompt_tools.py | dev/tests/server/test_prompt_tools.py | modified |
| dev/tests/server/test_protocol_python.py | dev/tests/server/test_protocol_python.py | modified |
| dev/tests/server/test_protocol_recovery.py | dev/tests/server/test_protocol_recovery.py | modified |
| dev/tests/server/test_reasoning.py | dev/tests/server/test_reasoning.py | modified |
| dev/tests/server/test_request_contract.py | dev/tests/server/test_request_contract.py | modified |
| dev/tests/server/test_request_failures.py | dev/tests/server/test_request_failures.py | modified |
| dev/tests/server/test_request_lifetime.py | dev/tests/server/test_request_lifetime.py | modified |
| dev/tests/server/test_response_lifecycle.py | dev/tests/server/test_response_lifecycle.py | modified |
| dev/tests/server/test_response_timings.py | dev/tests/server/test_response_timings.py | modified |
| dev/tests/server/test_responses.py | dev/tests/server/test_responses.py | modified |
| dev/tests/server/test_runtime.py | dev/tests/server/test_runtime.py | modified |
| dev/tests/server/test_schema_fallback.py | dev/tests/server/test_schema_fallback.py | modified |
| dev/tests/server/test_schema_validator_cache.py | dev/tests/server/test_schema_validator_cache.py | unchanged |
| dev/tests/server/test_serve_record.py | dev/tests/server/test_serve_record.py | modified |
| dev/tests/server/test_status_contract.py | dev/tests/server/test_status_contract.py | modified |
| dev/tests/server/test_stream_keepalive.py | dev/tests/server/test_stream_keepalive.py | modified |
| dev/tests/server/test_structured_tools.py | dev/tests/server/test_structured_tools.py | modified |
| dev/tests/server/test_supervision.py | dev/tests/server/test_supervision.py | modified |
| dev/tests/server/test_text_completions.py | dev/tests/server/test_text_completions.py | modified |
| dev/tests/server/test_token_constraint.py | dev/tests/server/test_token_constraint.py | modified |
| dev/tests/server/test_tool_calls.py | dev/tests/server/test_tool_calls.py | modified |
| dev/tests/server/test_tool_schema_composition.py | dev/tests/server/test_tool_schema_composition.py | modified |
| dev/tests/server/test_tool_unicode.py | dev/tests/server/test_tool_unicode.py | modified |
| dev/tests/server/tool_output.py | dev/tests/tool_output.py | modified |
| install/__init__.py | install/__init__.py | unchanged |
| install/assembly.py | install/assembly.py | modified |
| runtime/AwakeClock.hpp | runtime/AwakeClock.hpp | unchanged |
| runtime/Checked.hpp | runtime/Checked.hpp | unchanged |
| runtime/InterruptedCall.hpp | runtime/InterruptedCall.hpp | unchanged |
| runtime/StderrLine.hpp | runtime/StderrLine.hpp | unchanged |
| runtime/Supervision.hpp | runtime/Supervision.hpp | unchanged |
| runtime/ane/Program.hpp | runtime/ane/Program.hpp | modified |
| runtime/ane/Program.mm | runtime/ane/Program.mm | modified |
| runtime/device/DeviceCapabilities.cpp | runtime/metal/DeviceCapabilities.cpp | modified |
| runtime/device/DeviceCapabilities.hpp | runtime/metal/DeviceCapabilities.hpp | modified |
| runtime/device/KernelCalibration.hpp | runtime/ops/KernelCalibration.hpp | modified |
| runtime/device/KernelSelection.cpp | runtime/ops/KernelSelection.cpp | modified |
| runtime/draft/DraftContextPlan.cpp | runtime/model/DraftContextPlan.cpp | unchanged |
| runtime/engine/Cache.cpp | runtime/engine/Cache.cpp | modified |
| runtime/engine/Cache.hpp | runtime/engine/Cache.hpp | modified |
| runtime/engine/CacheDirectory.cpp | runtime/engine/CacheDirectory.cpp | unchanged |
| runtime/engine/CacheDirectory.hpp | runtime/engine/CacheDirectory.hpp | unchanged |
| runtime/engine/CacheRecency.hpp | runtime/engine/CacheRecency.hpp | unchanged |
| runtime/engine/Capture.hpp | runtime/engine/Capture.hpp | unchanged |
| runtime/engine/DiskLabels.hpp | runtime/engine/DiskLabels.hpp | unchanged |
| runtime/engine/DiskSpace.cpp | runtime/engine/DiskSpace.cpp | unchanged |
| runtime/engine/DiskSpace.hpp | runtime/engine/DiskSpace.hpp | unchanged |
| runtime/engine/Engine.cpp | runtime/engine/Engine.cpp | modified |
| runtime/engine/Engine.hpp | runtime/engine/Engine.hpp | modified |
| runtime/engine/EngineAllocate.hpp | runtime/engine/EngineAllocate.hpp | modified |
| runtime/engine/EngineMemory.cpp | runtime/engine/EngineMemory.cpp | modified |
| runtime/engine/FdTransport.cpp | runtime/engine/FdTransport.cpp | unchanged |
| runtime/engine/FdTransport.hpp | runtime/engine/FdTransport.hpp | modified |
| runtime/engine/Json.hpp | runtime/engine/Json.hpp | unchanged |
| runtime/engine/KvCache.cpp | runtime/engine/KvCache.cpp | modified |
| runtime/engine/KvCache.hpp | runtime/engine/KvCache.hpp | modified |
| runtime/engine/KvPageTier.cpp | runtime/engine/KvPageTier.cpp | unchanged |
| runtime/engine/KvPageTier.hpp | runtime/engine/KvPageTier.hpp | unchanged |
| runtime/engine/KvPool.cpp | runtime/engine/KvPool.cpp | unchanged |
| runtime/engine/KvPool.hpp | runtime/engine/KvPool.hpp | unchanged |
| runtime/engine/KvTier.hpp | runtime/engine/KvTier.hpp | unchanged |
| runtime/engine/MemoryAudit.cpp | runtime/engine/MemoryAudit.cpp | modified |
| runtime/engine/MemoryAudit.hpp | runtime/engine/MemoryAudit.hpp | modified |
| runtime/engine/MemoryControl.cpp | runtime/engine/MemoryControl.cpp | unchanged |
| runtime/engine/MemoryControl.hpp | runtime/engine/MemoryControl.hpp | unchanged |
| runtime/engine/MemoryGovernor.cpp | runtime/engine/MemoryGovernor.cpp | modified |
| runtime/engine/MemoryGovernor.hpp | runtime/engine/MemoryGovernor.hpp | modified |
| runtime/engine/MemoryLedger.cpp | runtime/engine/MemoryLedger.cpp | modified |
| runtime/engine/MemoryLedger.hpp | runtime/engine/MemoryLedger.hpp | modified |
| runtime/engine/MemoryPlan.cpp | runtime/engine/MemoryPlan.cpp | modified |
| runtime/engine/MemoryPlan.hpp | runtime/engine/MemoryPlan.hpp | modified |
| runtime/engine/NativeRuntime.cpp | runtime/engine/NativeRuntime.cpp | modified |
| runtime/engine/NativeRuntime.hpp | runtime/engine/NativeRuntime.hpp | modified |
| runtime/engine/PassCommand.cpp | runtime/engine/PassCommand.cpp | modified |
| runtime/engine/PassCommand.hpp | runtime/engine/PassCommand.hpp | unchanged |
| runtime/engine/Protocol.cpp | runtime/engine/Protocol.cpp | modified |
| runtime/engine/Protocol.hpp | runtime/engine/Protocol.hpp | modified |
| runtime/engine/RecencyOrder.hpp | runtime/engine/RecencyOrder.hpp | unchanged |
| runtime/engine/ReclaimClass.hpp | runtime/engine/ReclaimClass.hpp | unchanged |
| runtime/engine/ReleasableMemory.hpp | runtime/engine/ReleasableMemory.hpp | unchanged |
| runtime/engine/RuntimeMetrics.hpp | runtime/engine/RuntimeMetrics.hpp | unchanged |
| runtime/engine/Scheduler.cpp | runtime/engine/Scheduler.cpp | modified |
| runtime/engine/Scheduler.hpp | runtime/engine/Scheduler.hpp | modified |
| runtime/engine/StateCache.cpp | runtime/engine/StateCache.cpp | unchanged |
| runtime/engine/StateCache.hpp | runtime/engine/StateCache.hpp | unchanged |
| runtime/engine/Status.cpp | runtime/engine/Status.cpp | modified |
| runtime/engine/Status.hpp | runtime/engine/Status.hpp | modified |
| runtime/engine/StreamedMemoryPlan.cpp | runtime/engine/StreamedMemoryPlan.cpp | modified |
| runtime/engine/StreamedMemoryPlan.hpp | runtime/engine/StreamedMemoryPlan.hpp | unchanged |
| runtime/engine/ThermalState.hpp | runtime/engine/ThermalState.hpp | unchanged |
| runtime/engine/ThermalState.mm | runtime/engine/ThermalState.mm | unchanged |
| runtime/engine/Types.hpp | runtime/engine/Types.hpp | modified |
| runtime/engine/WeightResidency.cpp | runtime/engine/WeightResidency.cpp | unchanged |
| runtime/engine/WeightResidency.hpp | runtime/engine/WeightResidency.hpp | unchanged |
| runtime/engine/WriteBehind.cpp | runtime/engine/WriteBehind.cpp | unchanged |
| runtime/engine/WriteBehind.hpp | runtime/engine/WriteBehind.hpp | unchanged |
| runtime/hy4/Runtime.cpp | runtime/model/Runtime.cpp | modified |
| runtime/hy4/Runtime.hpp | runtime/model/Runtime.hpp | modified |
| runtime/main.mm | runtime/main.mm | modified |
| runtime/metal/Allocation.hpp | runtime/metal/Allocation.hpp | unchanged |
| runtime/metal/BackendInstrumentation.hpp | runtime/metal/BackendInstrumentation.hpp | modified |
| runtime/metal/CommandGraph.hpp | runtime/metal/CommandGraph.hpp | modified |
| runtime/metal/CommandWatchdog.hpp | runtime/metal/CommandWatchdog.hpp | unchanged |
| runtime/metal/MetalBackend.hpp | runtime/metal/MetalBackend.hpp | modified |
| runtime/metal/MetalBackend.mm | runtime/metal/MetalBackend.mm | modified |
| runtime/metal/Residency.hpp | runtime/metal/Residency.hpp | unchanged |
| runtime/metal/abi/ExecutionGeometry.h | runtime/metal/abi/ExecutionGeometry.h | modified |
| runtime/metal/abi/KvExtent.h | runtime/metal/abi/KvExtent.h | modified |
| runtime/metal/abi/MoE.h | runtime/metal/abi/MoE.h | modified |
| runtime/metal/abi/PagedAttention.h | runtime/metal/abi/PagedAttention.h | unchanged |
| runtime/metal/abi/StateCodec.h | runtime/metal/abi/StateCodec.h | modified |
| runtime/metal/abi/VerifyTree.h | runtime/metal/abi/VerifyTree.h | modified |
| runtime/metal/kernels/common/kv_extent.h | runtime/metal/kernels/common/kv_extent.h | unchanged |
| runtime/metal/kernels/common/kv_paging.h | runtime/metal/kernels/common/kv_paging.h | unchanged |
| runtime/metal/kernels/common/lane_bindings.h | runtime/metal/kernels/common/lane_bindings.h | unchanged |
| runtime/metal/kernels/host_step.metal | runtime/metal/kernels/host_step.metal | unchanged |
| runtime/metal/kernels/shared/kv_stage.metal | runtime/metal/kernels/shared/kv_stage.metal | unchanged |
| runtime/metal/kernels/shared/residency.metal | runtime/metal/kernels/shared/residency.metal | unchanged |
| runtime/metal/kernels/shared/state_codec.metal | runtime/metal/kernels/shared/state_codec.metal | modified |
| runtime/model/CommandCost.hpp | runtime/model/CommandCost.hpp | modified |
| runtime/model/Crc32c.hpp | runtime/model/Crc32c.hpp | unchanged |
| runtime/model/ElasticPool.hpp | runtime/model/ElasticPool.hpp | modified |
| runtime/model/ExpertChunkLayout.hpp | runtime/model/ExpertChunkLayout.hpp | unchanged |
| runtime/model/ExpertStoreStats.hpp | runtime/model/ExpertStoreStats.hpp | modified |
| runtime/model/KvBlockCache.cpp | runtime/model/KvBlockCache.cpp | unchanged |
| runtime/model/KvBlockCache.hpp | runtime/model/KvBlockCache.hpp | modified |
| runtime/model/KvCopyRead.cpp | runtime/model/KvCopyRead.cpp | unchanged |
| runtime/model/KvCopyRead.hpp | runtime/model/KvCopyRead.hpp | unchanged |
| runtime/model/KvHistoryStream.cpp | runtime/model/KvHistoryStream.cpp | unchanged |
| runtime/model/KvHistoryStream.hpp | runtime/model/KvHistoryStream.hpp | unchanged |
| runtime/model/KvReadStats.hpp | runtime/model/KvReadStats.hpp | unchanged |
| runtime/model/LatencyHistogram.hpp | runtime/model/LatencyHistogram.hpp | unchanged |
| runtime/model/Model.hpp | runtime/model/Model.hpp | modified |
| runtime/model/RopeScaling.hpp | runtime/model/RopeScaling.hpp | modified |
| runtime/model/SlotFile.cpp | runtime/model/SlotFile.cpp | modified |
| runtime/model/SlotFile.hpp | runtime/model/SlotFile.hpp | unchanged |
| runtime/model/SlotRecycler.cpp | runtime/model/SlotRecycler.cpp | modified |
| runtime/model/SlotRecycler.hpp | runtime/model/SlotRecycler.hpp | modified |
| runtime/model/SparseRowStore.cpp | runtime/model/SparseRowStore.cpp | modified; stage and prefetch from commit `9b9c018` |
| runtime/model/SparseRowStore.hpp | runtime/model/SparseRowStore.hpp | modified; stage and prefetch from commit `9b9c018` |
| runtime/model/SpilledKvReads.cpp | runtime/model/SpilledKvReads.cpp | unchanged |
| runtime/model/SpilledKvReads.hpp | runtime/model/SpilledKvReads.hpp | unchanged |
| runtime/model/SsdReaders.cpp | runtime/model/SsdReaders.cpp | modified |
| runtime/model/SsdReaders.hpp | runtime/model/SsdReaders.hpp | modified |
| runtime/model/StateTransfer.hpp | runtime/model/StateTransfer.hpp | unchanged |
| runtime/model/WeightLayout.hpp | runtime/model/WeightLayout.hpp | modified |
| runtime/model/WeightMemory.hpp | runtime/model/WeightMemory.hpp | unchanged |
| runtime/model/WeightSource.cpp | runtime/model/WeightSource.cpp | unchanged |
| runtime/model/WeightSource.hpp | runtime/model/WeightSource.hpp | unchanged |
| runtime/model/WorkFormulas.hpp | runtime/model/WorkFormulas.hpp | modified |
| runtime/ops/BufferExtent.hpp | runtime/ops/BufferExtent.hpp | unchanged |
| runtime/ops/ExecutionPlans.hpp | runtime/ops/ExecutionPlans.hpp | modified |
| runtime/ops/KvSlotFormat.cpp | runtime/ops/KvSlotFormat.cpp | unchanged |
| runtime/ops/KvSlotFormat.hpp | runtime/ops/KvSlotFormat.hpp | unchanged |
| runtime/ops/LaneRows.hpp | runtime/ops/LaneRows.hpp | modified |
| runtime/ops/PageStorage.cpp | runtime/ops/PageStorage.cpp | modified |
| runtime/ops/PageStorage.hpp | runtime/ops/PageStorage.hpp | modified |
| runtime/ops/PagedAttention.cpp | runtime/ops/PagedAttention.cpp | modified |
| runtime/ops/PagedAttention.hpp | runtime/ops/PagedAttention.hpp | modified |
| runtime/ops/PagedKv.hpp | runtime/ops/PagedKv.hpp | modified |
| server/__init__.py | server/__init__.py | unchanged |
| server/backend.py | server/backend.py | modified |
| server/chat_format.py | server/chat_format.py | modified |
| server/chat_messages.py | server/chat_messages.py | modified |
| server/chat_templates.py | server/chat_templates.py | modified |
| server/connections.py | server/connections.py | modified |
| server/constraints.py | server/constraints.py | modified |
| server/crash_trace.py | server/crash_trace.py | modified |
| server/diagnostics.py | server/diagnostics.py | unchanged |
| server/dialects/__init__.py | server/dialects/__init__.py | unchanged |
| server/dialects/anthropic.py | server/dialects/anthropic.py | modified |
| server/dialects/openai.py | server/dialects/openai.py | unchanged |
| server/dialects/responses.py | server/dialects/responses.py | modified |
| server/dialects/scoring.py | server/dialects/scoring.py | modified |
| server/errors.py | server/errors.py | modified |
| server/frontend.py | server/frontend.py | modified |
| server/http_security.py | server/http_security.py | unchanged |
| server/json_codec.py | server/json_codec.py | unchanged |
| server/latency.py | server/latency.py | modified |
| server/lru.py | server/lru.py | unchanged |
| server/metrics.py | server/metrics.py | modified |
| server/origins.py | server/origins.py | unchanged |
| server/output.py | server/output.py | modified |
| server/protocol.py | server/protocol.py | modified |
| server/request_fields.py | server/request_fields.py | unchanged |
| server/runtime.py | server/runtime.py | modified |
| server/schema_validation.py | server/schema_validation.py | unchanged |
| server/serve_options.py | server/serve_options.py | modified |
| server/serve_record.py | server/serve_record.py | unchanged |
| server/server.py | server/server.py | modified |
| server/supervision.py | server/supervision.py | modified |
| server/thinking.py | server/thinking.py | unchanged |
| server/tokenization.py | server/tokenization.py | modified |
| server/tool_schema.py | server/tool_schema.py | modified |
| server/unix_socket.py | server/unix_socket.py | unchanged |

`runtime/ops/LaneBindings.hpp` comes from the Splash fork at `1e036338` under the same license.

# Files with parts adapted from Sushi

Sushi (https://github.com/beamivalice/sushi, release 1.9.3) is licensed under the MIT License. Several of these kernels follow
the arithmetic order of MLX (https://github.com/ml-explore/mlx, MIT License), as Sushi does. Both texts are in
THIRD_PARTY_NOTICES.

| File in this engine | Adapted part |
|---|---|
| runtime/metal/kernels/hy4/codes.h | reading and decoding a tile of weights, code constants |
| runtime/metal/kernels/hy4/prefill_range.metal | the range attention kernel (`hy4_attn.zig`) |
| runtime/metal/kernels/hy4/reference.metal | norm, hyper-connection and row products (`hy4_norm.zig`, `hy4_hc.zig`, `hc_kernels.zig`, `hy4_row.zig`) |
| runtime/metal/kernels/hy4/short_attention.metal | the short causal attention path |
| runtime/metal/kernels/hy4/streams.metal | the hyper-connections of a prompt pass (`hy4_hc.zig`, `hc_kernels.zig`) |
| runtime/metal/kernels/hy4/wide_attention.metal | the wide prefill tiles (`hy4_absorb.zig`) |
| runtime/metal/kernels/hy4/hy4_core.metal | writing the latent and range keys |
| runtime/metal/kernels/hy4/hy4.metal | the order of trellis positions in a tile |
| runtime/metal/kernels/w/hy4cd_trunk.metal | the gated activation (`hy4_chain.zig`), fragment coordinates (`exl3/project_rows.zig`), code constants |
| runtime/metal/kernels/w/hy4cd_experts.metal | the relaxed partial-sum pattern (`hy4_hc.zig`), code constants |
| runtime/metal/MetalBackend.mm | how the kernel libraries are compiled at load |
| runtime/draft/AdaptiveChooser.hpp | the clamp and probe-period rules of the drafting gate |
| runtime/device/WeightPolicy.hpp | expert reduction and readout choices |
| runtime/hy4/Target.cpp | short attention product order |
| runtime/hy4/Target.hpp | short attention reduction layout |
| runtime/hy4/Weights.cpp | masked router bias |

# Files after an idea of Magnitude

Magnitude (https://github.com/magnitudedev/magnitude, seen at commit `35bf5b1f`) is licensed under the Apache License 2.0 (see LICENSE
and THIRD_PARTY_NOTICES). Its token packing puts the whole-number inputs of two tokens in one FP32 operand, so that a multiply-add
does two products. These files use the idea. Their code was written for this engine and contains none of Magnitude's.

| File in this engine | Packed |
|---|---|
| runtime/metal/kernels/hy4/pack.h | the operands, their sums and the parts of the sums |
| runtime/metal/kernels/hy4/picked.metal | two heads of a query, then two heads' probabilities |
| runtime/metal/kernels/hy4/window.h | two rows of the queries that a prompt's attention takes |
| runtime/metal/kernels/hy4/window.metal | two rows' probabilities |
| runtime/metal/kernels/w/hy4cd_experts.metal | two rows of an expert's inputs |
| runtime/metal/kernels/w/hy4cd_trunk.metal | two rows of a prompt pass's inputs |
