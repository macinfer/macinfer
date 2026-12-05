# Expert store: file format, repack, table, cache policy, slot pool, reader, store, prefetch
# (milestones 2, 5 and 6), and the grouping of a prefill pass's tokens by expert (milestone 7).
target_sources(macinfer_engine PRIVATE
  expert_file.cpp
  repack.cpp
  expert_table.cpp
  cache_policy.cpp
  slot_pool.cpp
  reader.cpp
  expert_store.cpp
  prefetcher.cpp
  memory_watch.cpp
  cache_watch.cpp
  routing_trace.cpp
  cache_simulator.cpp
  token_groups.cpp
)
