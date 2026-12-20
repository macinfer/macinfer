# Generation: the token loop and the stop tokens (milestone 3).
target_sources(macinfer_engine PRIVATE
  generate.cpp
  generation_config.cpp
  greedy_gate.cpp
  session.cpp
  conversation.cpp
  inkling2_conversation.cpp
  qwen4_conversation.cpp
  glm5_next_conversation.cpp
  gemma4_conversation.cpp
  mistral5_conversation.cpp
  prefix_state.cpp
  state_slots.cpp
)
