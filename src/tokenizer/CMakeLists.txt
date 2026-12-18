# Tokenizer: pre-split, byte-level BPE, the harmony chat format of gpt-oss (milestone 2) and
# the chat formats of DeepSeek-V4 and Inkling-2-Mini.
target_sources(macinfer_engine PRIVATE
  pre_split.cpp
  hash_tables.cpp
  bpe.cpp
  stream_decoder.cpp
  harmony_parser.cpp
  chat_format.cpp
  python_json.cpp
  deepseek_chat.cpp
  deepseek_parser.cpp
  inkling2_chat.cpp
  inkling2_parser.cpp
  qwen4_chat.cpp
  qwen4_parser.cpp
  glm5_next_chat.cpp
  glm5_next_parser.cpp
  gemma4_chat.cpp
  gemma4_parser.cpp
  mistral5_chat.cpp
  mistral5_parser.cpp
)
