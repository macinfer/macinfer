# The local server of `macinfer serve` (design doc: Architecture; `macinfer serve`): one shared
# server in shared/ for every model family, with the Anthropic Messages API and the OpenAI Chat
# Completions and Responses APIs (ADR-089, ADR-090, ADR-093), and the format of each family in
# deepseek_v4/, inkling2/ and qwen4/.
target_sources(macinfer_engine PRIVATE
  anthropic.cpp
  catalog.cpp
  openai.cpp
  responses.cpp
  status.cpp

  shared/request.cpp
  shared/answers.cpp
  shared/control.cpp
  shared/engine.cpp
  shared/http.cpp
  shared/serve.cpp

  deepseek_v4/format.cpp
  inkling2/format.cpp
  qwen4/format.cpp
  glm5_next/format.cpp
  gemma4/format.cpp
  mistral5/format.cpp
)
