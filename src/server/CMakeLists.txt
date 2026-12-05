# The local server of `macinfer serve`: the Anthropic Messages API for DeepSeek-V4, a copy of
# it for Inkling-2-Mini in inkling2/ (milestone 10), and the shared server in shared/ with the
# Qwen 4 format in qwen4/ (milestone 11).
target_sources(macinfer_engine PRIVATE
  anthropic.cpp
  answers.cpp
  catalog.cpp
  control.cpp
  engine.cpp
  http.cpp
  serve.cpp
  status.cpp

  inkling2/request.cpp
  inkling2/answers.cpp
  inkling2/control.cpp
  inkling2/engine.cpp
  inkling2/http.cpp
  inkling2/serve.cpp

  shared/request.cpp
  shared/answers.cpp
  shared/control.cpp
  shared/engine.cpp
  shared/http.cpp
  shared/serve.cpp

  qwen4/format.cpp
)
