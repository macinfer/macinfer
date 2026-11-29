# The local server of `macinfer serve`: the Anthropic Messages API for DeepSeek-V4, and a copy
# of it for Inkling-2-Mini in inkling2/ (milestone 10).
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
)
