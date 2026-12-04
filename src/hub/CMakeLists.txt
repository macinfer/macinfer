# Model downloads from Hugging Face for `macinfer pull` (ADR-087): the Hub API, checksums,
# resumable downloads and the catalog of short names.
target_sources(macinfer_engine PRIVATE
  catalog.cpp
  digest.cpp
  http.cpp
  hub_api.cpp
  pull.cpp
)
