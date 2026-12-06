# Model downloads from Hugging Face for `macinfer pull` (ADR-087): the Hub API, checksums,
# resumable downloads and the catalog of short names. Also the model folders on the SSD, for
# `macinfer models` and `macinfer rm` (ADR-088).
target_sources(macinfer_engine PRIVATE
  catalog.cpp
  digest.cpp
  http.cpp
  hub_api.cpp
  model_store.cpp
  pull.cpp
)
