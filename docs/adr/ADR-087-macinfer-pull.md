# ADR-087: `macinfer pull` downloads, checks and repacks a model

Date: 2026-12-03
Status: Accepted

## Context

Before this change, a new user ran three manual steps after `brew install`. They downloaded a checkpoint with `uvx --from huggingface_hub hf download`, made sure that the SSD had space for the checkpoint and the repack, and ran `macinfer-repack`. The first step needs Python and `uv` for one command. A missing or broken file showed up only in the repack, after a download of up to 167 GB.

Ollama shows the shape that users expect: `ollama pull <name>` and then `ollama run <name>`. The owner asked for a pull command from Hugging Face or other free platforms.

Facts from the Hugging Face Hub API, read on 2026-12-03:

- `GET /api/models/<repo>/revision/<revision>` gives the commit of a branch, the license of the model card, and whether the repo is gated (each user must accept its terms).
- `GET /api/models/<repo>/tree/<commit>?recursive=true` lists every file with its size. A large file, stored through Git LFS or Xet, also has the SHA-256 of its bytes. A small file has its git object id, the SHA-1 of `blob <size>\0` and its bytes.
- `GET /<repo>/resolve/<commit>/<path>` answers with a redirect. A small file redirects on the same host. A large file redirects to a storage host, and the storage host honors HTTP Range requests.
- The three repos that MacInfer runs are open. DeepSeek-V4-Flash-0731 has the MIT license and no gate.

The repos hold files that MacInfer never reads:

| Repo | Files | Repo size | Files that MacInfer reads | Unused weight files |
| --- | --- | --- | --- | --- |
| `openai/gpt-oss-20b` | 18 | 41.3 GB | 13.8 GB | `metal/model.bin` (13.75 GB) and `original/model.safetensors` (13.76 GB), copies for other engines |
| `thinkingmachines/Inkling-2-Mini` | 15 | 20.2 GB | 19.6 GB | `mtp.safetensors` (0.64 GB), the drafter, which the index does not list |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 74 | 166.9 GB | 166.9 GB | none: the `mtp.*` tensors share shards 46 to 48 with other tensors |

Other platforms:

- The Ollama registry and the LM Studio hub serve GGUF and MLX conversions. These files are re-quantized or laid out again. MacInfer runs only the official weights (no re-quantization), so it cannot read them.
- ModelScope mirrors the DeepSeek repos, but its API is different from the Hub API.
- Mirrors of Hugging Face, for example hf-mirror.com, serve the Hub API. The Python library `huggingface_hub` reads their address from `HF_ENDPOINT`.

## Decision

1. `macinfer pull <model>` downloads a model folder, checks it, and runs `macinfer-repack`. `<model>` is a short name of a built-in catalog (`gpt-oss-20b`, `inkling-2-mini`, `deepseek-v4-flash-0731`), or a repo id `owner/name[@revision]`. Without a model, the command lists the catalog.
2. Each catalog entry pins the commit that MacInfer was tested with. A repo id of a catalog model without a revision gets the pinned commit too. Any other repo id gets the newest commit of `main`. A pull reads every file at one commit, because a branch can move during a download of hours.
3. Pull reads `config.json` first. If its `model_type` is not `gpt_oss`, `deepseek_v4` or `inkling2_loop`, pull stops before the first large file (`model_family_from_config()`).
4. Pull skips the weight files that the engine never reads: weight files that `model.safetensors.index.json` does not list. Without an index, it keeps the `.safetensors` files at the top of the repo, the files that `Checkpoint::open()` reads. Every other file stays. For gpt-oss-20b this saves 27.5 GB of the 41.3 GB.
5. Pull makes sure that the SSD has space for the download and the repack, plus a margin of 1% and at least 1 GB. The repack estimate is the sum of the `.safetensors` files. If the folder has no current repack, or if a file that the repack reads will change, the repack counts. `macinfer-repack` writes its new files next to the old ones before it renames them. The sums of sizes saturate instead of wrapping around. If macOS cannot report the free space, the pull stops with an error.
6. Each file downloads into `<name>.part`. After a break, the next pull continues at the end of the part file with a Range request. If the server ignores the range, the file starts again at byte 0. When the size and checksum of a file match the file list, the file gets its final name. A wrong checksum deletes the part file, and the next try starts at byte 0. A part file that already holds every byte, from a pull that stopped before the rename, goes to the checksum without a request. An HTTP 416 answer deletes the part file, and the next try starts at byte 0.
7. A network failure, HTTP 408, 429 or 5xx gets up to 5 tries per file, with waits of 1, 2, 4 and 8 seconds. Four files download at the same time (`--jobs`). Small files go first, so `config.json` and the tokenizer arrive early.
8. Pull writes `.macinfer-pull.json` into the folder: the repo, the commit, and the size, checksum and file time of each checked file. If the size and time of a recorded file did not change, a later pull trusts the file. So a second pull of DeepSeek-V4-Flash reads nothing. `--verify` reads every file again. A file that is there but is not in the record gets a check, so a folder from `hf download` needs no new download.
9. If the folder has no complete repack, or if a `.safetensors` file, the index or `config.json` is newer than `macinfer/experts.json`, the repack is due and runs. `macinfer-repack` writes `experts.json` last, so a repack that stopped early, or a pull with `--no-repack` after new weights, leaves an older `experts.json`, and every later pull still repacks. A repack that the user ran by hand counts. If the repack fails or stops, `macinfer pull` deletes `macinfer/experts.json`, so the folder counts as not repacked. `--no-repack` leaves it for later and prints the command. Pull finds `macinfer-repack` through `MACINFER_REPACK`, next to `macinfer` (the install and Homebrew layout), in the build folder, or in the `PATH`.
10. The folder of model folders is `--dir`, else `MACINFER_MODELS_DIR`, else `~/.macinfer/models`. If the default folder exists, `macinfer models` lists it too.
11. `HF_TOKEN` (or the token file of `hf auth login`) gives a token for gated and private repos. libcurl sends it only to the host and port of the first URL, so the storage host of a redirect never gets it. `HF_ENDPOINT` names a mirror, and it must use HTTPS. Plain HTTP works only for 127.0.0.1, localhost and `[::1]`, so a token never crosses the network as clear text. A Hub answer of 401 or 403 explains both.
12. The code is a new folder, `src/hub/`: `http` (libcurl), `digest` (CommonCrypto SHA-256 and git SHA-1), `hub_api` (the three routes and their parsers), `catalog` and `pull`. libcurl and CommonCrypto ship with macOS, so the build gets no new dependency.
13. A repo controls its file names. Pull refuses a repo id or a file path that points outside the models folder: an absolute path, `..`, `.`, an empty part or a backslash. It also refuses, without case, a path that ends in `.part`, the top-level `macinfer` folder of the repack, the record and its temporary file, and two paths that differ only in case. A macOS volume usually ignores case, so two such paths are one file, and two downloads would write it at the same time. The parser reads each JSON field with a type check, so a malformed list gives an error, not a crash, and a file size above 1 PB is an error.

## Alternatives Considered

- Keep `hf download` in the README. It needs Python and `uv`, downloads 27.5 GB of unused files for gpt-oss-20b by default, and checks nothing before the repack.
- A Python tool around `huggingface_hub`. It gives the Xet client for free, but Homebrew users then need Python for one command. The engine is one C++ program.
- The HTTPS client of cpp-httplib. It needs OpenSSL, and macOS does not ship it. NSURLSession works too, but needs Objective-C++ for a task that libcurl does with a C API.
- Any repo without a family check. Most repos on the Hub are models that MacInfer cannot run. A clear error before the download is better than a failed repack after it.
- The Ollama registry or the LM Studio hub. Their files are conversions, and MacInfer runs only the official weights.
- ModelScope. Its API is different, and the Hub mirrors through `HF_ENDPOINT` cover the same need for now.
- Parallel ranges within one file. They can be faster for a model of one large file, such as Inkling-2-Mini. They also need a record of finished ranges and a second read for the checksum. One stream per file keeps the checksum in the same pass as the download. If one stream proves slow, a later ADR can add ranges.

## Consequences

Measured on 2026-12-03 on the M5 Pro (24 GB, macOS 27.2.1, Xcode 27.3 beta 2), release build, against huggingface.co. Each pull went into a folder that `hf download` had filled earlier:

| Model | Files checked | Checked bytes | Time of the whole pull | Downloaded |
| --- | --- | --- | --- | --- |
| gpt-oss-20b | 10 | 13.8 GB | 3.3 s | 6 small files that were missing |
| Inkling-2-Mini | 13 | 19.6 GB | 8.6 s | `README.md`, which the repo changed |
| DeepSeek-V4-Flash-0731 | 74 | 166.9 GB | 19 s | nothing |

Every checksum matched the pinned commit. The DeepSeek check read about 8.8 GB/s with 4 files at once. A second pull of each folder read nothing and took less than 1 s. No test downloaded weights, so this ADR has no measured download speed.

- The start is two commands after `brew install`: `macinfer pull inkling-2-mini` and `macinfer chat ~/.macinfer/models/inkling-2-mini`.
- A new model family needs its `model_type` in `model_family_from_config()` and an entry in the catalog. A new tested commit of a model moves its pin in `src/hub/catalog.cpp`.
- The README quick start and the project page keep the `hf download` steps until a Homebrew release ships `macinfer pull`.
- `macinfer chat` and the other commands still take a folder path. A later change can let them take a catalog name and find it in the models folder.
