# ADR-088: `macinfer models` shows each folder on the SSD, and `macinfer rm` deletes one

Date: 2026-12-04
Status: Accepted

## Context

`macinfer pull` ([ADR-087](ADR-087-macinfer-pull.md)) fills a models folder, by default `~/.macinfer/models`. Before this change, no command showed how much space each model folder took, and no command deleted one. A model folder holds the checkpoint as Hugging Face stores it, and in `macinfer/` the repack that the runners read. So it takes about twice the size of the checkpoint. A user with a full SSD needs the size of each folder and a safe way to delete one.

Ollama shows the shape that users expect: `ollama list` and `ollama rm <name>`. On 2026-12-04 the owner asked for a list command and a delete command.

`macinfer models` ([ADR-062](ADR-062-macinfer-serve.md), amended on 2026-11-29) already lists the model folders: id, family, serve, repacked and the longest context. A second list command shows the same folders under a new name.

Facts from the code on 2026-12-04:

- The runners read the weights only from `macinfer/`: `fixed.safetensors`, `experts.bin` and, for DeepSeek-V4, `predictor.safetensors`. From the model folder they read `config.json`, the tokenizer and other small files.
- A pull that stops leaves `<name>.part` files. The next pull continues them.
- The record `.macinfer-pull.json` of a pull holds the repo and the commit.

## Decision

1. No new list command. `macinfer models` gets three facts for each folder: its size, its state and its source. The table has the columns id, family, serve, state, size, max context and source. After the table, a line gives the total size and the number of folders. `--json` adds `state`, `bytes`, `repo` and `commit` to each model. The field `repacked` stays, so an app that reads it keeps working.
2. The size is the sum of the regular files in the folder and its subfolders. The count does not follow links inside the folder: a link costs no space, its removal frees none, and the count of a link to a parent folder never ends. A link to a whole model folder, as in the `models/` folder of a worktree, shows the files of the folder that it names. The count reads no file contents.
3. The state is the first of these that applies:
   - `download stopped`: the folder holds a `*.part` file.
   - `not repacked`: the folder has no complete repack (`experts::is_repacked()`).
   - `repack due`: `config.json`, `model.safetensors.index.json` or a weight file that the index lists is newer than `macinfer/experts.json`. Without an index, the weight files are the `.safetensors` files at the top of the folder, as in `macinfer pull`.
   - `ready`: none of these.

   A missing weight file does not make the repack due, because the runners read the weights only from the repack. The files in `macinfer/` and weight files that the index does not list, such as `original/` in gpt-oss-20b, are not inputs of the repack. After the table, each folder that is not ready gets one line with the command for that folder. The command is `run macinfer-repack <folder>`, or `run the same macinfer pull again` for a stopped download.
4. `macinfer info` prints the same state and the same command in a `state:` line. Before this change, it printed `run macinfer-repack <dir>` for every folder without `experts.json`, also for a stopped download. It also showed a repack that was older than new weights as current.
5. The source is the repo and the commit from `.macinfer-pull.json`. The table shows `<repo>@<first 7 characters of the commit>`. A folder from `hf download` has no source, and the table shows `-`.
6. `macinfer rm <model> [--dir <models_dir>] [--yes]` deletes one model folder in the models folder. It finds the models folder as `pull` and `models` do: `--dir`, else `MACINFER_MODELS_DIR`, else `~/.macinfer/models`. `<model>` is the id that `macinfer models` shows, a short name of the catalog, or a Hugging Face repo id. A repo id names the folder that `pull` makes for it, the repo name in lowercase.
7. The name never leaves the models folder. A path, a hidden name, `.`, `..` and a revision give exit code 2. `models/gpt-oss-20b` is a valid repo id. So when a text with `/` is an existing path, rm gives exit code 2 and the message "is a path".
8. The folder must look like a model folder. It holds `config.json`, `.macinfer-pull.json`, `macinfer/experts.json` or a part file at its top. So a wrong `--dir` never deletes a folder of the user's documents, and a pull that stopped early can still be deleted.
9. rm asks `delete <path> (<size>)? [y/N]`. Only `y` or `yes`, without case, deletes. Any other answer prints `nothing deleted` and gives exit code 1. When stdin is not a terminal, nobody can answer, so rm needs `--yes`. Without it, rm gives exit code 2 and does not wait.
10. When the entry in the models folder is a link, rm deletes only the link and says that the files of its target stay. A link that names nothing can be deleted too.
11. The removal does not follow links inside the folder. When a file cannot be deleted, the error names the folder, and the files that were not deleted yet stay. A second rm continues.
12. The code is `src/hub/model_store.{hpp,cpp}`. `is_repack_input()`, `repack_time()` and `size_text()` moved there from `pull.cpp`, so `pull` and `models` share them. `server::ModelFolder` holds a `hub::FolderDisk`.

## Alternatives Considered

- `macinfer list` as a second name of `macinfer models`. Two names for one output make docs and apps mix them.
- rm with a path. A wrong path can delete any folder. The id that `macinfer models` shows names only folders inside the models folder.
- A move to the Trash instead of a deletion. The bytes stay on the SSD until the user empties the Trash, so the space is not free. It also needs Objective-C++ for `NSFileManager`. The question before the deletion and the check of the folder cover mistakes, and a pull can download the folder again.
- Delete the slot folder of `macinfer serve` for the model too (`~/Library/Caches/macinfer/slots/`). Its name comes from `config.json` and the repack files, so rm must copy that logic. The slot folders have their own limit (`--slot-gb`) and live in a cache folder that macOS can clear. A later change can add it.
- Refuse while `macinfer serve` has the model loaded. When a process holds a file open, macOS keeps the file until the process closes it. So the server keeps working, and the space is free when it stops. A check needs the control API of a server on any port.
- Delete only the checkpoint after the repack. The runners read the weights only from the repack, so this can save about half of each folder. It needs a check of every command that opens the checkpoint, such as `info`, `plan` and the quality tests. It also needs a pull that does not download the checkpoint again. A later ADR can decide it.

## Consequences

Measured on 2026-12-04 on the M5 Pro (24 GB, macOS 27.2.1, Xcode 27.3 beta 2), release build, with `macinfer models --dir <models folder>`:

| Folder | State | Size |
| --- | --- | --- |
| deepseek-v4-flash-0731 | ready | 323.0 GB |
| gpt-oss-20b | ready | 27.6 GB |
| inkling-2-mini | ready | 39.1 GB |

The command took 0.22 s for 389.7 GB in 3 folders. No test deleted a real model folder.

- An app that reads `macinfer models --json` gets the new fields, and the old fields keep their meaning. The table has the column `state` in place of `repacked`.
- The tests of rm answer its question through a pseudo-terminal. Every test of the command line now gives the program `/dev/null` as stdin, so no test waits for the terminal that runs ctest.
- The README and the design doc name both commands next to `macinfer pull`.
