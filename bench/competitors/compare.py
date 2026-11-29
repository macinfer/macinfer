"""Compares MacInfer with llama.cpp, MLX and Ollama on gpt-oss-20b.

Design doc: Benchmark against other engines (scenarios 1 and 2, "Metrics", "Rules"). ADR-035.

    uv run bench/competitors/compare.py --out bench/results/<folder> [--runs 5]
        [--engines macinfer,llama,mlx,ollama] [--macinfer-cache-gb 0,2,4]

Scenario 1 runs every engine with the whole model in RAM. Scenario 2 runs MacInfer with a
2 GB and a 4 GB expert cache. Each engine gets these measurements, each one --runs times:

    decode   tokens/s for 256 new tokens after the 32-token prompt, as the engine reports it
    prefill  prompt tokens/s on bench/prompts/p1024.txt and p8192.txt, as raw text
    first    seconds from the start of the engine's process to its exit after one new token,
             for p1024.txt as raw text. "warm": the weight files are in the macOS file cache.
             "cold": bench_file_cache --drop removed them from it first. For Ollama, the
             server keeps running and the time runs from the request with the model unloaded.
    memory   the largest resident set of the engine process during the decode runs

The summary gives the median, the minimum and the maximum of each measurement. Run it on the
power adapter with no other apps. The script needs the release build of MacInfer, the other
engines on the PATH (llama-bench, llama-completion, mlx_lm.benchmark, mlx_lm.generate, ollama
serve) and their model files (see bench/README.md).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "bench" / "prompts"
MACINFER = ROOT / "build" / "release" / "src" / "cli" / "macinfer"
FILE_CACHE = ROOT / "build" / "release" / "bench" / "bench_file_cache"
MODEL = ROOT / "models" / "gpt-oss-20b"
GGUF = ROOT / "models" / "competitors" / "gguf" / "gpt-oss-20b-MXFP4.gguf"
MLX_MODEL = ROOT / "models" / "competitors" / "mlx-gpt-oss-20b-mxfp4-bf16"
OLLAMA_MODEL = "gpt-oss:20b"
OLLAMA_URL = "http://127.0.0.1:11434"
# MacInfer's fixed date and effort, as in the greedy gate (ADR-018, ADR-033).
DATE = "2026-11-16"
EFFORT = "low"


class Recorder:
    """Keeps every sample and the raw output of every run."""

    def __init__(self, out: Path):
        self.out = out
        (out / "raw").mkdir(parents=True, exist_ok=True)
        self.samples: dict[str, dict[str, list[float]]] = {}
        self.notes: dict[str, list[str]] = {}

    def add(self, engine: str, metric: str, value: float) -> None:
        self.samples.setdefault(engine, {}).setdefault(metric, []).append(value)
        print(f"  {engine} {metric}: {value:.3f}", flush=True)

    def note(self, engine: str, text: str) -> None:
        self.notes.setdefault(engine, []).append(text)

    def raw(self, name: str, text: str) -> None:
        (self.out / "raw" / name).write_text(text, encoding="utf-8")


def run(cmd: list[str], *, stdin: str | None = None, timed: bool = False) -> tuple[str, str, float]:
    """Runs a command and returns stdout, stderr and the wall time in seconds. With timed,
    /usr/bin/time -l wraps it, so stderr ends with the process's resource use."""
    if timed:
        cmd = ["/usr/bin/time", "-l", *cmd]
    start = time.perf_counter()
    done = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=ROOT)
    seconds = time.perf_counter() - start
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({done.returncode}):\n{done.stderr[-2000:]}")
    return done.stdout, done.stderr, seconds


def max_rss_gb(time_stderr: str) -> float:
    match = re.search(r"(\d+)\s+maximum resident set size", time_stderr)
    return int(match.group(1)) / 1e9 if match else float("nan")


def peak_footprint_gb(time_stderr: str) -> float:
    """macOS counts GPU allocations of the process in its memory footprint, but a file that
    the process maps only in its resident set. So the summary gives both."""
    match = re.search(r"(\d+)\s+peak memory footprint", time_stderr)
    return int(match.group(1)) / 1e9 if match else float("nan")


def drop_from_file_cache(files: list[Path]) -> None:
    run([str(FILE_CACHE), "--drop", *[str(f) for f in files]])


# MacInfer -----------------------------------------------------------------------------------


def macinfer(rec: Recorder, runs: int, cache_gb: float) -> None:
    name = "macinfer" if cache_gb == 0 else f"macinfer-{cache_gb:g}gb"
    base = [str(MACINFER), "generate", str(MODEL), "--temperature", "0", "--context", "9216"]
    if cache_gb > 0:
        base += ["--cache-gb", f"{cache_gb:g}"]
    print(f"{name}: decode", flush=True)
    for i in range(runs):
        _, err, _ = run(
            [*base, "--prompt-file", str(PROMPTS / "p32.txt"), "--effort", EFFORT, "--date", DATE,
             "--max-tokens", "256"],
            timed=True,
        )
        rec.raw(f"{name}-decode-{i}.txt", err)
        match = re.search(r"decode:\s+(\d+) new tokens, ([\d.]+) tokens/s", err)
        rec.add(name, "decode_tps", float(match.group(2)))
        rec.add(name, "decode_tokens", float(match.group(1)))
        rec.add(name, "max_rss_gb", max_rss_gb(err))
        rec.add(name, "peak_footprint_gb", peak_footprint_gb(err))
    for prompt in ("p1024", "p8192"):
        print(f"{name}: prefill {prompt}", flush=True)
        for i in range(runs):
            _, err, _ = run([*base, "--raw", "--prompt-file", str(PROMPTS / f"{prompt}.txt"),
                             "--max-tokens", "1"])
            rec.raw(f"{name}-prefill-{prompt}-{i}.txt", err)
            match = re.search(r"prefill: (\d+) tokens in ([\d.]+) s \(([\d.]+) tokens/s\)", err)
            rec.add(name, f"prefill_{prompt}_tps", float(match.group(3)))
            rec.add(name, f"prefill_{prompt}_tokens", float(match.group(1)))
    weights = [p for p in (MODEL / "macinfer").iterdir() if p.is_file()]
    weights += [MODEL / "tokenizer.json", MODEL / "config.json"]
    first_token(rec, name, runs, weights,
                lambda: run([*base, "--raw", "--prompt-file", str(PROMPTS / "p1024.txt"),
                             "--max-tokens", "1"])[2])


def first_token(rec: Recorder, name: str, runs: int, weights: list[Path], once) -> None:
    """Warm runs first: one untimed run fills the file cache. Then the cold runs."""
    print(f"{name}: first token", flush=True)
    once()
    for _ in range(runs):
        rec.add(name, "first_warm_s", once())
    for _ in range(runs):
        drop_from_file_cache(weights)
        rec.add(name, "first_cold_s", once())


# llama.cpp ----------------------------------------------------------------------------------

# The ggml-org gpt-oss guide runs Metal with every layer on the GPU and flash attention on.
# A larger micro-batch speeds up prompt processing, so the prefill runs try both sizes.
LLAMA_COMMON = ["-m", str(GGUF), "-ngl", "99", "-fa", "on", "-o", "json"]


def llama(rec: Recorder, runs: int) -> None:
    name = "llama.cpp"
    print(f"{name}: decode", flush=True)
    out, err, _ = run(["llama-bench", *LLAMA_COMMON, "-p", "0", "-n", "256", "-d", "32",
                       "-r", str(runs)], timed=True)
    rec.raw(f"{name}-decode.json", out)
    rec.raw(f"{name}-decode-stderr.txt", err)
    for result in json.loads(out):
        for value in result["samples_ts"]:
            rec.add(name, "decode_tps", value)
    rec.add(name, "max_rss_gb", max_rss_gb(err))
    rec.add(name, "peak_footprint_gb", peak_footprint_gb(err))
    for ubatch in ("512", "2048"):
        print(f"{name}: prefill, micro-batch {ubatch}", flush=True)
        out, _, _ = run(["llama-bench", *LLAMA_COMMON, "-p", "1024,8192", "-n", "0",
                         "-b", "2048", "-ub", ubatch, "-r", str(runs)])
        rec.raw(f"{name}-prefill-ub{ubatch}.json", out)
        for result in json.loads(out):
            prompt = "p1024" if result["n_prompt"] == 1024 else "p8192"
            for value in result["samples_ts"]:
                rec.add(name, f"prefill_{prompt}_tps_ub{ubatch}", value)
    first_token(rec, name, runs, [GGUF],
                lambda: run(["llama-completion", "-m", str(GGUF), "-ngl", "99", "-fa", "on",
                             "-c", "4096", "-f", str(PROMPTS / "p1024.txt"), "-n", "1",
                             "--temp", "0", "-no-cnv", "--no-display-prompt"])[2])


# MLX ----------------------------------------------------------------------------------------


def mlx(rec: Recorder, runs: int) -> None:
    name = "mlx"

    def bench(prompt_tokens: int, generation_tokens: int, tag: str) -> list[dict[str, float]]:
        out, err, _ = run(["mlx_lm.benchmark", "--model", str(MLX_MODEL), "-p", str(prompt_tokens),
                           "-g", str(generation_tokens), "-n", str(runs)], timed=True)
        rec.raw(f"{name}-{tag}.txt", out + err)
        trials = []
        for line in out.splitlines():
            if line.startswith("Trial"):
                trials.append({k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", line)})
        trials[0]["max_rss_gb"] = max_rss_gb(err)
        trials[0]["peak_footprint_gb"] = peak_footprint_gb(err)
        return trials

    print(f"{name}: decode", flush=True)
    trials = bench(32, 256, "decode")
    for t in trials:
        rec.add(name, "decode_tps", t["generation_tps"])
        rec.add(name, "mlx_peak_memory_gb", t["peak_memory"])
    rec.add(name, "max_rss_gb", trials[0]["max_rss_gb"])
    rec.add(name, "peak_footprint_gb", trials[0]["peak_footprint_gb"])
    for prompt, tokens in (("p1024", 1024), ("p8192", 8192)):
        print(f"{name}: prefill {prompt}", flush=True)
        for t in bench(tokens, 1, f"prefill-{prompt}"):
            rec.add(name, f"prefill_{prompt}_tps", t["prompt_tps"])
    weights = [p for p in MLX_MODEL.iterdir() if p.is_file()]
    text = (PROMPTS / "p1024.txt").read_text(encoding="utf-8")
    first_token(rec, name, runs, weights,
                lambda: run(["mlx_lm.generate", "--model", str(MLX_MODEL), "--prompt", "-",
                             "--max-tokens", "1", "--temp", "0", "--ignore-chat-template"],
                            stdin=text)[2])


# Ollama -------------------------------------------------------------------------------------


def ollama_request(body: dict) -> tuple[dict, float]:
    data = json.dumps({"model": OLLAMA_MODEL, "stream": False, **body}).encode()
    request = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=data,
                                     headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        reply = json.loads(response.read())
    return reply, time.perf_counter() - start


def ollama_unload() -> None:
    ollama_request({"prompt": "", "keep_alive": 0})


def ollama_blobs() -> list[Path]:
    out, _, _ = run(["ollama", "show", OLLAMA_MODEL, "--modelfile"])
    return [Path(m) for m in re.findall(r"^FROM (/\S+)", out, re.M)]


class RssSampler(threading.Thread):
    """Samples the resident set of the process that holds the model. Ollama 0.40 runs a
    bundled llama-server for it; older versions run "ollama runner"."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_kb = 0
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            pids = subprocess.run(["pgrep", "-f", "ollama/llama-server|ollama runner"],
                                  capture_output=True, text=True).stdout.split()
            for pid in pids:
                rss = subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True,
                                     text=True).stdout.strip()
                if rss:
                    self.peak_kb = max(self.peak_kb, int(rss))
            time.sleep(0.2)


def ollama(rec: Recorder, runs: int) -> None:
    name = "ollama"
    options = {"temperature": 0, "seed": 0, "num_ctx": 16384}
    p32 = (PROMPTS / "p32.txt").read_text(encoding="utf-8")
    print(f"{name}: decode", flush=True)
    decode = {"prompt": p32, "think": EFFORT, "options": {**options, "num_predict": 256},
              "keep_alive": "10m"}
    ollama_request(decode)  # loads the model
    sampler = RssSampler()
    sampler.start()
    for i in range(runs):
        reply, _ = ollama_request(decode)
        rec.raw(f"{name}-decode-{i}.json", json.dumps({k: v for k, v in reply.items()
                                                      if k not in ("context",)}, indent=1))
        rec.add(name, "decode_tps", reply["eval_count"] / reply["eval_duration"] * 1e9)
        rec.add(name, "decode_tokens", reply["eval_count"])
    sampler.stop.set()
    sampler.join()
    rec.add(name, "max_rss_gb", sampler.peak_kb * 1024 / 1e9)
    for prompt in ("p1024", "p8192"):
        print(f"{name}: prefill {prompt}", flush=True)
        text = (PROMPTS / f"{prompt}.txt").read_text(encoding="utf-8")
        for i in range(runs):
            # keep_alive 0 unloads the model after the request, so the next request finds no
            # cached prompt prefix.
            reply, _ = ollama_request({"prompt": text, "raw": True, "keep_alive": 0,
                                       "options": {**options, "num_predict": 1}})
            rec.raw(f"{name}-prefill-{prompt}-{i}.json",
                    json.dumps({k: v for k, v in reply.items() if k != "context"}, indent=1))
            rec.add(name, f"prefill_{prompt}_tps",
                    reply["prompt_eval_count"] / reply["prompt_eval_duration"] * 1e9)
            rec.add(name, f"prefill_{prompt}_tokens", reply["prompt_eval_count"])
    text = (PROMPTS / "p1024.txt").read_text(encoding="utf-8")

    def once() -> float:
        ollama_unload()
        _, seconds = ollama_request({"prompt": text, "raw": True, "keep_alive": 0,
                                     "options": {**options, "num_ctx": 4096, "num_predict": 1}})
        return seconds

    first_token(rec, name, runs, ollama_blobs(), once)
    ollama_unload()


# Summary ------------------------------------------------------------------------------------


def versions() -> dict[str, str]:
    def out(cmd: list[str]) -> str:
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            return (done.stdout + done.stderr).strip()
        except FileNotFoundError:
            return "not found"

    llama_version = re.search(r"version: .*", out(["llama-bench", "--version"]))
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "macinfer": out(["git", "rev-parse", "--short", "HEAD"]),
        "llama.cpp": llama_version.group(0) if llama_version else "unknown",
        "mlx-lm": " ".join(re.findall(r"mlx-lm v[\d.]+", out(["uv", "tool", "list"]))),
        "mlx": out([str(Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"), "-I", "-c",
                    "import mlx.core as m; print(m.__version__)"]),
        "ollama": out(["ollama", "--version"]),
        "xcode": " ".join(out(["xcodebuild", "-version"]).split()),
        "macos": f"{platform.mac_ver()[0]} {out(['sw_vers', '-buildVersion'])}",
        "power": out(["pmset", "-g", "batt"]).splitlines()[0],
        "swap": out(["sysctl", "-n", "vm.swapusage"]),
    }


def summarize(rec: Recorder, info: dict[str, str]) -> None:
    rows = []
    for engine, metrics in rec.samples.items():
        for metric, values in metrics.items():
            clean = [v for v in values if v == v]  # drops NaN
            if not clean:
                continue
            rows.append({"engine": engine, "metric": metric, "median": statistics.median(clean),
                         "min": min(clean), "max": max(clean), "n": len(clean)})
    (rec.out / "results.json").write_text(
        json.dumps({"info": info, "samples": rec.samples, "summary": rows, "notes": rec.notes},
                   indent=1), encoding="utf-8")
    lines = ["# Engine comparison, gpt-oss-20b", ""]
    lines += [f"- {k}: {v}" for k, v in info.items()]
    lines += ["", "| Engine | Measurement | Median | Min | Max | Runs |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['engine']} | {r['metric']} | {r['median']:.3f} | {r['min']:.3f} | "
                     f"{r['max']:.3f} | {r['n']} |")
    (rec.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--engines", default="macinfer,llama,mlx,ollama")
    parser.add_argument("--macinfer-cache-gb", default="0,2,4")
    args = parser.parse_args()
    rec = Recorder(args.out)
    info = versions()
    engines = args.engines.split(",")
    if "ollama" in engines:
        ollama_unload()  # no engine runs beside another one
    if "macinfer" in engines:
        for cache in (float(c) for c in args.macinfer_cache_gb.split(",")):
            macinfer(rec, args.runs, cache)
    if "llama" in engines:
        llama(rec, args.runs)
    if "mlx" in engines:
        mlx(rec, args.runs)
    if "ollama" in engines:
        ollama(rec, args.runs)
    info["end"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    info["swap at the end"] = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                                             text=True).stdout.strip()
    summarize(rec, info)


if __name__ == "__main__":
    main()
