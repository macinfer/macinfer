#!/usr/bin/env bash
# The day-one measurements on a new Mac (design doc: Day one; ADR-015).
#
#   bench/day_one.sh [--quick]
#
# Run it from the repository root, on the power adapter, with other apps closed. It builds
# the release preset and runs every measurement that works without the Metal kernels:
#
#   machine    chip, GPU cores, RAM, macOS, SSD model and capacity, CPU features, Xcode and
#              the C++ compiler
#   calibrate  the real read speed of the GPU from RAM, with the calibration kernel
#   tests      the release test suite
#   ssd        cold reads of the expert file at 1, 4, 8 and 16 reads in flight
#   cpu        bench_cpu_ops: the MXFP4 and BF16 products at the gpt-oss-20b shapes
#   model      macinfer info and plan, with the RAM bandwidth of this chip
#   generate   the CPU runner on bench/prompts/p32.txt (256 new tokens) and p1024.txt
#              (64 new tokens), each with a cold expert file, a profile and a routing trace,
#              with a 4 GB expert cache and, on a Mac with 24 GB or more, the automatic size
#   replay     the p32 trace through the cache simulator at 2 GB to all experts, and with
#              0 to 5 guesses per layer
#
# Everything goes to bench/results/day-one-<chip>-<RAM>-<date>/, and summary.md collects the
# main numbers. --quick skips the tests, the automatic cache size and p1024.txt: it checks
# the script itself in a few minutes.
#
# It needs the gpt-oss-20b weights and their repack in models/gpt-oss-20b. When they are
# missing, it prints the commands to get them and stops after the build.

set -uo pipefail

quick=0
if [[ "${1:-}" == "--quick" ]]; then
    quick=1
elif [[ $# -gt 0 ]]; then
    echo "usage: bench/day_one.sh [--quick]" >&2
    exit 2
fi

if [[ ! -f CMakePresets.json || ! -d bench ]]; then
    echo "error: run bench/day_one.sh from the repository root" >&2
    exit 2
fi

model=models/gpt-oss-20b
repacked=$model/macinfer
build=build/release
chip=$(sysctl -n machdep.cpu.brand_string)
ram_gb=$(($(sysctl -n hw.memsize) / 1073741824))
slug=$(echo "$chip" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9\n' '-' | sed 's/-*$//')
out=bench/results/day-one-$slug-${ram_gb}gb-$(date +%Y%m%d-%H%M)
mkdir -p "$out"
summary=$out/summary.md

# The greedy answer of p32.txt (256 new tokens, low effort, temperature 0) on the M1 Pro,
# 2026-11-16. The CPU runner computes the same sums in the same order on every chip, so
# every supported Mac must give these bytes (ADR-010, ADR-015). The harmony prompt holds
# the date, and the answer depends on it, so every run uses the date of that answer
# (ADR-018).
expected_p32_sha256=7c2dc7d7f18cb91664b1db4203f0700af0613da9057848aa768397703d2b90ed
reference_date=2026-11-16

step() { echo "== $*" >&2; }
md() { printf '%s\n' "$*" >> "$summary"; }

# --- machine -------------------------------------------------------------------------------
step "machine"
{
    sw_vers
    sysctl hw.model machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu \
        hw.perflevel1.physicalcpu hw.optional.arm.FEAT_BF16 hw.optional.arm.FEAT_I8MM \
        hw.optional.arm.FEAT_SME2 vm.swapusage 2>/dev/null
    system_profiler SPNVMeDataType 2>/dev/null | grep -E "^\s+(Model|Capacity|Revision):" | head -3
    df -h .
    echo "developer dir: $(xcode-select -p 2>/dev/null)"
    xcodebuild -version 2>/dev/null
    c++ --version 2>/dev/null | head -1
    xcrun -sdk macosx metal --version 2>/dev/null | head -1
} > "$out/machine.txt"
macos=$(sw_vers -productVersion)
# Two builds of the same code can round differently, so the summary names the toolchain.
xcode=$(xcodebuild -version 2>/dev/null | paste -sd ' ' -)
compiler=$(c++ --version 2>/dev/null | head -1)
ssd_model=$(grep -m1 "Model:" "$out/machine.txt" | sed 's/.*Model: //')
ssd_capacity=$(grep -m1 "Capacity:" "$out/machine.txt" | sed 's/.*Capacity: //; s/ (.*//')
md "# Day one: $chip, $ram_gb GB"
md ""
md "Measured on $(date +%Y-%m-%d) with bench/day_one.sh$( ((quick)) && echo " --quick"), commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)."
md ""
md "| Item | Value |"
md "| --- | --- |"
md "| Chip | $chip |"
md "| RAM | $ram_gb GB |"
md "| macOS | $macos |"
md "| SSD | ${ssd_model:-unknown}, ${ssd_capacity:-unknown} |"
md "| Performance and efficiency cores | $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null) and $(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null) |"
md "| CPU features BF16, I8MM, SME2 | $(sysctl -n hw.optional.arm.FEAT_BF16 2>/dev/null || echo 0), $(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0), $(sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null || echo 0) |"
md "| Xcode | ${xcode:-none, Command Line Tools only} |"
md "| C++ compiler | ${compiler:-unknown} |"

# --- build and tests -----------------------------------------------------------------------
step "build"
if ! { cmake --preset release && cmake --build --preset release; } > "$out/build.txt" 2>&1; then
    echo "error: the release build failed; see $out/build.txt" >&2
    md ""
    md "The release build failed: see build.txt."
    exit 1
fi
"$build/src/cli/macinfer" device > "$out/device.txt" 2>&1
gpu_cores=$(sed -n 's/^GPU cores: *//p' "$out/device.txt")
ram_bw=$(sed -n 's/^RAM bandwidth (Apple.s figure): *//p' "$out/device.txt")
md "| GPU cores | ${gpu_cores:-unknown} |"
md "| RAM bandwidth, Apple's figure | ${ram_bw:-unknown} |"

# The real read limit of the GPU, from the calibration kernel (design doc: Profiling, "The
# measured limit"). It needs engine.metallib. Without it, the ceilings below use Apple's
# figure for the chip.
step "calibrate"
ram_read=""
if "$build/bench/bench_calibrate_ram" > "$out/calibrate.txt" 2>&1; then
    ram_read=$(sed -n 's/^measured RAM read limit: \([0-9.]*\) GB\/s$/\1/p' "$out/calibrate.txt")
fi
md "| RAM read limit, calibration kernel | ${ram_read:+$ram_read GB/s}${ram_read:-not measured, no Metal compiler} |"
bandwidth_flag=()
if [[ -n $ram_read ]]; then
    bandwidth_flag=(--bandwidth "$ram_read")
fi

if ((quick == 0)); then
    step "tests"
    if ctest --preset release > "$out/tests.txt" 2>&1; then
        md "| Release tests | $(grep -E "tests passed" "$out/tests.txt" | tail -1) |"
    else
        md "| Release tests | FAILED: $(grep -E "tests passed|tests failed" "$out/tests.txt" | tail -1); see tests.txt |"
    fi
fi

if [[ ! -f $repacked/experts.json || ! -f $model/tokenizer.json ]]; then
    cat >&2 <<EOF
The gpt-oss-20b weights are missing. Download them (13.8 GB) and repack them (13.8 GB more),
then run bench/day_one.sh again:

  mkdir -p $model
  uvx --from huggingface_hub hf download openai/gpt-oss-20b config.json generation_config.json \\
      model.safetensors.index.json tokenizer.json tokenizer_config.json special_tokens_map.json \\
      chat_template.jinja model-00000-of-00002.safetensors model-00001-of-00002.safetensors \\
      model-00002-of-00002.safetensors --local-dir $model
  $build/tools/repack/macinfer-repack $model
EOF
    md ""
    md "The model is missing: the measurements below need models/gpt-oss-20b and its repack."
    exit 3
fi

# --- SSD -----------------------------------------------------------------------------------
step "ssd"
md ""
md "## SSD, cold reads of one expert record (13,254,656 bytes) at random offsets"
md ""
md "| Reads in flight | GB/s | Time per expert |"
md "| --- | --- | --- |"
ssd_gbs=""
for depth in 1 4 8 16; do
    threads=$((depth < 8 ? depth : 8))
    "$build/bench/bench_ssd_read" "$repacked/experts.bin" --cold --depth "$depth" \
        --threads "$threads" --seconds 8 > "$out/ssd-depth$depth.txt" 2>&1
    gbs=$(grep -o '[0-9.]* GB/s$' "$out/ssd-depth$depth.txt" | cut -d' ' -f1)
    per=$(grep -o 'every [0-9.]* ms' "$out/ssd-depth$depth.txt" | cut -d' ' -f2)
    md "| $depth | ${gbs:-?} | ${per:-?} ms |"
    if ((depth == 4)); then
        ssd_gbs=$gbs
    fi
done

# --- CPU math ------------------------------------------------------------------------------
step "cpu"
"$build/bench/bench_cpu_ops" --repeats 7 > "$out/cpu_ops.txt" 2>&1
md ""
md "## CPU math (bench_cpu_ops, best of 7)"
md ""
md '```'
grep -E "ms .* GB/s" "$out/cpu_ops.txt" >> "$summary"
md '```'

# --- model ---------------------------------------------------------------------------------
step "model"
"$build/src/cli/macinfer" info "$model" ${bandwidth_flag[@]+"${bandwidth_flag[@]}"} > "$out/info.txt" 2>&1
"$build/src/cli/macinfer" plan "$model" ${bandwidth_flag[@]+"${bandwidth_flag[@]}"} > "$out/plan.txt" 2>&1
md ""
md "Decode ceiling of gpt-oss-20b from RAM bandwidth alone: $(sed -n 's/^decode ceiling at \([0-9.]*\) GB\/s.*: \([0-9.]*\) tokens\/s$/\2 tokens\/s at \1 GB\/s/p' "$out/info.txt")."

# --- generate ------------------------------------------------------------------------------
step "generate"
caches=(4)
if ((quick == 0 && ram_gb >= 24)); then
    caches+=(auto)
fi
prompts=(p32)
if ((quick == 0)); then
    prompts+=(p1024)
fi
md ""
md "## CPU runner (generate --cpu), cold expert file before each run"
md ""
md "| Prompt | Expert cache | Prefill tokens/s | Decode tokens/s | Compute ms/token | Expert wait ms/token | Read from the SSD | Answer |"
md "| --- | --- | --- | --- | --- | --- | --- | --- |"
for prompt in "${prompts[@]}"; do
    new_tokens=$([[ $prompt == p32 ]] && echo 256 || echo 64)
    for cache in "${caches[@]}"; do
        name=$prompt-cache$cache
        cache_flag=()
        if [[ $cache != auto ]]; then
            cache_flag=(--cache-gb "$cache")
        fi
        "$build/bench/bench_file_cache" --drop "$repacked/experts.bin" > /dev/null
        "$build/src/cli/macinfer" generate "$model" --prompt-file "bench/prompts/$prompt.txt" \
            --cpu ${cache_flag[@]+"${cache_flag[@]}"} --temperature 0 --effort low --max-tokens "$new_tokens" \
            --date "$reference_date" ${bandwidth_flag[@]+"${bandwidth_flag[@]}"} \
            --ssd "${ssd_gbs:-6}" --profile "$out/$name.profile.jsonl" \
            --trace "$out/$name.trace.jsonl" > "$out/$name.answer.txt" 2> "$out/$name.err"
        "$build/src/cli/macinfer" profile-report "$out/$name.profile.jsonl" > "$out/$name.report.txt" 2>&1
        prefill=$(grep -o 'prefill: .*(\([0-9.]*\) tokens/s)' "$out/$name.err" | grep -o '([0-9.]* tokens/s)' | tr -d '()' | cut -d' ' -f1)
        decode=$(grep -o 'decode: *[0-9]* new tokens, [0-9.]* tokens/s' "$out/$name.err" | grep -o '[0-9.]* tokens/s' | cut -d' ' -f1)
        compute=$(awk '/^gpu compute/ {print $3}' "$out/$name.report.txt")
        wait=$(awk '/^expert wait/ {print $3}' "$out/$name.report.txt")
        read_gb=$(grep -o '[0-9.]* GB read from the SSD' "$out/$name.err" | cut -d' ' -f1)
        answer="-"
        if [[ $prompt == p32 ]]; then
            sha=$(shasum -a 256 "$out/$name.answer.txt" | cut -d' ' -f1)
            answer=$([[ $sha == "$expected_p32_sha256" ]] && echo "same as the M1 Pro" || echo "DIFFERENT")
        fi
        md "| $prompt | $cache | ${prefill:-?} | ${decode:-?} | ${compute:-?} | ${wait:-?} | ${read_gb:-?} GB | $answer |"
    done
done

# --- replay --------------------------------------------------------------------------------
step "replay"
read -r all_experts slot_size < <(python3 -I -c 'import json, sys
j = json.load(open(sys.argv[1]))
print(sum(l["num_experts"] for l in j["layers"]), j["slot_size"])' "$repacked/experts.json")
trace=$out/p32-cache4.trace.jsonl
replay() { "$build/bench/bench_cache_hit_rate" --trace "$trace" --ssd-gbs "${ssd_gbs:-6}" "$@" | sed -n 3p; }
md ""
md "## Replay of the p32 trace (bench_cache_hit_rate), per token"
md ""
md "| Expert cache | Guesses | Misses | Reads, wrong guesses cancelled .. read | SSD ms, wrong guesses read |"
md "| --- | --- | --- | --- | --- |"
for gb in 2 4 6 8 all; do
    if [[ $gb == all ]]; then
        slots=$all_experts
        label="all ($all_experts)"
    else
        slots=$((gb * 1000000000 / slot_size))
        label="$gb GB ($slots)"
    fi
    if ((slots > all_experts)); then
        continue
    fi
    read_all=$(replay --slots "$slots" --guesses 4)
    cancel=$(replay --slots "$slots" --guesses 4 --cancel)
    md "| $label | 4 | $(echo "$read_all" | awk '{print $3}') | $(echo "$cancel" | awk '{print $5}') .. $(echo "$read_all" | awk '{print $5}') | $(echo "$read_all" | awk '{print $9}') |"
done
slots4=$((4 * 1000000000 / slot_size))
for guesses in 0 1 2 3 5; do
    read_all=$(replay --slots "$slots4" --guesses "$guesses")
    cancel=$(replay --slots "$slots4" --guesses "$guesses" --cancel)
    md "| 4 GB ($slots4) | $guesses | $(echo "$read_all" | awk '{print $3}') | $(echo "$cancel" | awk '{print $5}') .. $(echo "$read_all" | awk '{print $5}') | $(echo "$read_all" | awk '{print $9}') |"
done

md ""
md "The folder also holds every raw output: the machine, device, SSD, CPU, info and plan files, the test log unless --quick, and per run the stderr, the answer, the profile, its report and the routing trace."
step "done: $summary"
cat "$summary"
