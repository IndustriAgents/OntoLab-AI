#!/usr/bin/env bash
# Run from this directory with the local Python environment active.
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
umask 077
source_dir=${1:?screened corpus directory}
run=${2:?private run directory}
qwen=${3:?Qwen GGUF}
mistral=${4:?Mistral GGUF}
split=${5:?validation or test}
case "$split" in
  validation) test ! -e "$run/freeze.json";;
  test) test -f "$run/freeze.json";;
  *) exit 2;;
esac
python check_inputs.py "$source_dir" "$run" "$qwen" "$mistral"
pids=()
launch() {
    local tag=$1
    shift
    "$@" >"$run/$split-$tag.progress" 2>"$run/$split-$tag.log" &
    pids+=("$!")
}
if [[ "$split" = validation ]]; then
    python extract.py "$source_dir/validation-reserved.jsonl" "$run/validation-qwen.jsonl" qwen "$qwen" "$run/copy.so" 8
fi
launch gliner python span_model.py "$source_dir" "$run" "$split"
launch example taskset -c 0-7 python demonstrate.py "$source_dir/$split-reserved.jsonl" "$run/$split-example.jsonl" qwen "$qwen" "$run/copy.so" 8
launch mistral taskset -c 8-15 python extract.py "$source_dir/$split-reserved.jsonl" "$run/$split-mistral.jsonl" mistral "$mistral" "$run/copy.so" 8
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
python verifier.py "$source_dir" "$run" "$split"
python compare_mentions.py "$run" "$split"
python check_inputs.py "$source_dir" "$run" "$qwen" "$mistral"
python evaluate.py "$run" "$split"
