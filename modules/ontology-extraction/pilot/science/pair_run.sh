#!/usr/bin/env bash
# Run from the science directory. No model downloads or network calls.
set -euo pipefail
umask 077
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
folder=${1:?private experiment directory}
assets=${2:?frozen GLiNER2 and NLI directory}
runtime=${3:?RHF runtime directory}
qwen=${4:?Qwen GGUF}
mistral=${5:?Mistral GGUF}
split=${6:?validation or fresh}
export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
case "$split" in
    validation) test ! -f "$folder/pair-freeze.json";;
    fresh) (cd "$folder" && sha256sum -c pair-freeze.sha256);;
    *) exit 2;;
esac
(cd "$folder" && sha256sum -c data.sha256)
(cd "$runtime" && sha256sum -c "$folder/runtime.sha256")
sha256sum -c "$folder/proposals.sha256"
while read -r hash file; do
    case "$file" in
        qwen3-8b.gguf) source_file=$qwen;;
        mistral-base.gguf) source_file=$mistral;;
        nli/*|gliner/*) source_file="$assets/$file";;
        *) exit 2;;
    esac
    test "$(sha256sum "$source_file" | cut -d' ' -f1)" = "$hash"
done < "$folder/models.sha256"
if [[ ${7:-} == verify-only ]]; then exit 0; fi
python typed_spans.py "$folder" "$split" "$assets"
python pair_records.py "$folder" "$split" "$assets"
python pair_candidates.py "$folder" "$split" "$assets"
pids=()
for name in qwen mistral; do
    model=$qwen
    cores=0-7
    if [[ $name == mistral ]]; then model=$mistral; cores=8-15; fi
    taskset -c "$cores" "$runtime/venv/bin/python" pair_judge.py "$folder" "$split" "$name" "$model" "$runtime/bridge.so" 8 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" = 0
(cd "$folder" && sha256sum "$split"-{qwen,mistral,spans,candidates,records}.jsonl > "$split-inference.sha256")
python pair_eval.py "$folder" "$split"
if [[ $split == validation ]]; then
    (cd "$folder" && sha256sum pair-freeze.json > pair-freeze.sha256)
fi
