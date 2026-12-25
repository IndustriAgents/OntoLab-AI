# Schema-conditioned relation, head and fact extraction

This is a separate, local synthetic feasibility experiment. The human study in
[PROTOCOL.md](../PROTOCOL.md) and its [training preflight](../TRAINING.md)
remain unchanged. No AI label counts as human approval. Keep the data, caches,
adapters and results private. The scripts use Python 3.12 and a pinned CPU build
of llama.cpp. They do not download data, invoke hosted models or upload results.

## What gets trained

Both models see a two-property schema with opaque IDs X and Y, followed by a
passage in which text-proposed names are replaced by letters A through D. The
first occurrence determines the letter. For each task the model scores all
eligible letters against N (none). Several answers can be selected. R selects
present properties, H selects subjects for a property and F selects objects for
a property and subject. Self-loops are excluded. All queries share a prefix with
separate causal branches. We score every possible branch and require all three
predicted gates before emitting a directed triple. No gold mentions, properties
or heads enter the prompt. Tasks get separate rank-8 LoRAs for the final
transformer block's feed-forward down projection.

The CPU implementation caches z (SwiGLU output) and h (the residual including
the frozen down projection) for each query. The tuned residual is h + B A z.
The projection applies the model's final RMSNorm and the relevant dequantized
vocabulary rows in float32 for both arms. Binary cross-entropy uses each valid
letter logit minus the N logit. Only A and B have gradients. Training scales
are folded into the exported GGUF weights. No contextual states before that
projection can change. This limits what the adapters can learn. The adapters
assume the specific segmented tokenization in backend.py, including the
separately tokenized newline before the question. Use the same code at inference.

The primary comparison uses the validation-calibrated base and tuned models,
seed 17. Both get a three-threshold grid search on validation micro F1. The
-1000 cutoff effectively opens a gate. The raw comparison uses zero cutoffs.
Each stage selects the best validation loss at epochs 2, 5, 10 or 16. Controls
include seeds 29 and 41, a linear readout of frozen normalized states and
labels shuffled within stage and option mask. Shuffled LoRA retains the base
model, so performance above chance can reflect the base model itself.

## Private inputs

Supply a new private directory outside the AI checkout. Each example uses
`id`, `family`, `text`, `schema` (two arrays of domain, verb phrase, range) and
`facts` (arrays of exact subject, zero-based property index and exact object).
For example, the following is an inference input, which needs no facts.

```json
{"id":"demo","text":"The beacon Velmir guides vessel Luden. The beacon Perlan is idle.","schema":[["beacon","guides","vessel"],["vessel","carries","beacon"]]}
```

* `lexicon.json` contains 25 original arrays of family, domain, range and two
  sets of verb phrases. See DEV in data.py for the schema. Each predicate has a
  definition, two forward forms and one inverse form. The generator takes no
  source documents. It produces 500 texts with programmatic labels plus 40
  validation cases from separate families.
* `astra.jsonl` and `fable.jsonl` each supply 24 independently authored test
  passages, six per family, in the same schema with IDs assigned on import.
  The original synthetic task assumes three or four capitalized single-word
  names away from sentence starts. Repeated templates and easy mention
  boundaries make this a limited generalization test.
* `natural.jsonl` holds a separate hand-selected diagnostic with source DOIs.
  Its optional multiword rule was developed after inspecting the diagnostic.
  It cannot support an independent estimate of real-world performance.
* `exclude/` holds DocRED train_annotated, train_distant, dev and test as
  JSON.gz from thunlp/docred revision 7985b4e0371e6c61a756feb41b7b27becf71c666
  and Re-DocRED train_revised, dev_revised and test_revised as JSON from
  tonytan48/Re-DocRED revision ccfb54f5ddf5836027c87badda10f6dfc56efaac.
  Supply three additional JSONL files for the prior pilots. The audit checks
  exact generation, family names, shared normalized eight-word sequences
  and overlap of character 5-grams at 60% of the smaller set. It cannot
  rule out semantic overlap, unknown benchmarks or pretraining exposure.

## Run locally

Use an isolated environment with requirements.txt. Set SRC to an absolute
llama.cpp checkout at a7a98e0fffed794396b3fbad4dcdbbc184963645 (b6500).
Set RUN to the private directory, QWEN and MISTRAL to the two Q4_K_M GGUF
files. The runtime captures named tensors specific to this revision.

```sh
umask 077
sh build.sh "$SRC"
LIB="$SRC/build/bin/bridge.so"
python data.py "$RUN"
python audit.py "$RUN" "$PILOT_REGISTRY" "$VERIFIER_INPUTS" "$PROPERTY_INPUTS"
python cache.py --threads 8 "$RUN" "$QWEN" "$LIB" qwen train dev
python cache.py --threads 8 "$RUN" "$MISTRAL" "$LIB" mistral train dev
python fit.py "$RUN/qwen"
python fit.py "$RUN/mistral"
python validate.py "$RUN/qwen" "$QWEN" "$LIB"
python validate.py "$RUN/mistral" "$MISTRAL" "$LIB"
python evaluate.py "$RUN/qwen" "$QWEN" "$LIB"
python evaluate.py "$RUN/mistral" "$MISTRAL" "$LIB"
python infer_rhf.py "$RUN/qwen" "$QWEN" "$LIB" "$NEW_INPUT" "$NEW_OUTPUT"
```

The cache is resumable. Use a fresh run for different inputs or code.
validate.py compares live and replayed residuals for all three exported
adapters on one validation passage. It checks verbalizer tokens and mutates
other branches at fixed shape to detect cross-talk. Changing batch shape
can change quantized kernels. Native logits differ slightly from the float32
restricted decoder. evaluate.py writes predictions and report.json in
each evaluation directory. `local` gives ungated stage metrics. Primary
metrics always include the cascade. Swapped tests reverse both definitions
and argument types while keeping the letter slots fixed. A strict pair needs
both complete answers correct. Bootstrap intervals use 10,000 paired family
resamples and are descriptive for these small panels.

For prediction, use infer_rhf.py with the matching run, base and bridge.
The defaults use all three LoRAs at their fitted stage thresholds.
Use --base for the calibrated base, --multiword for the experimental
multiword proposal rule. Input is restricted to short passages with one to
four proposed entities and exactly two properties. It cannot extract literals,
generate evidence quotes or handle arbitrary ontologies. A direct AutoRE
comparison requires a separate protocol and a wider candidate generator.

## Supplemental checks

Run `python numerical_tests.py` with the optional dependencies installed.
To check whether fitted cutoffs leave a gate entirely open, run the exploratory
sensitivity analysis. Run `python gate_check.py lock "$RUN/qwen"`
after training, before reading test results, then run
`python gate_check.py score "$RUN/qwen"` after evaluation. Repeat for Mistral.
It limits each threshold to the 10th through 90th percentiles of that stage's
validation scores. It also measures how many true and false triples were
removed by each gate in the primary run with the other two held fixed.
