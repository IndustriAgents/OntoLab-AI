# Next extraction experiment

## Decision to make

Can training improve exact directed triple F1 on real documents from unseen schema families over the strongest calibrated frozen model? Keep the prior synthetic experiments and the 20-sentence diagnostic for debugging only. Do not select a winning backbone from that diagnostic.

## 1. Review the data before fitting weights

- Use the 500 new study passages for training only. Keep the 75 validation passages and 96 test passages out of training, prompt examples, candidate dictionaries and negative mining. Group related studies, including preprints, translations and shared study cohorts, on the same side of each split. The automated checks cannot establish study independence.
- Use a separate blind AI audit of 100 training items, four per family. Compare exact directed triples including both endpoints. Quarantine disagreements and unknowns in a new training view pending independent resolution. Leave original rows and blank human packets untouched. The other 400 rows have no additional blind audit.
- Use two independent AI annotations per evaluation passage and have a third agent check disagreements, positive agreements and empty agreements before scoring. Preserve the votes and report machine agreement. Keep all human approval fields false. These agents can share systematic errors.
- The [frozen evaluation](FROZEN.md) uses four properties per reserved family. The 75 validation examples guide model and threshold selection. Once scored, retain the 96 test cases for paired diagnostics. Any subsequent iterative development needs fresh sealed families for a confirmatory claim.

## 2. Establish what the extractor can reach

- Preserve original words and character offsets. Compare direct span extraction against a high-recall proposer combining noun phrases, technical terms, acronyms, compounds, measurements and entity recognition. Support lowercase terms. Do not impose a four-name or two-property cap. When necessary, process overlapping sentence windows and merge predictions using document offsets.
- Measure both-endpoint and correctly directed pair coverage before scoring relations. Use gold mentions only for a labeled diagnostic upper bound. An initial engineering target is 90% pair coverage on validation, with per-family reporting. A lower result redirects work to span extraction before adapter scaling. Test the cost of increasing candidate counts.
- Run unchanged Qwen3-8B and Mistral-7B-Instruct-v0.2 with visible names, schema definitions, types and grounded quotations. Compare direct extraction, a frozen linear readout, fact scoring alone, and full relation → head → fact extraction. Permute candidate IDs and predicate order independently, then map predictions back to the same surfaces.

## 3. Train small controlled comparisons

Start with a frozen readout. Compare it with final-block adapters trained on the same real inputs. If that still underfits, test multi-layer LoRA on attention and feed-forward projections on a suitable GPU. Keep prompts, exposure, seed set, decoding and evaluation fixed across comparisons. Use seeds 17, 29 and 41. Do not introduce the old synthetic generator into the first experiment. A real-plus-synthetic arm is a separate ablation.

- **R** predicts the complete set of supported properties. **H** predicts all subjects for a property. **F** predicts all objects for the given subject and property with their source spans. The linked targets supply supervision. Never put gold lists in an inference prompt.
- Mix gold upstream training examples with out-of-fold predicted mistakes on training families. Add near-miss subjects, reversed edges, incorrect properties and negated relations only after checking for missing positives. Keep rejected cases masked. Preserve a small sample of easy negatives.
- Normalize by passage and stage before averaging loss. Start with balanced sampling of positive and confirmed-empty passages, then compare against their observed prevalence. Log the number of positive and negative decisions. Never optimize overall accuracy on the many empty candidate combinations.
- Compare hard gating against retaining top candidates with soft scores. Record correct and incorrect triples removed by each gate, latency and candidate counts. Drop any gate that adds cost without measurable benefit.

## 4. Calibrate on real data and freeze

Use family-grouped cross-validation within the five validation families to compare configurations. Report average precision before thresholding, precision-recall curves, and predicted vs observed support rates. Fit only a small number of pooled thresholds to reduce overfitting. Compare raw and calibrated predictions. Lock the candidate generator, model hashes, prompts, adapter selection, cutoffs, seeds, scoring code and evaluation manifests before opening the eight test families.

## 5. Decide whether to scale

Score every test item, including failures as missed facts. Primary outcome is exact directed triple micro F1 averaged over the three seeds. Also report family macro F1, precision, recall, correct empties, schema-pair exactness, evidence sufficiency, failure counts and latency. Compare paired changes against the strongest frozen baseline selected on validation. Bootstrap whole families jointly. With eight families the interval is exploratory.

Advance only if gains hold across seeds, the paired 95% interval excludes zero and recall and evidence quality are maintained. If uncertain, add independent evaluation families. Keep the full AutoRE comparison separate, using the same pinned benchmark documents, candidate access, aliases and scorer for all systems. Never feed benchmark examples or benchmark-derived prompt changes back into training.
