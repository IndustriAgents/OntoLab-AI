# Study protocol

This local plan contains no results and is not registered with any third party. Human annotation has not been done. Date and explain any later change; label analyses added later as exploratory.

**Question:** where does ontology-guided triple extraction fail, and is targeted training data justified? The pilot is diagnostic only.

## Human pilot

A family is one original, narrow scientific ontology with its abstracts, which come from PLOS Research Articles.

| Part | Design | Assignments |
|---|---|---:|
| Exploration | 10 families × 3 abstracts | 30 |
| Confirmation | 10 other families × 3 abstracts | 30 |
| Second annotation | 2 of 3 abstracts per confirmation family | 20 |
| Definition challenges | 10 original fictional pairs × 2 views | 20 |
| **Total** | | **100** |

Each challenge pair keeps the passage and types fixed; only property definitions change. Its two views go to different people, so annotator and definition effects cannot be fully separated.

## Annotation

- Randomize packets. Hide split, pairing, predictions and other annotators' work.
- Second annotators work independently.
- Record "unknown" separately from "confirmed empty". Never convert unknown to empty.
- Compute agreement (directed exact triple F1 and unknown/empty disagreements) from the original labels, before adjudication and before any prediction on human-pilot items.
- Adjudicate disagreements blind to annotator identity and model output, then freeze the labels.
- Report the 10 singly annotated confirmation abstracts separately as well.

Use exploration to fix prompts, settings and code. Then freeze them and run confirmation once. Confirmation data cannot be reused for tuning or as a fresh test.

## Separate AI-labeled feasibility pilot

Twenty additional, wholly fictional, AI-labeled rows test local Qwen3:8b through Ollama: six two-passage families (12 rows) and four two-view definition challenges (8 rows). They check feasibility only. Never pool them with human data or call them human-validated.

## Scoring

**Primary:** micro F1 on directed, exact (subject, property, object) triples from one call per item, before any filtering. Confirmation abstracts are the main set; report challenges separately.

**Secondary:**

- Family macro F1: the unweighted mean of family F1 scores.
- Paired diagnostic: a pair passes only if BOTH views exactly match their complete reference sets.
- Evidence sensitivity: keep only triples with a verbatim passage quote containing both endpoints. This tests quotation, not entailment.

**Rules:**

- Empty reference and empty prediction add no true positives and never earn F1 = 1. Report correct empties separately. If a family's F1 is undefined, exclude it from the macro and report the count.
- Exclude unknown items from scoring and report how many.
- Failed or unparseable generations count as no predictions, so their reference triples are missed. Report every failure; a failure cannot pass the paired diagnostic or count as a correct empty.

**Exploratory, two calls each:**

1. Union of full-schema calls in original and reversed property order.
2. Union of two calls, each with half the properties.

Report added true and false positives and call cost. Neither replaces the primary.

## Uncertainty

Report every family's counts and scores. Family-level bootstrap intervals are descriptive. Three abstracts per family give very uncertain family scores, and 20 families cannot support universal claims.

## Decision on 500 targeted QLoRA examples

Prepare them only if all hold on confirmation:

- agreement F1 is at least 0.70;
- failed generations are at most 10%;
- primary F1 is below 0.80;
- blind review attributes at least half of errors to the model, not unclear labels, across at least 5 families.

These thresholds are practical choices, not power calculations. Otherwise, fix labels, definitions or generation first, or stop.

Reserve all pilot and benchmark families from training, including paraphrases and derived items.

Train only after:

- provenance and human rating of examples are complete;
- hardware is confirmed;
- base and adapter run in comparable runtimes and settings;
- a further sealed set of new families exists.

## Later evaluation

Test base and adapter on the sealed set for independent generalization. Separately compare with released AutoRE on the same Re-DocRED documents, relation aliases and scorer, giving no system gold entities or relations.

Scale beyond 500 only if the adapter improves sealed-set F1, its family-level interval excludes zero, and failures do not increase.

## Release gates

Release nothing until source rights, attribution, privacy review and explicit owner approval are recorded. Keep annotator identities private.

## Post-hoc review note (2026-12-25, exploratory)

Added after the plan above, following review. The primary metric, gates and existing decisions are unchanged.

- **No automatic normalization (Fable):** do not strip nouns or change dates to make answers match. "XR-40 pump" and "XR-40 controller" may be different entities, so reducing both to "XR-40" could hide a real error.
- **Separate pair diagnostics (Astra):** report object matches on the changed property separately from strict complete pairs. The strict paired diagnostic above still requires both views to match completely.
- **Diagnostic only:** these refinements cannot replace the primary or satisfy a gate. Never tune prompts, scoring or training to the machine examples.
- **Validation before testing:** any exploratory tuning needs fresh validation families before a further sealed test. Generalization must be judged on independent, future sealed families.
- **Next scale:** sealed-set scores may inform the existing go/no-go rule for scaling beyond 500, but must not tune the next scale. Use new families for its validation and sealed sets.
