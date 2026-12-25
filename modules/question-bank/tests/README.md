# Offline verification

Use Node.js 20+ and Ajv 8. From the extracted folder root, run the following commands in a disposable copy if dependencies are not already installed.

```sh
npm install --no-save --package-lock=false ajv@8
node tests/check.cjs
```

The check validates three internal example records against JSON Schema draft 7, verifies template variables, evidence linkage and twelve simulated routes. The local function is an illustrative decision table for one slot. It does not implement document extraction, multi-value iteration, inference, API authentication or evidential entailment. The example request has no credentials. It is not sent by the check.

For deployments, add integration tests for provider round trips, interrupted calls, stale bank revisions, access isolation, ambiguous aliases, unit conversions, locale-sensitive numbers, cross-sentence references, duplicate graph IDs, inverse predicates and malformed structured outputs. Always verify that the application ignores a high-scoring Choice when the list does not contain an answer.
