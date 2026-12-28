# Task scorecards

Run `python3 -m harness.task_scorecard` with the same JSON input as
[the fleet observation reducer](fleet-observation.md). The measured window
adds a workload and quality counters to each measured sample. Keep the
original run and model identity. Do not send prompts, transcripts or images.

| Workload | Task | Count | Additional sample fields |
|---|---|---|---|
| classification | vision | frames | correct |
| detection | vision | frames | true_positives, false_positives, false_negatives |
| ocr | vision | frames | substitutions, insertions, deletions, reference_characters |
| whisper | speech | audio_seconds | substitutions, insertions, deletions, reference_words |
| embedding | embedding | embeddings | hits_at_1 |

Use one labeled retrieval query per embedding. Detection counts are object
matches under the runner's evaluation protocol. Use one protocol and dataset
per window. Error rates include insertions and can exceed one. Undefined
ratios stay null. Output is a diagnostic sidecar without approval or signature.
