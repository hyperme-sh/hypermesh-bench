# Fleet observation v1

Feed python3 -m harness.fleet_observation a JSON object containing the original
scorecard and a window from the same runner invocation. Keep diagnostics separately.
The window carries run_id, explicit stub status, observed backend and runner_version, sustained,
task, unit and non-overlapping measured samples with phase, count and elapsed_ms.
Use generated tokens and decode time for chat, processed audio seconds for
speech, frames for vision and embeddings for embedding. See tests/test_fleet_observation.py
for consumable synthetic examples. Rate is total work divided by measured seconds.
Cold peaks, stream chunk counts, requested hot windows and percentile-only
legacy reports cannot establish those counters. Missing observations fail conversion.

Host checks the run ID, binds the assignment and independently observes the file,
runtime, compiled artifact and native collector identities. Oracles verifies the
measurements and signs. Plane decides publication. No signing key belongs here.

During non-Jetson Linux hot runs the harness writes linux-telemetry.jsonl
once per second. CPU busy time is host-wide. RSS belongs to the soak process
unless HM_SERVER_PID identifies the local server in the same PID namespace.
Missing readings stay null or absent. Thermal zones and hwmon power inputs
are diagnostic sensors. They cannot replace a wall meter or grant approval.
