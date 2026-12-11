---
name: how-to-anomaly-detection
description: Set up anomaly detection in the Anomx platform from a system-level request, progressing from system and data discovery through DAQ, data readiness, model training and curve inspection to scheduled detection and reviewable events. Use for autonomous end-to-end setup, not standalone package experiments.
metadata:
    title: Set Up Anomaly Detection
    requires_platform: true
    keywords: anomaly detection, autonomous, system, DAQ, recording, training curves, model quality, inference, events, review, vacuum, XFEL
    anomx_models: systems_system, data_channel, data_dataset, jobs_job, jobs_job_component, runs_run, models_model, jobs_finding
---

# Set up anomaly detection for a system

Use this workflow only with a connected Anomx platform. Turn a request such as
“Set up anomaly detection for the vacuum system at XFEL” into a saved, inspectable
Job that first records data, then trains and evaluates a model, and finally
produces useful Events for review. The agent coordinates the stages; DAQ and
compute workers perform the ongoing work. A chat loop is not the detector.

For an operational setup request, carry the workflow forward within the user's
scope and the active account's permissions. Make routine implementation choices
and record them; do not ask for approval again at every stage. Honor an explicit
draft-only request. Ask only for an unresolved choice that materially changes
the target, interpretation, cost or permitted action. An autonomous account must
have the required object/DAQ/compute/event permissions; a skill cannot grant them.
System monitoring does not authorize changing vacuum setpoints, valves or interlocks.

Read companion skills at the stage where needed: `manage-systems` and
`retrieve-data` for discovery, `manage-acquisition` and `manage-jobs` for DAQ and
Job contracts, `create-dataset`, `edit-workspace`, `write-work` and `train-models`
for the saved procedure, and `manage-automations` when available for deferred agent
work. Use `use-anomx-api` for API conventions and the deployed schema. These skills
own detailed payloads and scientific APIs; do not invent endpoints or assume a
local source version is the deployed contract.

## 1. Understand the system and available data

Start in Anomx, before choosing a neural network or creating a recorder:

- Resolve the named System and relevant descendants through `/systems` and
  `/systems/explore`. Read descriptions, hierarchy and evidenced influences.
  Inspect direct `/systems/<id>/channels` links and relevant descendant branches;
  a parent with no directly attached channels can still contain measured systems.
- Discover existing Channels, recordings, Datasets, Jobs, Models and relevant
  Events. Use bounded, filtered reads and retain real object references. Reuse
  suitable recording and analysis work instead of creating duplicates. A catalog
  entry, a live value and stored historical coverage are different evidence.
- Inspect representative signal histories and metadata: physical meaning, units,
  scalar/array shape, timestamps, measured cadence, gaps, nonfinite values, sensor
  limits and operating regimes. Read existing event classifications as context;
  absence of labeled anomalies does not establish that the data are normal.
- Define what the detector should flag, which channels it covers, required
  response time, and expected behavior to distinguish. Record assumptions and
  inaccessible/missing data. Start with a useful bounded subsystem if the whole
  requested system is too large; identify the remaining coverage explicitly.

For vacuum, inspect pressure signals and available pump, valve, beam or machine
state context. Treat pump-down, venting and mode changes according to observed
context rather than labeling every transition a fault. Verify units and positive
pressure values before considering a log transform; do not silently clamp invalid
sensor readings or treat unrelated operating regimes as one stationary process.
Do not assume any particular XFEL channel, sampling rate or archive is available.

Save a short task checkpoint with system/channel references, existing Job choice,
coverage, intended data window, compute budget, quality criteria and next stage.
Read [the XFEL walkthrough](references/xfel-vacuum.md) for a concrete example and
a continuation prompt; its values and names are illustrative, not live inventory.

## 2. Establish DAQ first, then wait for usable data

Use one evolving Job for this workflow. If a suitable recording Job already
exists and can be extended, reuse it. If another owner supplies adequate recorded
data, consume it with permission and document that dependency; do not duplicate
physical acquisition merely to make everything appear in one Job.

Read `/jobs/build-options`. Resolve actual DAQ capacity, supported protocol/rate,
recordable channel shapes and a time-series store. Prepare a DAQ-first Job with
`job_type="data_acquisition"`, `acquisition_enabled=true`,
`workspace_enabled=false`, `is_active=false` and `run_now=false`. Configure its
DAQ Work with the selected channels, supported sampling rate, `record_data=true`
and the intended continuous or bounded mode. Leave anomaly detection and
forecasting off at this stage. Set retention/storage use deliberately.

For an operational request, start the prepared recording using the supported
Job action. Read back the Job, DAQ Work and actual run state, then inspect a
bounded stored history window. Verify advancing source timestamps, delivered
cadence and coverage for the selected channels. A successful start response or
an active flag is not proof of stored samples. Diagnose failed channels rather
than waiting indefinitely for a healthy flag to produce data.

Before waiting, write a measurable readiness gate based on the task:

- Required channels and aligned, usable observations; maximum gaps/staleness and
  an explicit resampling/missing-data policy.
- Enough independent temporal coverage for the input window, forecast horizon
  and chronological train/validation/test partitions, with useful examples of the
  operating regimes the detector is meant to handle.
- A finite collection deadline/storage budget, expected next check and action
  if delivery stalls or the necessary regime never occurs.

Measure readiness from stored data, not elapsed wall time alone. Existing history
may satisfy the gate immediately once its compatibility is verified. A small
initial recording may support a prototype without supporting operational event
generation. Keep that distinction in the checkpoint. While collecting, leave DAQ
running as intended and avoid repeatedly starting it or launching empty training.
Use the continuation procedure below when the wait outlasts the current turn.

## 3. Extend the same Job with training Work

After the data gate passes, create or reuse a channel Dataset with explicit,
observed start/end bounds. Channel datasets use `mode="automatic"`; resolve and
pin the version for each experiment. Verify a bounded preview and actual coverage.
A moving window is useful for inference; it must not silently change a completed
experiment's training population.

Enable only the Job's workspace feature via `PATCH /jobs/<id>/features` with
`workspace_enabled=true`. Preserve acquisition settings and channel bindings.
Use `edit-workspace` to save shared modules for data preparation, training,
evaluation and detection, with configuration inputs for their parameters.
Add a compute configuration through `/jobs/<id>/add-work` or `/job-works`;
do not replace the Job's `works` array. Read back the new Work reference and
verify DAQ still delivers samples. Compute added to an active Job starts disabled.

Choose a real compute integration/service before checking dependencies. Use a
bounded first training Run on that target, not an agent-shell training script.
Configure the entrypoint, `configuration.training=true`, inputs, timeout and a
finite data/epoch/candidate budget. Start it with `POST /job-works/<id>/run` and
retain the returned Run ID. Waiting on that Run does not require stopping DAQ.

Follow `train-models` for native Dataset/TimeSeries/model/scorer APIs and artifacts:

- Fit preprocessing on training data only. Partition time/independent segments
  before creating overlapping windows, avoiding target leakage across splits.
  Use validation for choices/calibration and keep the final test period untouched.
- Start with a meaningful inexpensive baseline, then a model suited to the signal
  and task. Preserve a user-requested architecture. Forecast residuals,
  reconstruction errors and direct range violations require different scoring
  interpretations; a successful fit is not itself anomaly detection.
- Persist the data version/range, channels/order/units, transforms, parameters,
  seed, package/runtime identity, predictions, residuals and replayable checkpoint.
  Use `work.artifact` for bounded files and record the actual workspace revision.

## 4. Inspect curves and decide whether the model is useful

Log actual measurements with `work.metric("train_loss", value, step=epoch)`
and validation loss when the trainer actually computes it. Record task metrics
against the baseline and save observed-versus-predicted, residual and score plots
as Run artifacts. Native `TorchForecastingModel.training_history` provides
training loss after fitting, not per-epoch validation or best-epoch selection.
Use a supported callback/adapter for those capabilities or state the limitation.
Never synthesize missing curves from a final scalar.

Inspect `/runs/<id>`, `/runs/<id>/telemetry`, logs and artifacts, and open the Run
for the user. Actually examine the curve points/plots: divergence, nonfinite
losses, plateaus, a widening training/validation gap, unstable residuals and
regime-specific errors. Telemetry may be sampled; inspect the saved detailed
artifact if a decision depends on omitted points. Low training loss alone is
not a promotion criterion.

Translate “nice” into a recorded decision with evidence:

| Gate | Evidence before enabling review events |
| --- | --- |
| Generalization | Validation supports the chosen model; final held-out metrics in meaningful units meet the task criterion against the baseline. |
| Detection usefulness | Calibrated scores and grouped episodes are interpretable across covered regimes. Known reviewed events, when available, support event-level precision/recall and delay checks. Without labels, report candidate burden and inspected examples, not anomaly accuracy. |
| Operational cost | Bounded shadow/replay runs meet latency/resource limits and an explicit acceptable candidate-event burden. |
| Reproducibility | The frozen model/checkpoint, preprocessing, threshold, data selection and procedure can be loaded and replayed on the inference target. |

Calibrate thresholds on a separate validation/calibration period or a verified
physical rule, not the test anomalies. Use bounded shadow inference that saves
scores/candidate episodes without creating review Events. Account for gaps,
stale sensors, mode changes, minimum duration, hysteresis and episode grouping.
A percentile is a calibration choice, not a guaranteed false-positive rate.

If the gate fails, retain the failed/poor result and change a justified input,
model or parameter within the experiment budget. Return to collection if data
are insufficient. Do not iterate endlessly or repeatedly tune on the held-out
test. Save the decision and next action even when there is no deployable model.

## 5. Enable automatic Events for review

Once the quality gate passes and ongoing detection is within the request, add
or enable an inference Work in the same Job. Keep training occasional/manual
unless recurring retraining was requested. Pin the accepted model/checkpoint,
transform and threshold configuration; do not load an unreviewed “latest” model.
There is no assumed promotion API: promotion here means saving and verifying
the selected inference configuration. ONNX publication via `work.publish_model`
is useful for `work.load_model`, but requires export parity; a research checkpoint
needs its explicit, tested loading procedure instead.

Inference reads fresh bounded recorded windows, applies the saved preprocessing,
model, scorer and detector, and groups contiguous deviations into episodes.
Persist/recover the processed timestamp and open episode state through an actual
available durable store or reproducible replay procedure. A local variable or
file in one Run is not automatically shared with the next. Include overlap for
model context without repeatedly emitting the same episode. Treat stale/invalid
input as a data-quality condition, not zero pressure or a model-confirmed fault.

Read `write-work`'s signal/run-evidence reference and `train-models`' findings
reference for host callbacks. Prefer `work.create_event(title, key=..., **evidence)`
for retryable episodes: the stable key is scoped to the Job and reuses an existing
Event. Derive it from a stable detector identity, affected channel/group and
canonical episode onset, not the Run ID, current clock or moving window start.
Creation with an existing key returns the reference; it does not refresh evidence.
Use `work.update_event` for supported episode updates. `work.finding` creates
independent findings and does not provide the same keyed deduplication.

Each Event needs a concise explanation, observed/expected values, score and
threshold basis, source timestamps, bounded episode/evidence window, units,
model/data versions and affected channel/system relationships. Use `sources`
for evidence references; sources alone do not attach channels/charts. The host
adds Job/Run provenance. Verify the persisted Event through `/events/<reference>`.

Generated Events start as pending, unclassified novelties for review. A detector's
metadata `kind` is not a canonical Event classification. Retain/configure eligible
Job reviewers; do not mark Events approved or cast a human vote. Autonomous
accounts may submit their own review only under their separate review assignment
and permission. Setup is not a reason to self-approve its outputs. Feed actual
review feedback into later calibration/evaluation with versioned changes.

Configure inference `schedule_mode="interval"`, `frequency_hz=1 / seconds`,
`enabled=true` and a bounded timeout; keep the parent Job active. This frequency
is independent of DAQ sampling. Verify successive scheduled Runs and their actual
runtime/output evidence, rather than calling manual runs a working schedule.
Read back the final settings without repeatedly resetting `next_run_at`.
Verify a genuine triggered Event when one occurs; zero candidates is a valid
result. Never manufacture an operational anomaly just to demonstrate the path.
Report event persistence as unverified if no real episode has exercised it.

## Continue autonomously across waits

Maintain a compact, task-specific checkpoint in the persistent brain, with its
essential state also available to any future scheduled agent via explicit object
references and saved workspace/report artifacts. Include: phase, system/channels,
Job/Work/Run/Dataset/model references, versions, readiness and quality gates,
budgets/deadline, last observed sample time, uncertain mutations and next action.
Descriptive phases such as collecting, training, evaluating, shadow and detecting
are workflow notes, not invented API status values.

For a short wait, check bounded status/history with backoff. For an authorized
unattended continuation, use `manage-automations` and an Anomx planned prompt
(`/agents/planned-prompts`) with the saved references, exact next gate/action,
next check time and stopping condition. Reuse an existing continuation rather
than creating duplicates. A one-shot next check often suffices; recurring checks
must be bounded by completion, a deadline or a concrete blocker. Read back the
saved schedule and its ownership/permissions. A `done_statement` is notification
text, not an automatic predicate that ends periodic work: explicitly deactivate
the setup continuation once it finishes or cannot proceed. Do not deactivate
the requested ongoing DAQ/inference Job when retiring its setup continuation.

On resume, refresh mutable Job/Run/data state and reconcile uncertain writes
before retrying. Advance only the next justified stage. Do not recreate Jobs,
duplicate training runs, restart discovery or retrain at every check. If the
background account cannot perform a required action, save the prepared work and
report that specific blocker; do not schedule an endless retry or bypass policy.
Without a supported, authorized continuation, report the saved next action and
that automatic follow-up is not scheduled.

Notify on stage changes, failures, completion or required input. Finish each
handoff with links to the Job and latest Run, actual data/model coverage, the
gate result, schedule state and any pending review Events. Distinguish “recording
and waiting”, “trained”, “passed evaluation”, and “detecting with verified Runs”.
Automatic retraining must keep the previous accepted detector until a new
candidate passes the same gate; model version growth alone is not improvement.
