---
name: manage-jobs
description: Summarize, configure, run and diagnose Anomx jobs, including reusable and scheduled inference through generic AI backend integrations.
metadata:
    title: Manage Jobs
    hidden: true
    system: true
---

# Manage jobs

A Job owns one shared Python workspace and two independent features: data acquisition and workspace execution. Its compute Work objects (`JobComponent`) are **configurations**, not separate repositories. Each configuration selects an entrypoint in the shared files, command-line arguments, timing, and an execution target. Many configurations may call the same `main.py` with different arguments. Acquisition retains its channel/recording settings. Every execution creates a Run in the job’s linked Project with a frozen workspace revision and configuration snapshot. Use `edit-workspace` for file changes and `train-models` for modeling with native Dataset/TimeSeries/model/scorer APIs. Do not confuse user jobs with `/system/jobs`, which are platform maintenance tasks.

## Match the depth to the request

- **“How are my jobs doing?”** Read `GET /jobs` once with a bounded `limit` and
  `response_fields` selecting `name`, `_anomx.object_reference`, `status`,
  `status_message`, `is_active`, `channel_count`, `last_checked_at`,
  `acquisition_health_expires_at`, `details.measured_health.state`,
  `details.measured_health.checked_at`, `details.measured_health.affected_channels`,
  `active_run.status`, `active_run.started_at`, `latest_runs.status`, and
  `latest_runs.error_message`. These paths apply to each job in the bare array.
  Open the main relevant jobs in tabs immediately, then summarize the returned
  states and warnings. Follow pagination only as needed for the requested scope;
  label a partial overview. A reported running state is not independently verified
  end-to-end delivery. Stale health is uncertainty, not proof of health or failure.
  A warning or failed run can be reported directly; it does not require an audit.
- **“Why did this job fail?”** Read that job and its latest failed Run/error.
  Follow the specific failure into relevant logs or configuration. Stop when the
  supported explanation and useful next action are clear.
- **“Check that recording really works.”** Inspect the job plus bounded recent
  storage/history with timestamps and run IDs. This explicitly asks for deeper
  verification; follow `manage-acquisition` for those checks.
- **“Start this job.”** Read its state, open its tab, perform the authorized start,
  and verify the resulting state. Do not wait for an indefinitely running job to
  finish. Verify sample delivery when it is part of the requested outcome.

For an overview, skip build options, unrelated memories, per-channel rates,
stored waveforms, run/configuration comparisons, and repeated health polling.
If one targeted follow-up is necessary, share the initial result before it.
Only expand further for a concrete unresolved question or explicit audit request.

## Configure and operate jobs

First distinguish the workspace's compute destination from a hosted AI model's
provider. For jobs using AI backend integrations, read
[hosted AI models in jobs](references/ai-backends.md): discover the live catalog,
import a model with the `inference` capability, inspect its live definition, and
call `work.infer_model(...)` from the saved workspace. The model reference selects
the AI integration; `compute_integration` only selects a compute system. A light
provider-only workflow can run on the task worker with
`configuration.execution_target="local"`; preprocessing may independently need
a compute service. For Helmholtz Model Zoo details, use `use-helmholtz-model-zoo`
when available. Chat-only models require their chat workflow and are not usable
through the hosted inference callback merely because they are AI backends.

For jobs that execute scientific code themselves, resolve the actual compute
integration/service early and prefer remote execution unless the user asks for
local work. Choose the target before
ML dependency checks or large reads. Agent-shell libraries are not worker
capabilities: a missing Torch import there must not trigger a scratch ML install
or block a remote job. The whole workspace entrypoint runs on its selected compute target. Import scientific modules there.
Use a small bounded Run on the selected target to check its real environment and
then perform useful work. Do not replace a requested saved Job with an ad hoc
agent-shell training script.

Read [job contracts](references/jobs.md) and `GET /jobs/build-options` before creating or restructuring a job. This resolves real DAQ services, stores and protocol limits. Retrieve an existing job before patching it and preserve unrelated configuration and bindings. Choose actual capabilities and validate units, timing and channel shape before enabling recording or analysis.

Use `start`/`resume` under `/jobs/<id>/...` to activate schedules, and `pause`/`stop` to deactivate. `POST /job-works/<id>/run` executes a selected configuration once. `/jobs/<id>/run` is only a convenience when exactly one execution item is available. Creation accepts `run_now`, not `start_immediately`. Prepare inactive jobs with `is_active=false` and `run_now=false` when only setup is requested. A request to execute authorizes the appropriate action under the active runtime policy.

Persist Job/Work/Run references, target and shared workspace revision as soon as
they exist. Check the outcome of an uncertain mutation before retrying it; do not
create duplicate Jobs or Runs merely because a response timed out. Retrieve the
job after an action, then inspect its Run, errors and timestamps. An accepted action is not evidence that live acquisition has produced samples. Verify bounded history/storage and correlate run IDs. Keep component/code versions, configuration snapshots and model artifacts in explanations. Use `inspect-platform` when available for worker/bus problems, and `investigate-findings` for anomaly evidence.

For recording, read `manage-acquisition`; for compute destinations and external
storage, read `manage-integrations`; for package APIs and custom procedures, read
`write-work`. Keep these responsibilities distinct while composing one job:
continuous DAQ, occasional training, and frequent inference can run at different
times. A compute Work interval is a frequency in Hz (`1 / seconds`), not the DAQ
sample rate. Inspect `schedule_mode`, `enabled`, `next_run_at` and actual run state.
Do not patch the whole `works` array just to append one procedure to a running job.
Use `/jobs/<id>/add-work` or `POST /job-works` with the parent job reference, then
retrieve the saved Work and verify the existing acquisition remains unchanged.


Read the signal-driven jobs reference in `write-work` for a listener plus a conditional recorder, published outputs and run evidence. Use `mount_job_workspace` to check out the editable draft.

The compact job workspace shares the full-page layout and Cowork sidebar with apps, with no per-Work tabs. Its menu lists **Configurations**
when Workspace is enabled, followed by **Data acquisition** and **Workspace**
switches. Configurations open as dialogs; Add is last in the nested menu. The
fourth creation option, **Other**, opens an empty IDE. DAQ-only shows acquisition
settings and the channel state table; workspace-only shows Runs and IDE; combined
jobs show acquisition, Runs, and IDE with DAQ settings inside acquisition.

Use `PATCH /jobs/<id>/features` with `acquisition_enabled` and/or
`workspace_enabled`. Turning a feature off cancels its active work and excludes
its configurations from scheduling, while preserving files and settings. Turning
DAQ on creates an empty, disabled acquisition definition if none exists; select
channels and validate settings before enabling it. Never interpret toggling a
feature as authorization to start a run.

Create a blank workspace with `job_type="advanced"`, `workspace_enabled=true`,
`acquisition_enabled=false`, `is_active=false`, and `works=[]`. Add compute
configurations through `/jobs/<id>/add-work` with `kind="compute"`, `entrypoint`,
`configuration.arguments` (an ordered string array, exposed as `sys.argv[1:]`),
`schedule_mode`, `frequency_hz`, compute target and `timeout_seconds`. Files live
at `/jobs/<id>/workspace`; do not create one copy for each configuration. A
configuration added to an active job starts disabled. Datasets, training logic,
and resource-specific code belong in the shared workspace, not a job settings
form. Preserve legacy configuration fields unless deliberately changing them.
