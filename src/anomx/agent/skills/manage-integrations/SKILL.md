---
name: manage-integrations
description: Discover configured Anomx integrations, inspect connector capabilities and health, and choose compute, storage or hosted AI models for jobs and datasets.
metadata:
    title: Manage Integrations
    requires_platform: true
    keywords: integration, connector, Maxwell, compute, filesystem, storage, credentials, AI backend, model provider
---

# Integrations and capabilities

Read `use-anomx-api`. `GET /integrations/connector-catalog` describes available
connector types; `GET /integrations` lists connections accessible to this user.
A catalog entry is not a configured connection. Inspect the selected integration's
`connector.kind`, `connector.key`, `is_active`, `state`, and `health_details`.
Do not print its config wholesale: it can contain credentials. Use the existing
integration's canonical reference, not a connector UUID, as the destination.

- Compute: `connector.kind=compute_system`. Maxwell is a compute integration;
  it is not a local CPU/GPU NodeService. `GET /integrations/<id>/compute-usage`
  reports utilization. Select it as Work `compute_integration`, leaving
  `compute_service=null`; dispatch heavy code through `work.compute`.
- Filesystems: follow `browse-files` for the integration's external tree. That
  tree is not mounted in the agent workspace. `/integrations/storage-destinations`
  lists supported output destinations; it does not enumerate training files.
- DAQ: use `GET /jobs/build-options` for available acquisition services/stores,
  `retrieve-data` for channel discovery and `manage-acquisition` for recording.
- AI backends: `connector.kind=ai_backend` serves a model catalog through
  `GET /integrations/<id>/models`; import with `POST` to that endpoint and a
  returned `model` identifier. Select by capabilities: `chat` for agent language
  settings, `inference` for hosted models in jobs via `work.infer_model(...)`.
  Read the imported model's live `/models/models/<id>/definition`. AI backends
  are not Work `compute_integration` destinations. Use `manage-jobs` for saved
  inference configurations and `use-helmholtz-model-zoo` when available for HMZ.
  Legacy `/integrations/llm-options` and `/integrations/<id>/language-models`
  remain language-only; they do not enumerate all hosted inference models.

`POST /integrations/<id>/check-connection` refreshes connection health when needed;
it does not prove that a training workload has its dependencies. Reuse authenticated
connections. Credentials belong in the platform's integration settings UI; never
request passwords or tokens in conversation, store them in Work, or work around a
permission denial. Do not reset a working integration merely because a job failed.

For Maxwell, `configuration.runtime_profile` on Work selects `base`, `ml`, or
`darts`. Training Work defaults to `ml` (CPU PyTorch, ONNX, ONNX Runtime); use
`darts` for Darts models, and explicit `ml` for ONNX inference. The platform prepares
and caches a versioned environment before executing the compute block. First-time
setup needs extra time; allow a bounded 30-minute timeout for bootstrap and initial
training, then use a smaller timeout for warm runs. Runtime provisioning errors
are failures, not reasons to put repeated pip installs into job code.
These managed profiles target CPU partitions; verify a suitable runtime and GPU
allocation explicitly before promising GPU acceleration.

Follow `manage-jobs` for orchestration and `train-models` for model execution,
evaluation and publication. Report target identity, actual run state, and missing
capabilities separately from whether the integration is merely reachable.
