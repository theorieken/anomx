# Walkthrough: “Set up anomaly detection for the vacuum system at XFEL”

This example shows the decisions and saved outputs, not a preconfigured XFEL
installation. Resolve all references, services, channels, rates and times from
the connected platform. The prompt requests an operational setup; a request to
only describe or prepare the setup stops before activation.

## Discover and start recording

Search Anomx Systems for XFEL and vacuum, then inspect the relevant branches,
their channels, existing recording Jobs and reviewed Events. Resolve ambiguous
facility names before acquisition. Select a meaningful initial pressure group
and any available operating-state channels. Record which parts of the vacuum
system remain outside that initial coverage.

Inspect a small history window for units, positive pressure readings, cadence,
missing values, sensor floors and state transitions. A requested rate is not a
measured rate. Match the available DAQ service and time-series store, reuse an
appropriate recording Job or create the DAQ-first Job described in the skill,
then verify that stored timestamps advance. Do not enable built-in detection
flags as a substitute for the later custom training/inference procedure.

Record an explicit data gate, for example enough aligned history to support the
chosen lookback/horizon and all three temporal splits, plus observed coverage of
the intended operating modes. Choose actual limits from the data and response
requirements; neither “one hour” nor “one thousand rows” universally suffices.
If the machine remains in one mode, narrow and label the detector's operating
scope rather than claiming validation for unseen modes.

## Extend the Job when the data gate passes

Resolve a Dataset version for the observed training interval. Enable Workspace
while preserving DAQ, and save modules such as `prepare.py`, `train.py` and
`detect.py`. These are suggested workspace filenames, not installed helpers.
Add a one-shot training configuration pointing at `train.py`, with explicit
inputs and the discovered compute target. Run it within the saved budget.

For an unspecified model, compare a simple baseline with a small forecasting
model if the pressure dynamics justify forecasting. A log-pressure transform
may help with multiple orders of magnitude once units and invalid values are
handled explicitly. Include operating state only when available and aligned;
do not fabricate contextual inputs. Save the mapping and transformations for
identical inference behavior. If the user asks for an LSTM, train an LSTM and
retain the baseline comparison.

Inspect the Run's actual training/validation curves and predictions. Falling
training loss with rising validation loss suggests overfitting, so it does not
pass the gate. If validation loss is only measured after training, show that
scalar and the real training history rather than inventing a validation curve.
Evaluate the chosen model on held-out data, then run bounded shadow scoring to
inspect grouped pressure excursions and the expected reviewer workload. Reviewed
venting/pump-down Events help distinguish expected transitions; they are not
automatically examples of equipment failure.

## Start detection and review

After a documented quality decision, add the inference configuration pointing
at `detect.py`, pinned to the accepted artifact and threshold. It reads recent
recorded windows, checks data quality, scores deviations and emits one Event per
meaningful episode with a stable key. The Event explains the pressure deviation,
attaches the actual affected channels and evidence interval, and carries model,
Dataset and Run provenance. It remains a pending novelty until reviewed.

Use a measured cadence that meets the response-time target and selected compute
capacity. Verify multiple scheduled Runs while DAQ continues. If no real episode
occurs, report successful scoring with zero candidates and the unexercised Event
creation path. Do not inject a fake pressure fault into operational Events.

## Example deferred-agent prompt

When unattended continuation is authorized and cannot finish in the current
turn, replace every placeholder below with actual saved references and explicit
limits. Save it as an Anomx planned prompt using the supported scheduling schema;
the prose itself does not schedule anything.

> Continue anomaly-detection setup for System <system-reference>, using existing
> Job <job-reference> and checkpoint <accessible-checkpoint-reference>. Read
> how-to-anomaly-detection. The current phase is <phase>; required channels,
> readiness/quality criteria, experiment budget and deadline are <saved-details>.
> Inspect the current Job, latest Run <run-reference-if-any> and bounded stored
> data since <last-observed-time>. Reconcile any pending mutation before retrying.
> If data are not ready, record measured progress and the next justified check
> without launching training. If ready, extend this same Job with bounded training
> Work, inspect real curves/evaluation, and enable scheduled inference with pending
> review Events only after the documented gate passes. Keep DAQ running as agreed.
> Reuse saved resources and active runs. Persist stage results and actual references.
> Notify only on a stage change, completion, failure or a required decision.
> Stop setup checks on verified scheduled detection, <deadline>, exhausted
> <budget>, or a blocker that needs external action. Deactivate this setup
> continuation when stopping; preserve the requested acquisition/detection.

At handoff, report the actual state, for example: “Recording is verified for the
selected pressure channels; training is waiting for the required mode coverage.
The saved continuation will check at <verified-local-time>.” After completion,
link the Job, evaluation Run and accepted model, report verified scheduled Runs,
the covered operating regimes and current pending review Events or zero candidates.
