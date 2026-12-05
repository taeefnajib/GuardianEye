# Privacy, safety and responsible use

GuardianEye is a **decision-support prototype** for demonstration with public
research datasets. It is **not** a medical device, it does not diagnose
injury, and it does not replace staff observation, established emergency
procedures, or professional assessment.

## What the system does and does not claim

| It does | It does not |
| --- | --- |
| Flag a *potential fall* for human review based on model outputs | Confirm that a fall happened |
| Show the model evidence (scores, timestamps) behind each alert | Detect injury, measure vital signs, or infer health status |
| Simulate a notification, clearly labelled `SMS simulated` | Send SMS or contact emergency services |
| Record reviewer feedback (false positive / reviewer-confirmed) | Treat model output as staff confirmation |

The *Detection activity* waveform plots the hybrid detection score. It is an
AI detection signal, **not** an ECG, heartbeat, pulse or any physiological
measurement.

## Data handling

- Only public datasets are used, within their licences (see
  [dataset-catalogue.md](dataset-catalogue.md)). Raw datasets, derived clips,
  feature caches and model weights are excluded from Git (`.gitignore`).
- No identity recognition, face recognition, or attribute inference is
  performed. Pose keypoints are used only to describe body configuration.
- All processing runs locally. No footage is uploaded to external services.
- The incident store (`artifacts/guardianeye.sqlite3`) holds scores,
  timestamps and reviewer feedback only — no frames or video. Delete the file
  to remove all incident history.
- Do not use footage of real residents without documented authorisation and
  appropriate consent. Do not place cameras in bathrooms, bedrooms or other
  private spaces as part of this prototype.

## Model limitations to communicate

- Public fall datasets are typically **staged** by healthy adult volunteers;
  results do not establish real-world aged-care performance.
- Thresholds in `configs/guardianeye.yaml` are tuned on a small validation
  split and are **not clinically validated**.
- The pose branch can fail under occlusion, unusual viewpoints, multiple
  people, or poor lighting; the video classifier was trained on a single
  dataset with one camera setup and may not generalise to new environments.
- Every alert requires human review.

## Notification semantics

Notification states are kept distinct: `not_configured`, `simulated`,
`queued`, `provider_accepted`, `delivered` (only with a provider delivery
receipt), `failed`. The prototype only ever produces `simulated` (or
`not_configured`). Real SMS integration is intentionally not implemented.
