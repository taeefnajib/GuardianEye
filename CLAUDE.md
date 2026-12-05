# GuardianEye --- Claude Code Project Guide

> **Product:** GuardianEye\
> **Tagline:** Intelligent fall detection. Faster awareness. Safer
> care.\
> **Project type:** Portfolio-grade computer vision and aged-care
> monitoring prototype\
> **Initial scope:** One camera view, selectable test videos, hybrid
> fall detection, real-time event alert, and an incident-focused
> dashboard.

This file is the project-level guide for Claude Code. Treat it as the
source of truth for the product's goals, architecture, engineering
conventions, and implementation priorities. Before making substantial
changes, inspect the existing repository and adapt to its established
patterns rather than replacing working code unnecessarily.

------------------------------------------------------------------------

## 1. Product vision

GuardianEye is a computer vision prototype that analyses a selected
CCTV-style video and identifies **potential falls**. It combines:

1.  **YOLO pose estimation** to detect a person and extract body
    keypoints over time.
2.  **A video-based temporal classifier** to learn motion patterns from
    short frame sequences.
3.  **A fusion and event-decision layer** to combine the two model
    signals, apply temporal logic, and avoid treating a single unusual
    frame as a fall.

The web application should make the system easy to demonstrate:

-   The user chooses a test video from a curated list.
-   The video plays in one large camera panel.
-   The inference service analyses the video as it plays.
-   A live signal-style graph runs while monitoring is active.
-   When the system detects a potential fall, the graph visibly
    rises/spikes and an alert appears.
-   The incident panel shows the timestamp, model outputs, confidence
    information, and a short explanation of the evidence.
-   A notification workflow can be demonstrated in **simulation mode**
    initially. Never claim an SMS was sent unless a real provider
    confirms the relevant status.

GuardianEye is a **decision-support prototype**, not a medical device, a
diagnosis system, or a replacement for staff observation, emergency
procedures, or professional assessment.

### Important UI wording

The requested ECG-like visual is a decorative **detection activity
waveform**, not a real electrocardiogram and not a measurement of heart
activity or vital signs. Label it clearly, for example:

-   `Detection signal`
-   `Event activity`
-   `Model activity`

Do not label it `ECG`, `heartbeat`, `pulse`, or imply that the camera
can measure cardiac activity. It can remain flat/low during ordinary
monitoring and rise or spike when a potential fall event is detected.
Use a calm, professional visual style rather than a medical-monitor
imitation.

------------------------------------------------------------------------

## 2. MVP scope

### In scope

-   One camera/video player at a time.
-   A curated list of local test videos.
-   Play, pause, restart, seek, and select another video.
-   A single video-analysis pipeline aligned with playback time.
-   Person detection and pose keypoint extraction using a YOLO pose
    model.
-   A temporal video classifier.
-   Hybrid fusion of pose and video-classifier outputs.
-   A temporal event state machine with configurable thresholds and
    cooldown.
-   Bounding-box and skeleton overlays where supported.
-   A detection activity waveform that changes with model output and
    rises on a confirmed candidate event.
-   A prominent potential-fall alert with timestamp.
-   Incident history for the current demo session.
-   A model/debug panel showing component scores and system status.
-   Simulated SMS status, visibly marked as simulated.
-   A reproducible offline demo that works without a live CCTV camera or
    external SMS account.

### Explicitly out of scope for the first version

-   Multiple simultaneous camera feeds.
-   Real CCTV/RTSP deployment.
-   Real emergency dispatch or automatic calls to emergency services.
-   Production SMS to real emergency contacts.
-   Resident identity recognition or face recognition.
-   Medical diagnosis, injury detection, or claims about a person's
    health.
-   Automatic identification of a resident from footage.
-   Continuous monitoring of real residents.
-   Production-grade multi-facility tenancy and access management.

Keep interfaces modular so these capabilities could be explored later,
but do not build them prematurely.

------------------------------------------------------------------------

## 3. Primary user journey

1.  User opens the GuardianEye dashboard.
2.  User selects a sample video from the **Test video library**.
3.  The video metadata is displayed: title, dataset/source, activity
    label if known, duration, and licence/provenance note.
4.  User presses **Start monitoring** or **Play**.
5.  The video begins and the analysis pipeline processes frames in sync
    with playback.
6.  The UI displays the current video, optional pose overlay, inference
    status, and detection activity waveform.
7.  If the hybrid event engine identifies a potential fall:
    -   Create one incident event.
    -   Capture the video timestamp and model evidence.
    -   Raise the detection activity waveform.
    -   Display a clear alert banner/toast and add an incident card.
    -   Mark the notification as `SIMULATED` unless a real SMS
        integration has explicitly been configured and confirmed.
8.  User can review the incident, jump to the relevant timestamp,
    dismiss/acknowledge the alert, or mark it as a false positive for
    evaluation.
9.  User can restart the video or select another test clip.

### Important playback/inference requirement

The analysis timeline must correspond to the video playback timeline.
Avoid processing the entire video immediately and showing alerts before
the player reaches the event. For the MVP, the backend may process
frames in batches, but event timestamps must be mapped to media time and
the frontend must reveal the event when playback reaches that timestamp.

------------------------------------------------------------------------

## 4. Suggested application layout

Use a polished dark interface suitable for a computer-vision monitoring
product.

### Main dashboard

**Header** - GuardianEye wordmark. - System state: `Ready`,
`Loading model`, `Monitoring`, `Alert`, or `Error`. - Demo mode
indicator.

**Main camera panel** - One large 16:9 video player. - Video selection
control above or beside it. - Play/pause/restart controls. - Current
playback time and duration. - Optional person bounding box and skeleton
overlay. - A subtle `DEMO VIDEO` label.

**Detection activity panel** - Wide waveform/chart beneath the video. -
Flat/low activity during normal periods. - Activity varies with model
confidence or event score. - A clear rise/spike at a potential-fall
event. - Event markers aligned to video timestamps. - This is an AI
detection signal, not an ECG or vital-sign display.

**Incident panel** - Current alert state. - Event timestamp. - Event
score and component scores. - Short evidence summary based only on model
outputs. - Acknowledge and false-positive feedback actions.

**Test video library** - List or dropdown of available videos. - Display
a human-readable label, source dataset, activity class, duration, and
availability. - Clearly distinguish `Fall`, `Non-fall`, and
`Unknown/unverified` labels. - Never infer a label from a filename alone
unless the dataset documentation confirms it.

### Visual direction

-   Dark navy/charcoal background.
-   Teal/cyan as the primary technology accent.
-   Amber for a potential event requiring review.
-   Red reserved for a high-priority alert state, not ordinary model
    activity.
-   Green for healthy/ready system status.
-   Clear typography, restrained borders, consistent spacing, and
    accessible contrast.
-   Avoid excessive neon, flashing effects, or alarming animations.
-   Make the interface responsive, but prioritise desktop because the
    main workflow is video review.

------------------------------------------------------------------------

## 5. Technical architecture

Keep the frontend, API, and inference pipeline separated.

``` text
                    ┌────────────────────────────┐
                    │       Next.js UI           │
                    │ Video player / waveform    │
                    │ Alerts / incident history  │
                    └──────────────┬─────────────┘
                                   │ REST + WebSocket
                    ┌──────────────▼─────────────┐
                    │       FastAPI API          │
                    │ Video catalogue            │
                    │ Session / event management│
                    │ WebSocket event publishing │
                    └──────────────┬─────────────┘
                                   │
                    ┌──────────────▼─────────────┐
                    │     Inference worker       │
                    │ Frame sampling / OpenCV    │
                    │ YOLO pose + tracking       │
                    │ Video classifier          │
                    │ Fusion / event state       │
                    └──────────────┬─────────────┘
                                   │
             ┌─────────────────────┴────────────────────┐
             │                                          │
    ┌────────▼─────────┐                      ┌─────────▼────────┐
    │ Model artefacts  │                      │ Event store      │
    │ Weights/configs  │                      │ SQLite initially │
    └──────────────────┘                      └──────────────────┘
```

### Recommended stack

  -----------------------------------------------------------------------
  Area                    Initial choice          Notes
  ----------------------- ----------------------- -----------------------
  Frontend                Next.js + TypeScript    Single-page monitoring
                                                  dashboard

  UI                      Tailwind CSS +          Consistent accessible
                          shadcn/ui               components

  Video playback          HTML5 video             Local demo files first

  Charts                  Recharts or lightweight Detection activity
                          custom SVG              waveform

  Backend                 Python + FastAPI        REST API and WebSockets

  Video processing        OpenCV                  Decode, sample, resize,
                                                  timestamp frames

  Pose model              Ultralytics YOLO Pose   Person keypoints and
                                                  bounding boxes

  Tracking                ByteTrack, if useful    Track a person
                                                  consistently across
                                                  frames

  Video classifier        PyTorch                 Temporal model trained
                                                  on clips

  Data handling           NumPy, pandas           Features, manifests,
                                                  evaluation

  Initial event DB        SQLite                  Simple local demo
                                                  persistence

  Later DB                PostgreSQL              Only when needed

  Packaging               Docker                  Reproducible services
  -----------------------------------------------------------------------

Do not add Redis, Kafka, Kubernetes, cloud infrastructure, or a complex
microservice framework to the MVP unless a demonstrated need appears.

------------------------------------------------------------------------

## 6. Hybrid fall-detection design

The core technical contribution is a hybrid model that combines
pose-derived movement features with a video classifier.

### Branch A: YOLO pose estimation

Use a suitable YOLO pose checkpoint to extract, per sampled frame:

-   Person bounding box.
-   Keypoint coordinates.
-   Keypoint confidence values.
-   Person confidence.
-   Optional track ID.

Use the keypoint format expected by the selected model. Do not assume
all pose models use the same keypoint order or skeleton definition.

Potential pose-derived features:

-   Torso orientation relative to the image plane.
-   Shoulder and hip positions.
-   Hip-centre vertical displacement.
-   Body bounding-box width/height ratio.
-   Change in torso angle over time.
-   Keypoint displacement over a temporal window.
-   Approximate body-centre velocity.
-   Keypoint visibility/confidence.

Normalise coordinates relative to frame dimensions. Handle
missing/low-confidence keypoints explicitly. Do not silently treat
missing keypoints as real coordinates.

### Branch B: Video-based temporal classifier

Start with a manageable baseline, then compare more sophisticated
models.

Candidate experiments:

1.  CNN frame encoder + LSTM.
2.  CNN frame encoder + GRU.
3.  3D CNN, if compute and dataset volume permit.
4.  Skeleton-based ST-GCN as a later experiment.

For the first practical version, a pretrained image backbone applied to
sampled frames plus an LSTM is a reasonable baseline. Keep the model
behind a common inference interface so the architecture can be changed
without rewriting the application.

The classifier should consume a clip/sequence, not a single isolated
frame. Its output should include a score and the temporal window it
represents.

### Branch C: Fusion and event decision

Do not simply average arbitrary confidence scores and call the result a
probability. Calibrate component outputs on validation data and document
the fusion method.

A configurable starting approach:

``` text
pose_score       = pose_branch.predict(pose_sequence)
video_score      = video_branch.predict(video_clip)

hybrid_score     = calibrated_fusion(
    pose_score,
    video_score
)

event_candidate  = temporal_event_engine.update(
    score=hybrid_score,
    media_timestamp=current_media_time
)
```

The fusion strategy may begin with a weighted score or a small
validation-trained meta-classifier. Compare alternatives experimentally.

### Event state machine

Use explicit states, for example:

-   `IDLE`
-   `POSSIBLE_EVENT`
-   `FALL_CANDIDATE`
-   `ALERTED`
-   `COOLDOWN`

The event engine should: - Require evidence across multiple sampled
frames/windows. - Use configurable thresholds and temporal
persistence. - Avoid creating duplicate alerts for one continuous
event. - Apply a cooldown after an event. - Allow a candidate to return
to normal if later evidence contradicts it. - Keep the original model
scores and timestamps for evaluation. - Distinguish model classification
from staff confirmation.

Do not hardcode thresholds as if they are clinically validated. Store
them in configuration and tune them against a held-out validation set.

### Overlay and explainability

The application may show: - Person bounding box. - Pose skeleton where
keypoint confidence is sufficient. - Pose branch score. - Video
classifier score. - Hybrid event score. - Current event state.

The UI should say `Potential fall detected` rather than
`Person has fallen` or `Injury detected`.

------------------------------------------------------------------------

## 7. Dataset research and management

Candidate sources:

1.  **Le2i Fall Detection Dataset** (often written Le2i).
2.  **CAUCAFall**.
3.  **Kaggle Fall Detection Dataset**\
    https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset
4.  **Kaggle Fall Video Dataset**\
    https://www.kaggle.com/datasets/payutch/fall-video-dataset/data
5.  Other suitable public fall-detection datasets discovered during
    research.

Do not assume that every dataset is freely redistributable, suitable for
commercial use, or directly compatible. Before downloading or using a
dataset, record: - Official source and citation. - Licence and permitted
uses. - Access/download requirements. - Whether redistribution is
allowed. - Subject count, video count, camera/viewpoint information, and
recording environment where documented. - Label definitions and
annotation quality. - Whether videos are staged or naturally
occurring. - Any restrictions on derived models or public demos.

### Dataset ingestion rules

Create a dataset manifest rather than scattering hardcoded paths
throughout the code.

Suggested structure:

``` text
data/
  raw/                  # Original files; do not commit large datasets
  processed/            # Derived clips/features; generally do not commit
  manifests/
    videos.csv
    datasets.yaml
  splits/
    train.csv
    validation.csv
    test.csv
```

Suggested manifest columns:

``` text
video_id
relative_path
dataset_name
source_url
licence
activity_label
subject_id
recording_id
camera_view
fps
duration_seconds
annotation_status
notes
```

Use `Unknown` when metadata is unavailable. Do not invent subject IDs,
labels, licences, or timestamps.

### Data leakage prevention

-   Split by subject, recording session, or original source video---not
    by randomly sampled frames.
-   Keep near-duplicate clips in the same split.
-   Prefer a cross-dataset test: train/validate on some datasets and
    reserve a separate dataset for external evaluation.
-   Document dataset-specific label mapping.
-   Inspect class balance and video quality before training.
-   Keep a record of exclusions and preprocessing steps.

The Kaggle datasets and research datasets may have different label
conventions. Create a documented label mapping and do not assume they
are directly interchangeable.

### Dataset tooling

Build scripts that can: - Inspect video metadata. - Generate
thumbnails/contact sheets for manual review. - Validate file
readability. - Extract clips or frames at a configurable sampling
rate. - Generate pose sequences. - Create subject/recording-aware
splits. - Produce a dataset summary report.

Do not commit raw datasets, private footage, or large model weights to
Git. Add appropriate `.gitignore` entries and document how to obtain
each dataset lawfully.

------------------------------------------------------------------------

## 8. API and event contracts

Keep API responses typed and versionable.

Potential endpoints:

``` text
GET    /api/videos
GET    /api/videos/{video_id}
POST   /api/sessions
POST   /api/sessions/{session_id}/start
POST   /api/sessions/{session_id}/stop
GET    /api/sessions/{session_id}
GET    /api/incidents
GET    /api/incidents/{incident_id}
POST   /api/incidents/{incident_id}/acknowledge
POST   /api/incidents/{incident_id}/feedback
WS     /ws/sessions/{session_id}
```

A WebSocket may publish events such as:

``` json
{
  "type": "inference_update",
  "session_id": "demo-session-001",
  "media_timestamp_seconds": 12.4,
  "pose_score": 0.31,
  "video_score": 0.76,
  "hybrid_score": 0.68,
  "event_state": "POSSIBLE_EVENT"
}
```

Potential incident event:

``` json
{
  "type": "potential_fall",
  "incident_id": "incident-001",
  "session_id": "demo-session-001",
  "video_id": "sample-001",
  "media_timestamp_seconds": 14.8,
  "pose_score": 0.84,
  "video_score": 0.91,
  "hybrid_score": 0.89,
  "status": "awaiting_review",
  "notification_mode": "simulated"
}
```

These are illustrative contracts. Use proper Pydantic models and
generated IDs in the implementation. Do not use hardcoded demo IDs in
production logic.

### Notification status semantics

Keep these states distinct:

-   `not_configured`
-   `simulated`
-   `queued`
-   `provider_accepted`
-   `delivered` (only if the provider supplies a delivery receipt)
-   `failed`

A provider accepting a message is not necessarily the same as delivery.
The UI must use precise wording. In demo mode, show `SMS simulated` or
`Demo notification`, never `SMS sent`.

------------------------------------------------------------------------

## 9. Evaluation and success criteria

Do not evaluate the project using accuracy alone. Fall datasets can be
imbalanced, and a high accuracy score can hide poor fall recall or too
many false alarms.

Report at least:

-   Precision.
-   Recall/sensitivity.
-   F1 score.
-   Confusion matrix.
-   False positives per video-hour, where meaningful.
-   Detection latency from annotated event time.
-   Performance by dataset.
-   Cross-dataset generalisation.
-   Inference throughput and processing latency.

For the hybrid system, compare:

1.  Pose-only baseline.
2.  Video-classifier-only baseline.
3.  Hybrid model.

Use the same held-out test split for fair comparisons. Report confidence
intervals or repeated-run variability when practical. Clearly state that
public datasets may contain staged falls and do not establish real-world
aged-care safety.

### MVP acceptance criteria

-   User can select a video from the catalogue.
-   Video plays and can be paused/restarted.
-   Inference updates are aligned with the playback timeline.
-   Pose and video-classifier outputs are visible in a debug view.
-   The hybrid event engine can produce a potential-fall event.
-   One event creates one incident, not repeated duplicate alerts.
-   Detection activity waveform rises at the event timestamp.
-   An alert appears with timestamp and evidence.
-   Demo notification is clearly marked simulated.
-   A user can acknowledge or mark an event as a false positive.
-   The app handles missing videos, unsupported formats, model-loading
    failures, and inference errors gracefully.

------------------------------------------------------------------------

## 10. Privacy, safety, and responsible development

This project concerns older people and potentially sensitive video
footage. Build privacy into the design from the beginning.

-   Use public datasets only in accordance with their licences and
    terms.
-   Do not use identifiable real resident footage without documented
    authorisation and appropriate consent.
-   Do not collect or infer identity, medical status, or sensitive
    attributes.
-   Avoid face recognition.
-   Prefer local processing for the prototype.
-   Minimise storage of raw video and derived clips.
-   Provide clear retention and deletion controls if footage is stored.
-   Restrict access to video and incident records in any multi-user
    extension.
-   Do not deploy cameras in bathrooms, bedrooms, or other private
    spaces as part of this prototype.
-   Use synthetic/demo data for public demonstrations where possible.
-   Do not represent the prototype as clinically validated or
    production-ready.
-   Make clear that a potential-fall alert requires human review and
    does not replace an established emergency response process.

------------------------------------------------------------------------

## 11. Suggested repository structure

Adapt this to the existing repository if it already has a structure.

``` text
guardianeye/
  apps/
    web/                     # Next.js frontend
  services/
    api/                     # FastAPI application
    inference/               # Video and model inference
  ml/
    configs/
    datasets/
    features/
    models/
    training/
    evaluation/
  data/
    raw/
    processed/
    manifests/
    splits/
  artifacts/
    checkpoints/             # Local model weights; ignored by Git
  docs/
    architecture.md
    dataset-catalogue.md
    model-evaluation.md
    privacy-and-safety.md
  scripts/
    inspect_videos.py
    build_manifest.py
    extract_frames.py
    generate_pose_features.py
    create_splits.py
    evaluate_models.py
  tests/
  .env.example
  .gitignore
  CLAUDE.md
  README.md
```

Avoid building all of this structure at once. Create directories as
implementation needs arise.

------------------------------------------------------------------------

## 12. Engineering conventions

-   Use Python type hints and clear module boundaries.
-   Use Pydantic for API contracts and configuration validation.
-   Keep model inference code independent of FastAPI routes.
-   Keep frontend components small and typed.
-   Use environment variables for secrets and configurable paths.
-   Never commit API keys, phone numbers, private videos, datasets, or
    model weights.
-   Add structured logs for video ID, session ID, timestamps, inference
    duration, and event transitions.
-   Handle corrupt videos and missing model files gracefully.
-   Make preprocessing deterministic where practical.
-   Keep model versions and training configuration with evaluation
    results.
-   Write unit tests for feature extraction, fusion logic, event-state
    transitions, and API contracts.
-   Add integration tests using tiny synthetic or openly licensed
    fixture videos.
-   Avoid unnecessary abstractions and premature optimisation.
-   Do not claim a feature works until it has been run and tested.

### Configuration

Keep configurable values in a validated config file or environment
variables: - Frame sampling rate. - Model checkpoint paths. - Input
image size. - Temporal window length. - Pose confidence threshold. -
Fusion weights/model path. - Event threshold. - Persistence duration. -
Cooldown duration. - Video catalogue path. - Notification mode
(`simulated` by default).

Do not scatter magic numbers throughout the code.

------------------------------------------------------------------------

## 13. Implementation sequence for Claude Code

Work incrementally. At the beginning of each phase, inspect the
repository and report what already exists. Implement and test one
coherent milestone at a time.

### Milestone 1 --- Repository and UI foundation

-   Inspect the repository and existing stack.
-   Set up the dashboard shell and GuardianEye visual identity.
-   Build the one-camera layout and test-video selector.
-   Use mock data only for UI development.
-   Implement the video player and detection activity waveform.
-   Make the waveform clearly illustrative until connected to inference.

### Milestone 2 --- Video catalogue and playback

-   Create a manifest-backed video catalogue.
-   Add metadata and preview thumbnails.
-   Implement playback controls and media timestamps.
-   Handle unavailable or unsupported video files.

### Milestone 3 --- Pose inference

-   Add the YOLO pose inference adapter.
-   Process sampled frames.
-   Return bounding boxes, keypoints, confidence, and timestamps.
-   Add an optional visual overlay.
-   Benchmark processing speed on the available hardware.

### Milestone 4 --- Temporal classifier

-   Inspect and document available datasets first.
-   Build dataset manifests and leakage-safe splits.
-   Implement a simple baseline.
-   Train and evaluate a CNN-LSTM or another justified temporal model.
-   Save reproducible checkpoints and metrics.

### Milestone 5 --- Hybrid event engine

-   Implement calibrated fusion.
-   Implement the event state machine.
-   Test normal activities and fall examples.
-   Prevent duplicate events.
-   Align event timestamps with video playback.
-   Publish updates to the frontend.

### Milestone 6 --- Incident and notification workflow

-   Persist incidents.
-   Add alert UI, acknowledgement, and false-positive feedback.
-   Implement simulated notifications.
-   Keep real SMS integration disabled unless explicitly configured and
    tested.

### Milestone 7 --- End-to-end demo and documentation

-   Run the full application locally.
-   Test several fall and non-fall videos.
-   Record model and system metrics.
-   Document known limitations.
-   Prepare a clear demo walkthrough.

At the end of each milestone: 1. Summarise files changed. 2. Explain
design decisions. 3. Run relevant tests and report actual results. 4.
List known limitations and next steps. 5. Do not mark incomplete work as
complete.

------------------------------------------------------------------------

## 14. First task

Start by inspecting the repository and its current state. Do not
immediately generate the entire application.

Then propose a short implementation plan based on the actual files and
tooling present. Begin with **Milestone 1: the GuardianEye dashboard
shell**, using mock inference data and a local test-video catalogue
interface.

The first UI should establish the product identity and layout:

-   GuardianEye branding.
-   One camera/video panel.
-   Test-video selector.
-   Playback controls.
-   Detection activity waveform, initially flat/idle.
-   Incident alert area, initially clear.
-   Model/system status area.

Keep the frontend ready to connect to the FastAPI inference service
later, but do not fake real model predictions. Clearly label all mock
values as demo data.

------------------------------------------------------------------------

## 15. Product language

Prefer: - `Potential fall detected` - `Fall candidate` -
`Detection score` - `Model evidence` - `Awaiting staff review` -
`Demo notification` - `Detection activity`

Avoid: - `Confirmed medical emergency` unless independently confirmed by
an authorised human process. - `Injury detected` unless a separately
validated capability exists. - `ECG` or `heartbeat` for the decorative
waveform. - `SMS sent` when only simulated. - `100% accurate`,
`guaranteed detection`, or claims of clinical validation.

**North star:** Build a credible, transparent, well-evaluated computer
vision product---not just an attractive dashboard or a model that
performs well on one dataset.
