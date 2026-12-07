"""End-to-end per-frame analysis: pose -> features -> branch scores -> fusion -> events.

``ModelBundle`` holds the heavy models (loaded once per process). Each video
analysis gets its own ``VideoAnalyzer`` holding per-video temporal state, so
concurrent sessions never share pose windows, clip buffers or event state.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from .config import EventConfig, GuardianEyeConfig, resolve_device, resolve_path
from .repetition import RepetitionDetector
from .events import EventState, TemporalEventEngine, Transition
from .features import PoseWindow, frame_features
from .fusion import FusionResult, ScoreFusion
from .pose import COCO_SKELETON, PoseFrame, PoseModelError, YoloPoseAdapter
from .pose_branch import PoseScore, PoseScorerFactory
from .video_branch import TemporalVideoClassifier, VideoClassifierUnavailable, VideoScore
from .video_io import SampledFrame

log = logging.getLogger(__name__)


@dataclass
class ComponentStatus:
    name: str
    available: bool
    detail: str
    version: str | None = None


@dataclass
class FrameAnalysis:
    media_timestamp: float
    frame_index: int
    pose: PoseFrame
    pose_score: PoseScore | None
    video_score: VideoScore | None
    fusion: FusionResult
    event_state: EventState
    transitions: list[Transition]
    alert: bool
    onset_timestamp: float | None
    peak_score: float | None
    processing_ms: float
    repetition_count: int = 0
    repetitive_motion: bool = False
    alert_held: bool = False
    extra: dict = field(default_factory=dict)


class ModelBundle:
    """Process-wide models. Inference is serialised with a lock (one GPU)."""

    def __init__(self, config: GuardianEyeConfig) -> None:
        self.config = config
        self.lock = threading.Lock()
        self.pose_adapter: YoloPoseAdapter | None = None
        self.pose_status = ComponentStatus("pose", False, "Not loaded")
        self.video_status = ComponentStatus("video_classifier", False, "Not loaded")
        self.pose_factory = PoseScorerFactory(None, None)
        self._video_checkpoint = resolve_path(config.video_classifier.checkpoint)
        self.video_device = resolve_device(config.video_classifier.device)

    def load(self) -> None:
        cfg = self.config
        adapter = YoloPoseAdapter(cfg.pose)
        try:
            adapter.load()
            self.pose_adapter = adapter
            self.pose_status = ComponentStatus("pose", True, f"{adapter.model_name} on {adapter.device}", adapter.model_name)
        except PoseModelError as exc:
            log.error("Pose model unavailable: %s", exc)
            self.pose_status = ComponentStatus("pose", False, str(exc))

        self.pose_factory = PoseScorerFactory(
            resolve_path(cfg.pose.sequence_model_path) if cfg.pose.sequence_model_path else None,
            resolve_path(cfg.pose.classifier_path) if cfg.pose.classifier_path else None,
            resolve_device(cfg.pose.device),
        )

        try:
            probe = self.new_video_classifier()
            self.video_status = ComponentStatus(
                "video_classifier", True, f"CNN-LSTM on {self.video_device}", probe.version
            )
        except VideoClassifierUnavailable as exc:
            self.video_status = ComponentStatus("video_classifier", False, str(exc))
        except Exception as exc:  # noqa: BLE001 - corrupt checkpoint etc.
            log.exception("Video classifier failed to load")
            self.video_status = ComponentStatus("video_classifier", False, f"Failed to load: {exc}")

    def new_video_classifier(self) -> TemporalVideoClassifier:
        clf = TemporalVideoClassifier(
            self._video_checkpoint, self.video_device, self.config.video_classifier.stride_frames
        )
        if clf.sample_fps > self.config.sampling.target_fps + 1e-6:
            log.warning(
                "Video classifier needs %.2f fps but sampling is only %.2f fps",
                clf.sample_fps, self.config.sampling.target_fps,
            )
        return clf

    @property
    def pose_kind(self) -> str:
        return self.pose_factory.kind


class VideoAnalyzer:
    """Per-video temporal state wrapped around the shared models."""

    def __init__(self, models: ModelBundle, events: EventConfig | None = None) -> None:
        cfg = models.config
        self.models = models
        self.events = events or cfg.events
        self.window = PoseWindow(cfg.pose.window_seconds)
        self.fusion = ScoreFusion(
            cfg.fusion.pose_weight,
            cfg.fusion.video_weight,
            resolve_path(cfg.fusion.meta_model_path) if cfg.fusion.meta_model_path else None,
        )
        self.engine = TemporalEventEngine(self.events)
        self.repetition = RepetitionDetector(cfg.repetition)
        self.pose_scorer = models.pose_factory.create()
        self.pose_scorer.reset()
        self.video_clf: TemporalVideoClassifier | None = None
        if models.video_status.available:
            try:
                self.video_clf = models.new_video_classifier()
            except Exception:  # noqa: BLE001
                log.exception("Could not instantiate video classifier for analyzer")

    def analyse_frame(self, frame: SampledFrame) -> FrameAnalysis:
        models = self.models
        if models.pose_adapter is None:
            raise PoseModelError(models.pose_status.detail)
        start = time.perf_counter()
        with models.lock:
            pose = models.pose_adapter.infer(frame.image, frame.media_timestamp)
            bbox = pose.person.bbox if pose.person is not None else None
            video_score = self.video_clf.push(frame.image, frame.media_timestamp, bbox) if self.video_clf else None
            self.window.push(frame_features(pose))
            feats = self.window.features()
            pose_score = self.pose_scorer.update(pose, feats)
        reversals = self.repetition.update(pose)

        fusion = self.fusion.fuse(
            pose_score.score if pose_score else None,
            video_score.score if video_score else None,
        )
        decision = self.engine.update(fusion.hybrid_score, frame.media_timestamp,
                                      hold=self.repetition.repetitive)
        if decision.held:
            log.debug("alert held t=%.2f: repetitive motion (%d reversals)", frame.media_timestamp, reversals)
        return FrameAnalysis(
            media_timestamp=frame.media_timestamp,
            frame_index=frame.index,
            pose=pose,
            pose_score=pose_score,
            video_score=video_score,
            fusion=fusion,
            event_state=decision.state,
            transitions=decision.transitions,
            alert=decision.alert,
            onset_timestamp=decision.onset_timestamp,
            peak_score=decision.peak_score,
            repetition_count=reversals,
            repetitive_motion=self.repetition.repetitive,
            alert_held=decision.held,
            processing_ms=(time.perf_counter() - start) * 1000,
        )


SKELETON_EDGES = COCO_SKELETON
