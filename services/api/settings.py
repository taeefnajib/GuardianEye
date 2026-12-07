"""User-adjustable alert settings (the alert threshold and how long it must hold).

Defaults come from ``configs/guardianeye.yaml``, whose values were tuned on
out-of-fold validation data (``ml.training.cross_validate``). The user can
override them from the dashboard. Overrides are saved to a small JSON file
so they survive restarts, and they apply to monitoring sessions started
after the change. A running session keeps the values it started with, and
every incident's evidence text records the threshold that produced it.

Lowering the threshold gives more alerts (more false alarms); raising it
gives fewer (more missed falls). Neither direction is clinically validated.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from services.inference.config import EventConfig

log = logging.getLogger(__name__)

POSSIBLE_GAP = 0.1   # "possible event" sits this far below the alert threshold


class AlertSettingsUpdate(BaseModel):
    candidate_threshold: float = Field(..., ge=0.3, le=0.99)
    persistence_seconds: float = Field(..., ge=0.0, le=3.0)


class AlertSettings(BaseModel):
    candidate_threshold: float
    possible_threshold: float
    persistence_seconds: float
    cooldown_seconds: float
    is_default: bool
    defaults: dict[str, float]

    @model_validator(mode="after")
    def _ordered(self) -> "AlertSettings":
        if self.possible_threshold > self.candidate_threshold:
            raise ValueError("possible_threshold must not exceed candidate_threshold")
        return self


class SettingsStore:
    def __init__(self, path: Path, defaults: EventConfig) -> None:
        self.path = path
        self.defaults = defaults
        self._lock = threading.Lock()
        self._override: AlertSettingsUpdate | None = None
        if path.exists():
            try:
                self._override = AlertSettingsUpdate(**json.loads(path.read_text()))
            except Exception as exc:  # noqa: BLE001 - a bad file must not stop the API
                log.warning("Ignoring invalid alert settings file %s (%s)", path, exc)

    def events(self) -> EventConfig:
        """The event-engine config new sessions should use."""
        with self._lock:
            o = self._override
        if o is None:
            return self.defaults
        return self.defaults.model_copy(update={
            "candidate_threshold": o.candidate_threshold,
            "possible_threshold": round(max(0.05, o.candidate_threshold - POSSIBLE_GAP), 3),
            "persistence_seconds": o.persistence_seconds,
        })

    def get(self) -> AlertSettings:
        ev = self.events()
        d = self.defaults
        return AlertSettings(
            candidate_threshold=ev.candidate_threshold,
            possible_threshold=ev.possible_threshold,
            persistence_seconds=ev.persistence_seconds,
            cooldown_seconds=ev.cooldown_seconds,
            is_default=self._override is None,
            defaults={"candidate_threshold": d.candidate_threshold, "possible_threshold": d.possible_threshold,
                      "persistence_seconds": d.persistence_seconds},
        )

    def update(self, new: AlertSettingsUpdate) -> AlertSettings:
        with self._lock:
            self._override = new
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(new.model_dump(), indent=2))
        log.info("alert settings updated candidate=%.2f persistence=%.2f",
                 new.candidate_threshold, new.persistence_seconds)
        return self.get()

    def reset(self) -> AlertSettings:
        with self._lock:
            self._override = None
            self.path.unlink(missing_ok=True)
        log.info("alert settings reset to tuned defaults")
        return self.get()
