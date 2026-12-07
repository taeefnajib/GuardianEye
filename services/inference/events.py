"""Temporal event state machine.

Turns a stream of hybrid scores (keyed by media time) into at most one
incident per continuous event:

    IDLE -> POSSIBLE_EVENT -> FALL_CANDIDATE -> ALERTED -> COOLDOWN -> IDLE

* Evidence must persist above ``candidate_threshold`` for
  ``persistence_seconds`` before an alert is raised.
* A candidate falls back to POSSIBLE_EVENT / IDLE if later evidence
  contradicts it.
* ALERTED holds while the score stays elevated (no duplicate alerts for one
  continuous event); afterwards COOLDOWN suppresses new alerts until
  ``cooldown_seconds`` after the alert.
* ``hold=True`` (e.g. repetitive exercise motion) keeps a persisted candidate
  in FALL_CANDIDATE without alerting; when the hold lifts and the score is
  still high, the alert is raised immediately (delayed, not cancelled).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import EventConfig


class EventState(str, Enum):
    IDLE = "IDLE"
    POSSIBLE_EVENT = "POSSIBLE_EVENT"
    FALL_CANDIDATE = "FALL_CANDIDATE"
    ALERTED = "ALERTED"
    COOLDOWN = "COOLDOWN"


@dataclass
class Transition:
    media_timestamp: float
    from_state: EventState
    to_state: EventState
    score: float | None


@dataclass
class EventDecision:
    state: EventState
    transitions: list[Transition] = field(default_factory=list)
    alert: bool = False                 # True exactly once per raised incident
    onset_timestamp: float | None = None
    peak_score: float | None = None
    held: bool = False                  # an alert was due but held this frame


class TemporalEventEngine:
    def __init__(self, config: EventConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.state = EventState.IDLE
        self._candidate_since: float | None = None
        self._possible_since: float | None = None
        self._below_since: float | None = None
        self._alert_time: float | None = None
        self._peak: float | None = None

    def _go(self, to: EventState, t: float, score: float | None, out: list[Transition]) -> None:
        if to != self.state:
            out.append(Transition(t, self.state, to, score))
            self.state = to

    def update(self, score: float | None, media_timestamp: float, hold: bool = False) -> EventDecision:
        cfg = self.config
        t = media_timestamp
        s = -1.0 if score is None else score   # missing evidence never advances an event
        transitions: list[Transition] = []
        alert = False

        if score is not None and self.state in (EventState.POSSIBLE_EVENT, EventState.FALL_CANDIDATE):
            self._peak = max(self._peak or 0.0, score)

        # Track how long the score has been below the "possible" level.
        if s < cfg.possible_threshold:
            self._below_since = t if self._below_since is None else self._below_since
        else:
            self._below_since = None
        released = self._below_since is not None and (t - self._below_since) >= cfg.release_seconds

        if self.state == EventState.IDLE:
            if s >= cfg.possible_threshold:
                self._possible_since = t
                self._peak = score
                self._go(EventState.POSSIBLE_EVENT, t, score, transitions)

        if self.state == EventState.POSSIBLE_EVENT:
            if s >= cfg.candidate_threshold:
                self._candidate_since = t
                self._go(EventState.FALL_CANDIDATE, t, score, transitions)
            elif released:
                self._clear_candidate()
                self._go(EventState.IDLE, t, score, transitions)

        if self.state == EventState.FALL_CANDIDATE:
            if s < cfg.candidate_threshold:
                # Contradicting evidence: step back rather than alert.
                self._candidate_since = None
                self._go(EventState.POSSIBLE_EVENT, t, score, transitions)
                if released:
                    self._clear_candidate()
                    self._go(EventState.IDLE, t, score, transitions)
            elif self._candidate_since is not None and t - self._candidate_since >= cfg.persistence_seconds:
                if hold:
                    return EventDecision(state=self.state, transitions=transitions, held=True)
                self._alert_time = t
                alert = True
                self._go(EventState.ALERTED, t, score, transitions)

        elif self.state == EventState.ALERTED and not alert:
            if released:
                self._go(EventState.COOLDOWN, t, score, transitions)

        if self.state == EventState.COOLDOWN:
            assert self._alert_time is not None
            if t - self._alert_time >= cfg.cooldown_seconds:
                self._clear_candidate()
                self._alert_time = None
                self._go(EventState.IDLE, t, score, transitions)

        return EventDecision(
            state=self.state,
            transitions=transitions,
            alert=alert,
            onset_timestamp=self._possible_since if alert else None,
            peak_score=self._peak if alert else None,
        )

    def _clear_candidate(self) -> None:
        self._candidate_since = None
        self._possible_since = None
        self._peak = None
