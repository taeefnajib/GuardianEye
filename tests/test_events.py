from services.inference.config import EventConfig
from services.inference.events import EventState, TemporalEventEngine

CFG = EventConfig(
    possible_threshold=0.45,
    candidate_threshold=0.6,
    persistence_seconds=0.5,
    release_seconds=0.5,
    cooldown_seconds=5.0,
)


def run(scores, dt=0.125, cfg=CFG):
    engine = TemporalEventEngine(cfg)
    out = []
    for i, s in enumerate(scores):
        out.append(engine.update(s, i * dt))
    return out


def test_low_scores_stay_idle():
    decisions = run([0.1] * 40)
    assert all(d.state == EventState.IDLE for d in decisions)
    assert not any(d.alert for d in decisions)


def test_single_spike_does_not_alert():
    decisions = run([0.1] * 5 + [0.95] + [0.1] * 20)
    assert not any(d.alert for d in decisions)
    assert decisions[-1].state == EventState.IDLE


def test_persistent_high_score_alerts_once():
    decisions = run([0.1] * 4 + [0.9] * 40)
    alerts = [d for d in decisions if d.alert]
    assert len(alerts) == 1
    # 0.5 s persistence at 8 fps -> alert on the 5th high frame (index 8).
    assert decisions.index(alerts[0]) == 8
    assert alerts[0].onset_timestamp == 0.5
    assert alerts[0].peak_score == 0.9


def test_continuous_event_never_duplicates_even_after_cooldown_time():
    decisions = run([0.9] * 200)  # 25 s of continuous high score
    assert sum(d.alert for d in decisions) == 1
    assert decisions[-1].state == EventState.ALERTED


def test_contradicting_evidence_cancels_candidate():
    decisions = run([0.9, 0.9, 0.9] + [0.1] * 10)
    assert not any(d.alert for d in decisions)
    states = [d.state for d in decisions]
    assert EventState.FALL_CANDIDATE in states
    assert states[-1] == EventState.IDLE


def test_cooldown_then_new_event_alerts_again():
    scores = [0.9] * 8 + [0.1] * 60 + [0.9] * 8   # second event after > 5 s
    decisions = run(scores)
    assert sum(d.alert for d in decisions) == 2


def test_second_event_inside_cooldown_is_suppressed():
    scores = [0.9] * 8 + [0.1] * 8 + [0.9] * 8    # second event 2 s after the first
    decisions = run(scores)
    assert sum(d.alert for d in decisions) == 1
    assert EventState.COOLDOWN in [d.state for d in decisions]


def test_missing_scores_do_not_advance_event():
    decisions = run([None] * 40)
    assert all(d.state == EventState.IDLE for d in decisions)


def test_transitions_are_reported():
    decisions = run([0.1, 0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])
    seen = [(t.from_state, t.to_state) for d in decisions for t in d.transitions]
    assert (EventState.IDLE, EventState.POSSIBLE_EVENT) in seen
    assert (EventState.POSSIBLE_EVENT, EventState.FALL_CANDIDATE) in seen
    assert (EventState.FALL_CANDIDATE, EventState.ALERTED) in seen


def test_hold_delays_alert_until_lifted():
    from services.inference.config import EventConfig
    from services.inference.events import EventState, TemporalEventEngine
    eng = TemporalEventEngine(EventConfig(possible_threshold=0.5, candidate_threshold=0.7,
                                          persistence_seconds=0.2, release_seconds=0.5, cooldown_seconds=5))
    alerts, held = [], []
    for i in range(30):
        t = i * 0.1
        d = eng.update(0.9, t, hold=t < 1.5)
        held.append(d.held)
        if d.alert:
            alerts.append(round(t, 2))
    assert alerts == [1.5]                 # raised as soon as the hold lifts, once
    assert any(held) and eng.state == EventState.ALERTED
