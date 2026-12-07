"""API contract and end-to-end session tests with a scripted pose adapter."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest
from fastapi.testclient import TestClient

from services.inference import config as config_module
from services.inference.pipeline import ComponentStatus
from services.inference.pose import COCO_KEYPOINTS, PersonPose, PoseFrame
from services.inference.video_io import iter_sampled_frames, probe_video


class ScriptedPose:
    """Upright person for the first 1.5 s, then lying horizontally."""

    keypoint_names = COCO_KEYPOINTS
    device = "cpu"
    model_name = "scripted"

    def reset(self) -> None:
        pass

    def infer(self, image, media_timestamp: float) -> PoseFrame:
        h, w = image.shape[:2]
        kp = np.full((17, 2), np.nan)
        conf = np.zeros(17)
        if media_timestamp < 1.5:
            sh, hip, bbox = (0.5, 0.3), (0.5, 0.6), (0.45, 0.15, 0.55, 0.85)
        else:
            sh, hip, bbox = (0.3, 0.8), (0.6, 0.8), (0.2, 0.7, 0.8, 0.9)
        for name, xy in (("left_shoulder", sh), ("right_shoulder", sh), ("left_hip", hip), ("right_hip", hip)):
            i = COCO_KEYPOINTS.index(name)
            kp[i], conf[i] = xy, 0.9
        person = PersonPose(bbox=bbox, confidence=0.9, keypoints=kp, keypoint_confidence=conf, track_id=1)
        return PoseFrame(media_timestamp, w, h, person, 1)


@pytest.fixture
def client(tmp_path, fixture_video, monkeypatch):
    manifest = tmp_path / "videos.csv"
    manifest.write_text(
        "video_id,title,relative_path,processed_path,demo_path,dataset_name,source_url,licence,activity_label,"
        "subject_id,recording_id,camera_view,fps,duration_seconds,annotation_status,"
        "annotated_fall_start_seconds,annotated_fall_end_seconds,split,notes\n"
        f"fx-001,Fixture fall,{fixture_video.name},{fixture_video.name},{fixture_video.name},Synthetic,Unknown,"
        "CC0,Fall,S0,R0,front,20,4,synthetic,2.0,4.0,test,\n"
        "fx-missing,Missing file,missing.mp4,missing.mp4,missing.mp4,Synthetic,Unknown,CC0,Non-fall,S0,R1,front,"
        "20,4,synthetic,,,test,\n"
        "fx-avi,Wrong format,clip.avi,clip.avi,clip.avi,Synthetic,Unknown,CC0,Unknown,S0,R2,front,20,4,synthetic,,,test,\n"
    )
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(textwrap.dedent(f"""
        paths:
          video_catalogue: {manifest.as_posix()}
          video_root: {fixture_video.parent.as_posix()}
          database: {(tmp_path / 'db.sqlite3').as_posix()}
        sampling: {{target_fps: 8.0, max_lookahead_seconds: 3.0}}
        video_classifier: {{checkpoint: {(tmp_path / 'none.pt').as_posix()}}}
        pose: {{classifier_path: null}}
        fusion: {{meta_model_path: null}}
        events: {{possible_threshold: 0.45, candidate_threshold: 0.6, persistence_seconds: 0.5,
                 release_seconds: 0.5, cooldown_seconds: 8.0}}
    """))
    monkeypatch.setenv("GUARDIANEYE_CONFIG", str(cfg_file))
    monkeypatch.setenv("GUARDIANEYE_SKIP_MODEL_LOAD", "1")
    monkeypatch.setenv("GUARDIANEYE_SETTINGS_PATH", str(tmp_path / "alert_settings.json"))
    config_module.get_config.cache_clear()

    from services.api import main

    with TestClient(main.app) as c:
        state = main.state
        state.models.pose_adapter = ScriptedPose()  # type: ignore[assignment]
        state.models.pose_status = ComponentStatus("pose", True, "scripted test adapter")
        yield c
    config_module.get_config.cache_clear()


def test_video_io_timestamps(fixture_video):
    meta = probe_video(fixture_video)
    assert meta.fps == pytest.approx(20)
    frames = list(iter_sampled_frames(fixture_video, 8.0))
    ts = [f.media_timestamp for f in frames]
    assert ts[0] == 0.0
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert len(frames) == pytest.approx(4.0 * 8, abs=2)


def test_status_contract(client):
    body = client.get("/api/status").json()
    assert body["api_version"] == "1"
    assert body["notification_mode"] == "simulated"
    assert body["video_classifier"]["available"] is False
    assert body["pose_scorer"] == "heuristic"
    assert len(body["keypoint_names"]) == 17


def test_catalogue_handles_missing_and_unsupported(client):
    videos = {v["video_id"]: v for v in client.get("/api/videos").json()}
    assert videos["fx-001"]["available"] is True
    assert videos["fx-001"]["activity_label"] == "Fall"
    assert videos["fx-missing"]["available"] is False
    assert "not found" in videos["fx-missing"]["availability_detail"]
    assert videos["fx-avi"]["available"] is False
    assert "Unsupported" in videos["fx-avi"]["availability_detail"]
    assert client.post("/api/sessions", json={"video_id": "fx-missing"}).status_code == 409
    assert client.post("/api/sessions", json={"video_id": "nope"}).status_code == 404


def test_media_supports_range_requests(client):
    r = client.get("/api/videos/fx-001/media", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206
    assert len(r.content) == 100


def test_session_end_to_end_single_incident(client):
    session = client.post("/api/sessions", json={"video_id": "fx-001"}).json()
    sid = session["session_id"]
    messages = []
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        assert ws.receive_json()["type"] == "session_status"
        assert client.post(f"/api/sessions/{sid}/start").json()["status"] == "running"
        ws.send_json({"type": "playback", "media_time": 100.0})  # release the look-ahead gate
        while True:
            msg = ws.receive_json()
            messages.append(msg)
            if msg["type"] == "session_status" and msg["session"]["status"] in ("completed", "error"):
                break
    assert messages[-1]["session"]["status"] == "completed", messages[-1]

    updates = [m for m in messages if m["type"] == "inference_update"]
    assert updates and all(u["video_score"] is None for u in updates)
    assert all(u["contributing_branches"] in ([], ["pose"]) for u in updates)
    ts = [u["media_timestamp_seconds"] for u in updates]
    assert ts == sorted(ts)

    falls = [m for m in messages if m["type"] == "potential_fall"]
    assert len(falls) == 1, "one continuous event must create exactly one incident"
    incident = falls[0]["incident"]
    assert incident["notification_mode"] == "simulated"
    assert incident["status"] == "awaiting_review"
    assert 1.5 <= incident["media_timestamp_seconds"] <= 2.5
    assert "not a confirmed fall" in incident["evidence_summary"]

    listed = client.get("/api/incidents", params={"session_id": sid}).json()
    assert [i["incident_id"] for i in listed] == [incident["incident_id"]]

    iid = incident["incident_id"]
    assert client.post(f"/api/incidents/{iid}/acknowledge").json()["status"] == "acknowledged"
    fb = client.post(f"/api/incidents/{iid}/feedback", json={"feedback": "false_positive"}).json()
    assert fb["feedback"] == "false_positive"
    assert client.post("/api/incidents/nope/acknowledge").status_code == 404
    assert client.post(f"/api/incidents/{iid}/feedback", json={"feedback": "bogus"}).status_code == 422


def test_lookahead_gate_blocks_analysis_until_playback(client):
    import time

    sid = client.post("/api/sessions", json={"video_id": "fx-001"}).json()["session_id"]
    client.post(f"/api/sessions/{sid}/start")
    time.sleep(1.0)
    info = client.get(f"/api/sessions/{sid}").json()
    # Playback is at 0 s, so analysis must not run beyond the 3 s look-ahead.
    assert info["status"] == "running"
    assert info["analysed_until_seconds"] <= 3.0 + 1e-6
    client.post(f"/api/sessions/{sid}/stop")


def test_alert_settings_update_validate_persist_and_reset(client, tmp_path):
    base = client.get("/api/settings").json()
    assert base["is_default"] is True
    assert base["candidate_threshold"] == base["defaults"]["candidate_threshold"]

    r = client.put("/api/settings", json={"candidate_threshold": 0.9, "persistence_seconds": 1.0})
    assert r.status_code == 200
    body = r.json()
    assert body["candidate_threshold"] == 0.9 and body["persistence_seconds"] == 1.0
    assert body["possible_threshold"] == 0.8 and body["is_default"] is False
    assert (tmp_path / "alert_settings.json").exists()
    assert client.get("/api/status").json()["thresholds"]["candidate"] == 0.9

    # out-of-range values are rejected
    assert client.put("/api/settings", json={"candidate_threshold": 1.5, "persistence_seconds": 1}).status_code == 422
    assert client.put("/api/settings", json={"candidate_threshold": 0.8, "persistence_seconds": -1}).status_code == 422

    reset = client.post("/api/settings/reset").json()
    assert reset["is_default"] is True and not (tmp_path / "alert_settings.json").exists()


def test_session_uses_settings_captured_at_start(client):
    from services.api import main

    client.put("/api/settings", json={"candidate_threshold": 0.95, "persistence_seconds": 0.5})
    sid = client.post("/api/sessions", json={"video_id": "fx-001"}).json()["session_id"]
    client.post(f"/api/sessions/{sid}/start")
    session = main.state.sessions.sessions[sid]
    import time
    for _ in range(50):
        if session.events is not None:
            break
        time.sleep(0.05)
    assert session.events is not None and session.events.candidate_threshold == 0.95
    client.post(f"/api/sessions/{sid}/stop")


def test_catalogue_showcase_filter(tmp_path, fixture_video):
    from services.api.catalogue import VideoCatalogue
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        "video_id,title,demo_path,activity_label\n"
        f"a,A,{fixture_video.name},Fall\nb,B,{fixture_video.name},Non-fall\nc,C,{fixture_video.name},Fall\n"
    )
    show = tmp_path / "show.csv"
    show.write_text("video_id\nc\na\nmissing\n")
    cat = VideoCatalogue(manifest, fixture_video.parent, tmp_path / "thumbs", show)
    assert [v.video_id for v in cat.list()] == ["c", "a"]
    assert cat.get("b") is None
    full = VideoCatalogue(manifest, fixture_video.parent, tmp_path / "thumbs", None)
    assert len(full.list()) == 3
