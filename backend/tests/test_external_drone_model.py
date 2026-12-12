import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import ultralytics

from app.config import config
from app.models.schemas import Settings
from app.tracking.algorithms import TrackerAdapter
from app.tracking.manager import TrackManager
from app.utils.logging import EventLog
from app.vision import download_model
from app.vision.detector import ModelManager


def _pin_fixture(monkeypatch, content=b"small trusted test checkpoint"):
    monkeypatch.setattr(download_model, "MODEL_SIZE", len(content))
    monkeypatch.setattr(download_model, "MODEL_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(download_model, "MODEL_URL", "https://models.example.test/pinned.pt")
    return content


def test_download_installs_verified_checkpoint_and_skips_existing(monkeypatch, tmp_path):
    content = _pin_fixture(monkeypatch)
    calls = []

    def open_model(request, timeout):
        calls.append((request.full_url, timeout))
        return io.BytesIO(content)

    monkeypatch.setattr(download_model, "urlopen", open_model)
    path = download_model.install_model(tmp_path)

    assert path == tmp_path / download_model.MODEL_FILENAME
    assert path.read_bytes() == content
    assert calls == [(download_model.MODEL_URL, download_model.DOWNLOAD_TIMEOUT_SECONDS)]
    assert not list(tmp_path.glob("*.part"))

    def unexpected_download(*args, **kwargs):
        raise AssertionError("a verified local checkpoint should not be downloaded again")

    monkeypatch.setattr(download_model, "urlopen", unexpected_download)
    assert download_model.install_model(tmp_path) == path


def test_download_refuses_to_replace_an_existing_operator_file(monkeypatch, tmp_path):
    _pin_fixture(monkeypatch)
    destination = tmp_path / download_model.MODEL_FILENAME
    destination.write_bytes(b"operator file")

    with pytest.raises(FileExistsError, match="left untouched"):
        download_model.install_model(tmp_path)
    assert destination.read_bytes() == b"operator file"


def test_download_rejects_wrong_hash_and_cleans_partial_file(monkeypatch, tmp_path):
    content = _pin_fixture(monkeypatch)
    monkeypatch.setattr(download_model, "MODEL_SHA256", "0" * 64)
    monkeypatch.setattr(download_model, "urlopen", lambda *args, **kwargs: io.BytesIO(content))

    with pytest.raises(RuntimeError, match="SHA-256"):
        download_model.install_model(tmp_path)
    assert not (tmp_path / download_model.MODEL_FILENAME).exists()
    assert not list(tmp_path.glob("*.part"))


def test_missing_pinned_model_has_actionable_message(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "model_dir", tmp_path)
    manager = ModelManager(EventLog())

    with pytest.raises(ValueError, match="Model missing.*backend/models"):
        manager.load(download_model.MODEL_FILENAME, "cpu")


def test_pinned_model_uses_existing_manager_and_drone_output_contract(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "model_dir", tmp_path)
    (tmp_path / download_model.MODEL_FILENAME).write_bytes(b"mock checkpoint")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Array:
        def __init__(self, value):
            self.value = np.asarray(value)

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    result = SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=Array([[12, 15, 42, 49]]),
            conf=Array([0.87]),
            cls=Array([0]),
        ),
        masks=None,
    )

    class FakeYOLO:
        task = "detect"

        def __init__(self):
            self.names = {0: "drone"}

        def predict(self, *args, **kwargs):
            return [result]

    loaded = []

    def fake_yolo(path, task=None):
        loaded.append((Path(path), task))
        return FakeYOLO()

    monkeypatch.setattr(ultralytics, "YOLO", fake_yolo)
    manager = ModelManager(EventLog())
    manager.load(download_model.MODEL_FILENAME, "cpu")
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    settings = Settings()
    detections = manager.detect(frame, settings)
    observations = TrackerAdapter(settings).update(detections, frame)
    tracks = TrackManager(settings, EventLog()).update(observations, 1.0)

    assert loaded == [(tmp_path / download_model.MODEL_FILENAME, None)]
    assert manager.info()["classes"] == ["drone"]
    assert manager.allowed_ids == {0}
    assert len(detections) == 1
    assert detections[0].bbox == [12.0, 15.0, 42.0, 49.0]
    assert detections[0].confidence == pytest.approx(0.87)
    assert detections[0].class_id == 0
    assert detections[0].class_name == "drone"
    assert len(tracks) == 1
    assert tracks[0]["class_name"] == "drone"
    assert tracks[0]["bbox"] == [12.0, 15.0, 42.0, 49.0]


def test_corrupt_pinned_model_returns_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "model_dir", tmp_path)
    (tmp_path / download_model.MODEL_FILENAME).write_bytes(b"corrupt")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def corrupt_model(*args, **kwargs):
        raise RuntimeError("checkpoint deserialization failed")

    monkeypatch.setattr(ultralytics, "YOLO", corrupt_model)
    manager = ModelManager(EventLog())

    with pytest.raises(ValueError, match="corrupt or incompatible"):
        manager.load(download_model.MODEL_FILENAME, "cpu")

