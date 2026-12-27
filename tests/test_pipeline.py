import numpy as np
import torch

from dettato import pipeline


def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    for cuda, mps, want in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        assert pipeline.default_device() == want


def test_instruments_reach_the_grouper_and_decide_whether_drums_run(monkeypatch):
    seen, ran = [], []

    class Drums:
        def transcribe(self, y):
            ran.append(len(y))
            return []

    def pitched(self, x, batch=2, allowed=None):
        seen.append(allowed)
        return None, None, {"transcribed": 0, "dropped": 0, "inserted": 0}, [], {}

    monkeypatch.setattr(pipeline.Dettato, "pitched", pitched)
    model = pipeline.Dettato(None, None, None, Drums(), "cpu")
    x = np.zeros(44100, np.float32)
    assert "instruments" not in model.transcribe(x, 44100).info and len(ran) == 1
    info = model.transcribe(x, 44100, instruments="piano").info
    assert info["instruments"] == ["piano"] and "skipped" in info["drums"] and len(ran) == 1
    assert model.transcribe(x, 44100, instruments=["piano", "drums"]).info["instruments"] == ["piano", "drums"] and len(ran) == 2
    assert seen == [None, [0], [0]]
