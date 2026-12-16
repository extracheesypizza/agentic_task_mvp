from types import SimpleNamespace

import pytest
import requests

from frontend.analysis_client import analyze


UPLOAD = SimpleNamespace(name="patient.png", type="image/png", getvalue=lambda: b"image")


def test_report_keeps_only_display_fields(monkeypatch):
    response = {
        "explanation": "Готово",
        "raw_text": "private",
        "structured": {
            "patient_info": {"name": "private"},
            "raw_notes": "private",
            "findings": [{"parameter": "A", "value": 0, "extra": "private"}],
        },
        "retrieved_materials": [{"term": "A", "extra": "private"}],
    }

    def post(self, url, **kwargs):
        assert self.trust_env is False
        assert url == "http://backend/api/analyze"
        assert kwargs["files"]["file"] == ("document.png", b"image", "image/png")
        assert kwargs["allow_redirects"] is False
        return SimpleNamespace(status_code=200, json=lambda: response, raise_for_status=lambda: None)

    monkeypatch.setattr(requests.Session, "post", post)
    report = analyze(UPLOAD, "http://backend")
    assert "private" not in str(report)
    assert report["structured"]["findings"] == [{"parameter": "A", "value": 0}]


@pytest.mark.parametrize("status, findings", [(307, []), (200, ["x"]), (200, [{"status": []}])])
def test_reject_redirects_and_malformed_findings(monkeypatch, status, findings):
    response = SimpleNamespace(
        status_code=status,
        json=lambda: {"explanation": "Готово", "structured": {"findings": findings}},
        raise_for_status=lambda: None,
    )
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: response)
    with pytest.raises(ValueError):
        analyze(UPLOAD, "http://backend")
