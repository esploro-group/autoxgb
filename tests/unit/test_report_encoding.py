"""Regression tests for report file encodings."""

import os

import pandas as pd

from autoxgb.mlops import drift_detector


def test_drift_report_utf8_with_cp1252_default(tmp_path, monkeypatch):
    data = pd.DataFrame({"x": range(100)})
    detector = drift_detector.DriftDetector(data)
    detector.detect_drift(data.copy())

    def cp1252_open(path, mode, *, encoding="cp1252"):
        return open(path, mode, encoding=encoding)

    monkeypatch.setattr(drift_detector, "open", cp1252_open, raising=False)
    path = detector.save_report(tmp_path / "reports" / "drift.md")

    report = detector.generate_report()
    assert "✅" in report
    assert path.read_bytes().decode("utf-8") == report.replace("\n", os.linesep)
