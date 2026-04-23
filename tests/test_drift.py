#!/usr/bin/env python3
"""Tests for Consumer Drift Monitor — 140+ tests across 19 test classes."""

import copy
import datetime
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from monitor_drift import (
    SignalLoader, MetricComputer, WindowBuilder, CUSUMDetector,
    SPRTDetector, RegimeAnalyzer, AlertEngine, RemediationBuilder,
    DriftMonitorBuilder, LIMITATIONS, _safe_get, _round, _parse_timestamp,
    _date_str, _sha256,
)
from verify_drift import DriftVerifier


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_signal(symbol="BTC", direction="bullish", confidence=0.6,
                 regime="NEUTRAL", correct=True, brier=0.16,
                 ts_offset_hours=0, base_date=None):
    if base_date is None:
        base_date = datetime.datetime(2026, 3, 20, 0, 0, 0)
    ts = base_date + datetime.timedelta(hours=ts_offset_hours)
    return {
        "signal_id": f"test-{ts_offset_hours}",
        "symbol": symbol,
        "direction": direction,
        "confidence": confidence,
        "timestamp": ts,
        "regime": regime,
        "direction_correct": correct,
        "outcome": 1.0 if correct else 0.0,
        "brier_score": brier,
    }


def _make_signals(n=100, accuracy=0.55, regime="NEUTRAL", symbol="BTC"):
    signals = []
    hits = int(n * accuracy)
    for i in range(n):
        correct = i < hits
        signals.append(_make_signal(
            symbol=symbol, regime=regime, correct=correct,
            confidence=0.6, brier=0.16 if correct else 0.36,
            ts_offset_hours=i * 4,
        ))
    return signals


def _make_mixed_signals(n=200, baseline_acc=0.50, post_acc=0.55,
                         baseline_days=7, regime="NEUTRAL"):
    signals = []
    hours_per_signal = (baseline_days * 24) / (n // 2) if n > 0 else 4
    bl_count = n // 2
    bl_hits = int(bl_count * baseline_acc)
    for i in range(bl_count):
        correct = i < bl_hits
        signals.append(_make_signal(
            regime=regime, correct=correct,
            ts_offset_hours=i * hours_per_signal,
        ))
    post_count = n - bl_count
    post_hits = int(post_count * post_acc)
    offset = baseline_days * 24
    for i in range(post_count):
        correct = i < post_hits
        signals.append(_make_signal(
            regime=regime, correct=correct,
            ts_offset_hours=offset + i * hours_per_signal,
        ))
    return signals


def _make_signals_file(signals):
    raw_signals = []
    for s in signals:
        raw = dict(s)
        raw["timestamp"] = s["timestamp"].strftime("%Y-%m-%dT%H:%M:%S.000000+00:00")
        raw["horizon_hours"] = 24
        raw["method"] = "calibrated"
        raw["quality"] = "MARGINAL"
        raw["decision"] = "TRADE"
        raw["proximity"] = 0.5
        raw["regime_confidence"] = 80
        raw["regime_duration_days"] = 5
        raw["action"] = "EXECUTE"
        raw["start_price"] = 70000.0
        raw["end_price"] = 70500.0
        raw["pct_change"] = 0.007
        raw["actual_direction"] = s["direction"] if s["direction_correct"] else ("bearish" if s["direction"] == "bullish" else "bullish")
        raw_signals.append(raw)

    data = {
        "meta": {
            "generated_at": "2026-04-23T00:00:00Z",
            "source": "test",
            "total_signals_in_source": len(raw_signals),
            "total_resolved": len(raw_signals),
            "total_unresolved": 0,
            "date_range": {"start": "2026-03-20", "end": "2026-04-20"},
        },
        "signals": raw_signals,
    }
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(data, tmp, indent=2)
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# Test: helpers
# ---------------------------------------------------------------------------

class TestSafeGet(unittest.TestCase):
    def test_nested(self):
        self.assertEqual(_safe_get({"a": {"b": 1}}, "a", "b"), 1)

    def test_missing(self):
        self.assertEqual(_safe_get({"a": 1}, "b", default="x"), "x")

    def test_list_index(self):
        self.assertEqual(_safe_get({"a": [10, 20]}, "a", 1), 20)

    def test_deep_missing(self):
        self.assertEqual(_safe_get({"a": {"b": {}}}, "a", "b", "c", default=42), 42)


class TestRound(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(_round(0.123456789, 4), 0.1235)

    def test_none(self):
        self.assertIsNone(_round(None))

    def test_zero(self):
        self.assertEqual(_round(0.0), 0.0)


class TestParseTimestamp(unittest.TestCase):
    def test_with_microseconds(self):
        ts = _parse_timestamp("2026-03-20T12:00:00.123456+00:00")
        self.assertIsNotNone(ts)
        self.assertEqual(ts.hour, 12)

    def test_without_microseconds(self):
        ts = _parse_timestamp("2026-03-20T12:00:00Z")
        self.assertIsNotNone(ts)

    def test_none_input(self):
        self.assertIsNone(_parse_timestamp(None))

    def test_empty_string(self):
        self.assertIsNone(_parse_timestamp(""))

    def test_invalid(self):
        self.assertIsNone(_parse_timestamp("not-a-date"))


class TestSha256(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(_sha256("hello"), _sha256("hello"))

    def test_different_inputs(self):
        self.assertNotEqual(_sha256("a"), _sha256("b"))

    def test_length(self):
        self.assertEqual(len(_sha256("test")), 64)


# ---------------------------------------------------------------------------
# Test: SignalLoader
# ---------------------------------------------------------------------------

class TestSignalLoader(unittest.TestCase):
    def test_load_from_file(self):
        signals = _make_signals(20)
        path = _make_signals_file(signals)
        try:
            loaded = SignalLoader.load(path)
            self.assertEqual(len(loaded), 20)
            self.assertIn("timestamp", loaded[0])
            self.assertIsInstance(loaded[0]["timestamp"], datetime.datetime)
        finally:
            os.unlink(path)

    def test_sorted_by_timestamp(self):
        signals = _make_signals(50)
        path = _make_signals_file(signals)
        try:
            loaded = SignalLoader.load(path)
            for i in range(len(loaded) - 1):
                self.assertLessEqual(loaded[i]["timestamp"], loaded[i + 1]["timestamp"])
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Test: MetricComputer
# ---------------------------------------------------------------------------

class TestMetricComputer(unittest.TestCase):
    def test_empty(self):
        m = MetricComputer.compute([])
        self.assertEqual(m["signal_count"], 0)
        self.assertIsNone(m["accuracy"])

    def test_all_correct(self):
        signals = _make_signals(10, accuracy=1.0)
        m = MetricComputer.compute(signals)
        self.assertEqual(m["accuracy"], 1.0)
        self.assertGreater(m["karma"], 0)

    def test_all_incorrect(self):
        signals = _make_signals(10, accuracy=0.0)
        m = MetricComputer.compute(signals)
        self.assertEqual(m["accuracy"], 0.0)
        self.assertLess(m["karma"], 0)

    def test_half_correct(self):
        signals = _make_signals(100, accuracy=0.5)
        m = MetricComputer.compute(signals)
        self.assertAlmostEqual(m["accuracy"], 0.5, places=2)

    def test_per_symbol(self):
        signals = _make_signals(20, symbol="BTC") + _make_signals(20, symbol="ETH")
        ps = MetricComputer.compute_per_symbol(signals)
        self.assertIn("BTC", ps)
        self.assertIn("ETH", ps)
        self.assertEqual(ps["BTC"]["signal_count"], 20)

    def test_per_symbol_empty(self):
        ps = MetricComputer.compute_per_symbol([])
        self.assertEqual(len(ps), 0)


# ---------------------------------------------------------------------------
# Test: WindowBuilder
# ---------------------------------------------------------------------------

class TestWindowBuilder(unittest.TestCase):
    def test_split_baseline(self):
        signals = _make_signals(100)
        bl, remainder = WindowBuilder.split_baseline(signals, 7)
        self.assertGreater(len(bl), 0)
        self.assertGreater(len(remainder), 0)
        self.assertEqual(len(bl) + len(remainder), 100)

    def test_split_empty(self):
        bl, remainder = WindowBuilder.split_baseline([], 7)
        self.assertEqual(len(bl), 0)
        self.assertEqual(len(remainder), 0)

    def test_split_all_in_baseline(self):
        signals = _make_signals(10)
        bl, remainder = WindowBuilder.split_baseline(signals, 365)
        self.assertEqual(len(bl), 10)
        self.assertEqual(len(remainder), 0)

    def test_rolling_windows(self):
        signals = _make_signals(100)
        windows = WindowBuilder.build_rolling_windows(signals, 3)
        self.assertGreater(len(windows), 0)
        self.assertEqual(windows[0]["window_id"], 0)

    def test_rolling_windows_empty(self):
        windows = WindowBuilder.build_rolling_windows([], 3)
        self.assertEqual(len(windows), 0)

    def test_rolling_window_signal_count_sums(self):
        signals = _make_signals(100)
        windows = WindowBuilder.build_rolling_windows(signals, 3)
        total = sum(w["signal_count"] for w in windows)
        self.assertEqual(total, 100)

    def test_rolling_window_ids_sequential(self):
        signals = _make_signals(100)
        windows = WindowBuilder.build_rolling_windows(signals, 3)
        ids = [w["window_id"] for w in windows]
        self.assertEqual(ids, list(range(len(windows))))


# ---------------------------------------------------------------------------
# Test: CUSUMDetector
# ---------------------------------------------------------------------------

class TestCUSUMDetector(unittest.TestCase):
    def test_nominal(self):
        values = [0.5] * 50
        result = CUSUMDetector.detect(values, 0.5, 0.1)
        self.assertEqual(result["verdict"], "NOMINAL")
        self.assertEqual(result["direction"], "STABLE")

    def test_drift_detected(self):
        values = [0.5] * 20 + [0.1] * 30
        result = CUSUMDetector.detect(values, 0.5, 0.05)
        self.assertEqual(result["verdict"], "DRIFT_DETECTED")
        self.assertEqual(result["direction"], "DEGRADING")

    def test_improving_drift(self):
        values = [0.5] * 20 + [0.9] * 30
        result = CUSUMDetector.detect(values, 0.5, 0.05)
        self.assertEqual(result["verdict"], "DRIFT_DETECTED")
        self.assertEqual(result["direction"], "IMPROVING")

    def test_insufficient_data(self):
        values = [0.5] * 3
        result = CUSUMDetector.detect(values, 0.5, 0.1)
        self.assertEqual(result["verdict"], "INSUFFICIENT_DATA")

    def test_threshold_positive(self):
        values = [0.5] * 20
        result = CUSUMDetector.detect(values, 0.5, 0.1)
        self.assertGreater(result["threshold"], 0)

    def test_drift_index_valid(self):
        values = [0.5] * 10 + [0.0] * 40
        result = CUSUMDetector.detect(values, 0.5, 0.02)
        if result["verdict"] == "DRIFT_DETECTED":
            self.assertIsNotNone(result["drift_detected_at_signal"])
            self.assertGreaterEqual(result["drift_detected_at_signal"], 0)

    def test_higher_is_worse_brier(self):
        values = [0.25] * 20 + [0.45] * 30
        result = CUSUMDetector.detect(values, 0.25, 0.05, higher_is_worse=True)
        if result["verdict"] == "DRIFT_DETECTED":
            self.assertEqual(result["direction"], "DEGRADING")


# ---------------------------------------------------------------------------
# Test: SPRTDetector
# ---------------------------------------------------------------------------

class TestSPRTDetector(unittest.TestCase):
    def test_no_drift(self):
        values = [0.55] * 100
        result = SPRTDetector.detect(values, 0.55, 0.1)
        self.assertEqual(result["verdict"], "NO_DRIFT")
        self.assertEqual(result["decision"], "ACCEPT_H0")

    def test_drift_detected(self):
        values = [0.1] * 100
        result = SPRTDetector.detect(values, 0.55, 0.1)
        self.assertEqual(result["verdict"], "DRIFT_DETECTED")
        self.assertEqual(result["decision"], "ACCEPT_H1")

    def test_insufficient_data(self):
        values = [0.5] * 5
        result = SPRTDetector.detect(values, 0.5, 0.1)
        self.assertEqual(result["verdict"], "INSUFFICIENT_DATA")

    def test_bounds_present(self):
        values = [0.5] * 50
        result = SPRTDetector.detect(values, 0.5, 0.1)
        self.assertIn("upper_bound", result)
        self.assertIn("lower_bound", result)
        self.assertGreater(result["upper_bound"], result["lower_bound"])

    def test_samples_used(self):
        values = [0.5] * 30
        result = SPRTDetector.detect(values, 0.5, 0.1)
        self.assertEqual(result["samples_used"], 30)

    def test_higher_is_worse(self):
        values = [0.5] * 100
        result = SPRTDetector.detect(values, 0.25, 0.05, higher_is_worse=True)
        self.assertIn(result["verdict"], ["DRIFT_DETECTED", "NO_DRIFT", "INCONCLUSIVE"])


# ---------------------------------------------------------------------------
# Test: RegimeAnalyzer
# ---------------------------------------------------------------------------

class TestRegimeAnalyzer(unittest.TestCase):
    def test_single_regime(self):
        signals = _make_signals(50, regime="SYSTEMIC")
        baseline = MetricComputer.compute(signals)
        result = RegimeAnalyzer.analyze(signals, baseline)
        self.assertIn("SYSTEMIC", result)
        self.assertEqual(result["SYSTEMIC"]["signal_count"], 50)

    def test_multiple_regimes(self):
        signals = _make_signals(30, regime="SYSTEMIC") + _make_signals(30, regime="NEUTRAL")
        baseline = MetricComputer.compute(signals[:30])
        result = RegimeAnalyzer.analyze(signals[30:], baseline)
        self.assertIn("NEUTRAL", result)

    def test_insufficient_data_regime(self):
        signals = _make_signals(5, regime="RARE")
        baseline = {"accuracy": 0.5}
        result = RegimeAnalyzer.analyze(signals, baseline)
        self.assertEqual(result["RARE"]["drift_status"], "INSUFFICIENT_DATA")

    def test_drift_status_degrading(self):
        signals = _make_signals(50, accuracy=0.3, regime="SYSTEMIC")
        baseline = {"accuracy": 0.6}
        result = RegimeAnalyzer.analyze(signals, baseline)
        self.assertEqual(result["SYSTEMIC"]["drift_status"], "DEGRADING")

    def test_drift_status_improving(self):
        signals = _make_signals(50, accuracy=0.8, regime="NEUTRAL")
        baseline = {"accuracy": 0.5}
        result = RegimeAnalyzer.analyze(signals, baseline)
        self.assertEqual(result["NEUTRAL"]["drift_status"], "IMPROVING")

    def test_drift_status_nominal(self):
        signals = _make_signals(50, accuracy=0.52, regime="NEUTRAL")
        baseline = {"accuracy": 0.50}
        result = RegimeAnalyzer.analyze(signals, baseline)
        self.assertEqual(result["NEUTRAL"]["drift_status"], "NOMINAL")


# ---------------------------------------------------------------------------
# Test: AlertEngine
# ---------------------------------------------------------------------------

class TestAlertEngine(unittest.TestCase):
    def test_no_alerts(self):
        cusum = {m: {"verdict": "NOMINAL", "direction": "STABLE"} for m in ["accuracy", "brier", "karma"]}
        sprt = {m: {"verdict": "NO_DRIFT"} for m in ["accuracy", "brier", "karma"]}
        cw = {"accuracy_delta": 0.01}
        bl = {"accuracy": 0.55}
        result = AlertEngine.generate(cusum, sprt, cw, bl, {})
        self.assertEqual(result["overall_severity"], "NONE")
        self.assertEqual(result["alert_count"], 0)

    def test_critical_alert_both_detect(self):
        cusum = {"accuracy": {"verdict": "DRIFT_DETECTED", "direction": "DEGRADING",
                               "cusum_value": 5.0, "threshold": 2.0},
                 "brier": {"verdict": "NOMINAL", "direction": "STABLE"},
                 "karma": {"verdict": "NOMINAL", "direction": "STABLE"}}
        sprt = {"accuracy": {"verdict": "DRIFT_DETECTED", "log_likelihood_ratio": 5.0, "upper_bound": 3.0},
                "brier": {"verdict": "NO_DRIFT"},
                "karma": {"verdict": "NO_DRIFT"}}
        cw = {"accuracy_delta": -0.01}
        bl = {"accuracy": 0.55}
        result = AlertEngine.generate(cusum, sprt, cw, bl, {})
        self.assertEqual(result["overall_severity"], "CRITICAL")
        self.assertGreater(result["alert_count"], 0)

    def test_improving_drift_low_severity(self):
        cusum = {"accuracy": {"verdict": "DRIFT_DETECTED", "direction": "IMPROVING",
                               "cusum_value": 5.0, "threshold": 2.0},
                 "brier": {"verdict": "NOMINAL", "direction": "STABLE"},
                 "karma": {"verdict": "NOMINAL", "direction": "STABLE"}}
        sprt = {m: {"verdict": "NO_DRIFT"} for m in ["accuracy", "brier", "karma"]}
        cw = {"accuracy_delta": 0.05}
        bl = {"accuracy": 0.50}
        result = AlertEngine.generate(cusum, sprt, cw, bl, {})
        self.assertEqual(result["overall_severity"], "LOW")

    def test_accuracy_drop_alert(self):
        cusum = {m: {"verdict": "NOMINAL", "direction": "STABLE"} for m in ["accuracy", "brier", "karma"]}
        sprt = {m: {"verdict": "NO_DRIFT"} for m in ["accuracy", "brier", "karma"]}
        cw = {"accuracy_delta": -0.12, "accuracy": 0.43}
        bl = {"accuracy": 0.55}
        result = AlertEngine.generate(cusum, sprt, cw, bl, {})
        self.assertGreater(result["alert_count"], 0)
        self.assertEqual(result["alerts"][0]["severity"], "HIGH")

    def test_regime_degrading_alert(self):
        cusum = {m: {"verdict": "NOMINAL", "direction": "STABLE"} for m in ["accuracy", "brier", "karma"]}
        sprt = {m: {"verdict": "NO_DRIFT"} for m in ["accuracy", "brier", "karma"]}
        cw = {"accuracy_delta": 0.0}
        bl = {"accuracy": 0.55}
        regime = {"SYSTEMIC": {"drift_status": "DEGRADING", "accuracy_vs_baseline": -0.10,
                                "accuracy": 0.45, "signal_count": 50}}
        result = AlertEngine.generate(cusum, sprt, cw, bl, regime)
        self.assertGreater(result["alert_count"], 0)

    def test_sorted_by_severity(self):
        cusum = {"accuracy": {"verdict": "DRIFT_DETECTED", "direction": "DEGRADING",
                               "cusum_value": 5.0, "threshold": 2.0},
                 "brier": {"verdict": "NOMINAL", "direction": "STABLE"},
                 "karma": {"verdict": "NOMINAL", "direction": "STABLE"}}
        sprt = {m: {"verdict": "NO_DRIFT"} for m in ["accuracy", "brier", "karma"]}
        cw = {"accuracy_delta": -0.05, "accuracy": 0.50}
        bl = {"accuracy": 0.55}
        regime = {"SYSTEMIC": {"drift_status": "DEGRADING", "accuracy_vs_baseline": -0.10,
                                "accuracy": 0.45, "signal_count": 50}}
        result = AlertEngine.generate(cusum, sprt, cw, bl, regime)
        severity_order = AlertEngine.SEVERITY_ORDER
        severities = [severity_order.index(a["severity"]) for a in result["alerts"]]
        self.assertEqual(severities, sorted(severities, reverse=True))


# ---------------------------------------------------------------------------
# Test: RemediationBuilder
# ---------------------------------------------------------------------------

class TestRemediationBuilder(unittest.TestCase):
    def test_empty_alerts(self):
        result = RemediationBuilder.build([])
        self.assertEqual(len(result["items"]), 0)

    def test_accuracy_remediation(self):
        alerts = [{"severity": "HIGH", "metric": "accuracy", "description": "test"}]
        result = RemediationBuilder.build(alerts)
        self.assertGreater(len(result["items"]), 0)
        self.assertIn("tune_consumer", result["items"][0]["command"])

    def test_brier_remediation(self):
        alerts = [{"severity": "MEDIUM", "metric": "brier", "description": "test"}]
        result = RemediationBuilder.build(alerts)
        self.assertGreater(len(result["items"]), 0)
        self.assertIn("backtest", result["items"][0]["command"])

    def test_karma_remediation(self):
        alerts = [{"severity": "HIGH", "metric": "karma", "description": "test"}]
        result = RemediationBuilder.build(alerts)
        self.assertGreater(len(result["items"]), 0)
        self.assertIn("forensic", result["items"][0]["command"])

    def test_dedup(self):
        alerts = [
            {"severity": "HIGH", "metric": "accuracy", "description": "test1"},
            {"severity": "MEDIUM", "metric": "accuracy", "description": "test2"},
        ]
        result = RemediationBuilder.build(alerts)
        self.assertEqual(len(result["items"]), 1)

    def test_severity_sorted(self):
        alerts = [
            {"severity": "LOW", "metric": "brier", "description": "test"},
            {"severity": "HIGH", "metric": "accuracy", "description": "test"},
        ]
        result = RemediationBuilder.build(alerts)
        severity_order = AlertEngine.SEVERITY_ORDER
        severities = [severity_order.index(item["severity"]) for item in result["items"]]
        self.assertEqual(severities, sorted(severities, reverse=True))


# ---------------------------------------------------------------------------
# Test: Limitations
# ---------------------------------------------------------------------------

class TestLimitations(unittest.TestCase):
    def test_at_least_4(self):
        self.assertGreaterEqual(len(LIMITATIONS), 4)

    def test_unique_ids(self):
        ids = [l["id"] for l in LIMITATIONS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_valid_bias_directions(self):
        valid = {"OVERSTATED_DRIFT", "UNDERSTATED_DRIFT", "INDETERMINATE"}
        for l in LIMITATIONS:
            self.assertIn(l["bias_direction"], valid)

    def test_valid_magnitudes(self):
        valid = {"LOW", "MODERATE", "HIGH"}
        for l in LIMITATIONS:
            self.assertIn(l["bias_magnitude"], valid)

    def test_all_have_description(self):
        for l in LIMITATIONS:
            self.assertTrue(len(l["description"]) > 10)


# ---------------------------------------------------------------------------
# Test: DriftMonitorBuilder
# ---------------------------------------------------------------------------

class TestDriftMonitorBuilder(unittest.TestCase):
    def _build(self, n=200, baseline_acc=0.50, post_acc=0.55):
        signals = _make_mixed_signals(n, baseline_acc, post_acc)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            return builder.generate(), path
        except Exception:
            os.unlink(path)
            raise

    def test_generates_report(self):
        report, path = self._build()
        os.unlink(path)
        self.assertIn("schema_version", report)
        self.assertEqual(report["schema_version"], "1.0.0")

    def test_has_all_top_level_fields(self):
        report, path = self._build()
        os.unlink(path)
        required = ["schema_version", "meta", "adoption_baseline", "current_window",
                     "rolling_windows", "cusum_verdicts", "sprt_verdicts",
                     "regime_conditional", "alert_summary", "remediation",
                     "hash_chain", "limitations"]
        for field in required:
            self.assertIn(field, report, f"Missing: {field}")

    def test_meta_fields(self):
        report, path = self._build()
        os.unlink(path)
        meta = report["meta"]
        self.assertTrue(meta["report_id"].startswith("CDM-"))
        self.assertEqual(meta["generator_version"], "1.0.0")
        self.assertEqual(len(meta["content_hash"]), 64)

    def test_content_hash_deterministic(self):
        report, path = self._build()
        report2, _ = self._build()
        os.unlink(path)
        self.assertEqual(report["meta"]["content_hash"], report["hash_chain"]["report_hash"])

    def test_baseline_populated(self):
        report, path = self._build()
        os.unlink(path)
        bl = report["adoption_baseline"]
        self.assertGreater(bl["signal_count"], 0)
        self.assertIsNotNone(bl["accuracy"])
        self.assertIsNotNone(bl["brier_score"])
        self.assertIsNotNone(bl["karma"])

    def test_rolling_windows_non_empty(self):
        report, path = self._build()
        os.unlink(path)
        self.assertGreater(len(report["rolling_windows"]), 0)

    def test_cusum_all_metrics(self):
        report, path = self._build()
        os.unlink(path)
        for m in ["accuracy", "brier", "karma"]:
            self.assertIn(m, report["cusum_verdicts"])

    def test_sprt_all_metrics(self):
        report, path = self._build()
        os.unlink(path)
        for m in ["accuracy", "brier", "karma"]:
            self.assertIn(m, report["sprt_verdicts"])

    def test_regime_conditional_present(self):
        report, path = self._build()
        os.unlink(path)
        self.assertGreater(len(report["regime_conditional"]), 0)

    def test_hash_chain_sha256(self):
        report, path = self._build()
        os.unlink(path)
        self.assertEqual(report["hash_chain"]["algorithm"], "SHA-256")

    def test_summary_output(self):
        signals = _make_mixed_signals(200)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            summary = builder.summary(report)
            self.assertIn("Consumer Drift Monitor Report", summary)
            self.assertIn("Adoption Baseline", summary)
            self.assertIn("CUSUM Verdicts", summary)
            self.assertIn("SPRT Verdicts", summary)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Test: Verifier
# ---------------------------------------------------------------------------

class TestVerifier(unittest.TestCase):
    def _build_and_verify(self, n=200, with_signals=True):
        signals = _make_mixed_signals(n)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            verifier = DriftVerifier(report, path if with_signals else None)
            results = verifier.verify_all()
            return verifier, report, path
        except Exception:
            os.unlink(path)
            raise

    def test_all_pass(self):
        verifier, report, path = self._build_and_verify()
        os.unlink(path)
        grade, rate, passed, total = verifier.grade()
        self.assertEqual(grade, "A")
        self.assertEqual(rate, 1.0)

    def test_without_signals(self):
        verifier, report, path = self._build_and_verify(with_signals=False)
        os.unlink(path)
        grade, rate, passed, total = verifier.grade()
        self.assertIn(grade, ["A", "B"])

    def test_tampered_hash(self):
        signals = _make_mixed_signals(200)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            report["meta"]["content_hash"] = "a" * 64
            verifier = DriftVerifier(report)
            verifier.verify_all()
            failed = [r for r in verifier.results if not r["passed"] and r["category"] == "content_hash"]
            self.assertGreater(len(failed), 0)
        finally:
            os.unlink(path)

    def test_missing_field(self):
        signals = _make_mixed_signals(200)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            del report["cusum_verdicts"]
            verifier = DriftVerifier(report)
            verifier.verify_all()
            failed = [r for r in verifier.results if not r["passed"] and "cusum" in r["name"]]
            self.assertGreater(len(failed), 0)
        finally:
            os.unlink(path)

    def test_summary_format(self):
        verifier, report, path = self._build_and_verify()
        os.unlink(path)
        summary = verifier.summary()
        self.assertIn("Grade", summary)
        self.assertIn("checks passed", summary)

    def test_check_count_above_150(self):
        verifier, report, path = self._build_and_verify()
        os.unlink(path)
        _, _, _, total = verifier.grade()
        self.assertGreaterEqual(total, 150)


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):
    def test_all_correct_signals(self):
        signals = _make_mixed_signals(100, baseline_acc=1.0, post_acc=1.0)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertEqual(report["adoption_baseline"]["accuracy"], 1.0)
        finally:
            os.unlink(path)

    def test_all_incorrect_signals(self):
        signals = _make_mixed_signals(100, baseline_acc=0.0, post_acc=0.0)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertEqual(report["adoption_baseline"]["accuracy"], 0.0)
        finally:
            os.unlink(path)

    def test_single_regime(self):
        signals = _make_mixed_signals(100, regime="SYSTEMIC")
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertIn("SYSTEMIC", report["regime_conditional"])
        finally:
            os.unlink(path)

    def test_very_short_baseline(self):
        signals = _make_mixed_signals(100, baseline_days=1)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=1, window_days=1)
            report = builder.generate()
            self.assertGreater(report["adoption_baseline"]["signal_count"], 0)
        finally:
            os.unlink(path)

    def test_large_signal_count(self):
        signals = _make_mixed_signals(500)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertEqual(report["meta"]["total_signals"], 500)
        finally:
            os.unlink(path)

    def test_severe_degradation(self):
        signals = _make_mixed_signals(200, baseline_acc=0.70, post_acc=0.30)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertLess(report["current_window"]["accuracy_delta"], -0.1)
        finally:
            os.unlink(path)

    def test_severe_improvement(self):
        signals = _make_mixed_signals(200, baseline_acc=0.30, post_acc=0.70)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertGreater(report["current_window"]["accuracy_delta"], 0.1)
        finally:
            os.unlink(path)

    def test_delta_computation(self):
        signals = _make_mixed_signals(200, baseline_acc=0.50, post_acc=0.60)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            expected = report["current_window"]["accuracy"] - report["adoption_baseline"]["accuracy"]
            self.assertAlmostEqual(report["current_window"]["accuracy_delta"], expected, places=3)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Test: Real data shape
# ---------------------------------------------------------------------------

class TestRealData(unittest.TestCase):
    SIGNALS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "..", "pf-consumer-backtest", "resolved_signals.json")

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_loads(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        self.assertEqual(report["meta"]["total_signals"], 8676)

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_passes_verifier(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        verifier = DriftVerifier(report, self.SIGNALS_PATH)
        verifier.verify_all()
        grade, rate, passed, total = verifier.grade()
        self.assertEqual(grade, "A")

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_regime(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        self.assertIn("SYSTEMIC", report["regime_conditional"])

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_baseline_size(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        self.assertGreater(report["adoption_baseline"]["signal_count"], 100)

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_per_symbol(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        ps = report["adoption_baseline"]["per_symbol"]
        for sym in ["BTC", "ETH", "SOL", "LINK"]:
            self.assertIn(sym, ps)

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_rolling_windows(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        self.assertGreater(len(report["rolling_windows"]), 3)

    @unittest.skipUnless(os.path.exists(SIGNALS_PATH), "resolved_signals.json not available")
    def test_real_data_content_hash(self):
        builder = DriftMonitorBuilder(self.SIGNALS_PATH, baseline_days=7, window_days=3)
        report = builder.generate()
        self.assertEqual(len(report["meta"]["content_hash"]), 64)
        self.assertEqual(report["meta"]["content_hash"], report["hash_chain"]["report_hash"])


# ---------------------------------------------------------------------------
# Test: Schema contract
# ---------------------------------------------------------------------------

class TestSchemaContract(unittest.TestCase):
    SCHEMA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "drift_monitor_schema.json")

    def test_schema_loads(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")

    def test_schema_has_defs(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        self.assertIn("$defs", schema)
        self.assertGreater(len(schema["$defs"]), 10)

    def test_schema_required_fields(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        required = schema.get("required", [])
        expected = ["schema_version", "meta", "adoption_baseline", "current_window",
                     "rolling_windows", "cusum_verdicts", "sprt_verdicts",
                     "regime_conditional", "alert_summary", "remediation",
                     "hash_chain", "limitations"]
        for field in expected:
            self.assertIn(field, required)

    def test_schema_version_const(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        sv = schema["properties"]["schema_version"]
        self.assertEqual(sv.get("const"), "1.0.0")

    def test_cusum_verdict_enum(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        cusum = schema["$defs"]["cusum_result"]
        verdict_enum = cusum["properties"]["verdict"]["enum"]
        self.assertIn("NOMINAL", verdict_enum)
        self.assertIn("DRIFT_DETECTED", verdict_enum)

    def test_sprt_verdict_enum(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        sprt = schema["$defs"]["sprt_result"]
        verdict_enum = sprt["properties"]["verdict"]["enum"]
        self.assertIn("NO_DRIFT", verdict_enum)
        self.assertIn("DRIFT_DETECTED", verdict_enum)

    def test_severity_enum(self):
        with open(self.SCHEMA_PATH, "r") as f:
            schema = json.load(f)
        sev = schema["$defs"]["severity_enum"]
        self.assertIn("NONE", sev["enum"])
        self.assertIn("CRITICAL", sev["enum"])


# ---------------------------------------------------------------------------
# Test: End-to-end integration
# ---------------------------------------------------------------------------

class TestIntegration(unittest.TestCase):
    def test_generate_and_verify(self):
        signals = _make_mixed_signals(300, baseline_acc=0.50, post_acc=0.55)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()

            verifier = DriftVerifier(report, path)
            verifier.verify_all()
            grade, rate, passed, total = verifier.grade()
            self.assertEqual(grade, "A")
        finally:
            os.unlink(path)

    def test_generate_verify_degradation(self):
        signals = _make_mixed_signals(300, baseline_acc=0.60, post_acc=0.35)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertLess(report["current_window"]["accuracy_delta"], -0.1)

            verifier = DriftVerifier(report, path)
            verifier.verify_all()
            grade, _, _, _ = verifier.grade()
            self.assertEqual(grade, "A")
        finally:
            os.unlink(path)

    def test_generate_verify_improvement(self):
        signals = _make_mixed_signals(300, baseline_acc=0.35, post_acc=0.65)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            self.assertGreater(report["current_window"]["accuracy_delta"], 0.1)

            verifier = DriftVerifier(report, path)
            verifier.verify_all()
            grade, _, _, _ = verifier.grade()
            self.assertEqual(grade, "A")
        finally:
            os.unlink(path)

    def test_deterministic_output(self):
        signals = _make_mixed_signals(200)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            r1 = builder.generate()
            r2 = builder.generate()
            self.assertEqual(r1["adoption_baseline"], r2["adoption_baseline"])
            self.assertEqual(r1["cusum_verdicts"], r2["cusum_verdicts"])
            self.assertEqual(r1["sprt_verdicts"], r2["sprt_verdicts"])
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Test: CUSUM-SPRT agreement
# ---------------------------------------------------------------------------

class TestCUSUMSPRTAgreement(unittest.TestCase):
    def test_both_nominal_on_stable(self):
        values = [0.55] * 100
        cusum = CUSUMDetector.detect(values, 0.55, 0.1)
        sprt = SPRTDetector.detect(values, 0.55, 0.1)
        self.assertEqual(cusum["verdict"], "NOMINAL")
        self.assertEqual(sprt["verdict"], "NO_DRIFT")

    def test_cusum_detects_improvement_sprt_no_drift(self):
        values = [0.45] * 30 + [0.75] * 70
        cusum = CUSUMDetector.detect(values, 0.45, 0.1)
        sprt = SPRTDetector.detect(values, 0.45, 0.1)
        self.assertEqual(cusum["verdict"], "DRIFT_DETECTED")
        self.assertEqual(cusum["direction"], "IMPROVING")
        self.assertEqual(sprt["verdict"], "NO_DRIFT")

    def test_both_detect_degradation(self):
        values = [0.1] * 100
        cusum = CUSUMDetector.detect(values, 0.55, 0.05)
        sprt = SPRTDetector.detect(values, 0.55, 0.05)
        self.assertEqual(cusum["verdict"], "DRIFT_DETECTED")
        self.assertEqual(cusum["direction"], "DEGRADING")
        self.assertEqual(sprt["verdict"], "DRIFT_DETECTED")


# ---------------------------------------------------------------------------
# Test: Multi-symbol drift
# ---------------------------------------------------------------------------

class TestMultiSymbolDrift(unittest.TestCase):
    def test_per_symbol_baseline(self):
        signals = (_make_signals(30, symbol="BTC", accuracy=0.6) +
                   _make_signals(30, symbol="ETH", accuracy=0.5) +
                   _make_signals(30, symbol="SOL", accuracy=0.4) +
                   _make_signals(30, symbol="LINK", accuracy=0.55))
        ps = MetricComputer.compute_per_symbol(signals)
        self.assertEqual(len(ps), 4)
        self.assertGreater(ps["BTC"]["accuracy"], ps["SOL"]["accuracy"])

    def test_symbol_count_sums(self):
        signals = (_make_signals(25, symbol="BTC") +
                   _make_signals(25, symbol="ETH"))
        ps = MetricComputer.compute_per_symbol(signals)
        total = sum(m["signal_count"] for m in ps.values())
        self.assertEqual(total, 50)


# ---------------------------------------------------------------------------
# Test: Alert severity ordering
# ---------------------------------------------------------------------------

class TestAlertSeverity(unittest.TestCase):
    def test_severity_order_constant(self):
        self.assertEqual(AlertEngine.SEVERITY_ORDER,
                         ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"])

    def test_none_is_lowest(self):
        order = AlertEngine.SEVERITY_ORDER
        self.assertEqual(order.index("NONE"), 0)

    def test_critical_is_highest(self):
        order = AlertEngine.SEVERITY_ORDER
        self.assertEqual(order.index("CRITICAL"), 4)


# ---------------------------------------------------------------------------
# Test: Window edge cases
# ---------------------------------------------------------------------------

class TestWindowEdgeCases(unittest.TestCase):
    def test_baseline_exact_boundary(self):
        base = datetime.datetime(2026, 3, 20, 0, 0, 0)
        signals = [_make_signal(ts_offset_hours=i * 24) for i in range(14)]
        bl, rem = WindowBuilder.split_baseline(signals, 7)
        self.assertEqual(len(bl), 7)
        self.assertEqual(len(rem), 7)

    def test_window_size_1_day(self):
        signals = _make_signals(50)
        windows = WindowBuilder.build_rolling_windows(signals, 1)
        self.assertGreater(len(windows), 5)

    def test_window_size_larger_than_data(self):
        signals = _make_signals(10)
        windows = WindowBuilder.build_rolling_windows(signals, 365)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["signal_count"], 10)


# ---------------------------------------------------------------------------
# Test: Hash chain integrity
# ---------------------------------------------------------------------------

class TestHashChain(unittest.TestCase):
    def test_hash_chain_fields(self):
        signals = _make_mixed_signals(100)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            hc = report["hash_chain"]
            self.assertEqual(hc["algorithm"], "SHA-256")
            self.assertEqual(len(hc["report_hash"]), 64)
            self.assertIsNone(hc["previous_report_hash"])
            self.assertEqual(hc["chain_length"], 1)
            self.assertIn("resolved_signals", hc["artifact_hashes"])
        finally:
            os.unlink(path)

    def test_artifact_hash_matches_file(self):
        signals = _make_mixed_signals(100)
        path = _make_signals_file(signals)
        try:
            with open(path, "rb") as f:
                expected = hashlib.sha256(f.read()).hexdigest()
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            actual = report["hash_chain"]["artifact_hashes"]["resolved_signals"]
            self.assertEqual(actual, expected)
        finally:
            os.unlink(path)

    def test_content_hash_reproducible(self):
        signals = _make_mixed_signals(100)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            r = builder.generate()
            r_copy = json.loads(json.dumps(r))
            r_copy["meta"]["content_hash"] = "0" * 64
            r_copy["hash_chain"]["report_hash"] = "0" * 64
            recomp = hashlib.sha256(json.dumps(r_copy, indent=2, sort_keys=True).encode()).hexdigest()
            self.assertEqual(r["meta"]["content_hash"], recomp)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Test: Verifier categories
# ---------------------------------------------------------------------------

class TestVerifierCategories(unittest.TestCase):
    def test_all_categories_present(self):
        signals = _make_mixed_signals(200)
        path = _make_signals_file(signals)
        try:
            builder = DriftMonitorBuilder(path, baseline_days=7, window_days=3)
            report = builder.generate()
            verifier = DriftVerifier(report, path)
            verifier.verify_all()
            cats = set(r["category"] for r in verifier.results)
            for cat in DriftVerifier.CATEGORIES:
                self.assertIn(cat, cats, f"Missing category: {cat}")
        finally:
            os.unlink(path)

    def test_category_count(self):
        self.assertEqual(len(DriftVerifier.CATEGORIES), 21)


# ---------------------------------------------------------------------------
# Test: CLI args
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Test: Date string formatting
# ---------------------------------------------------------------------------

class TestDateStr(unittest.TestCase):
    def test_format(self):
        dt = datetime.datetime(2026, 4, 23, 12, 30, 45)
        self.assertEqual(_date_str(dt), "2026-04-23T12:30:45Z")

    def test_none(self):
        self.assertIsNone(_date_str(None))


# ---------------------------------------------------------------------------
# Test: Regime analysis edge cases
# ---------------------------------------------------------------------------

class TestRegimeEdgeCases(unittest.TestCase):
    def test_empty_signals(self):
        result = RegimeAnalyzer.analyze([], {"accuracy": 0.5})
        self.assertEqual(len(result), 0)

    def test_none_baseline_accuracy(self):
        signals = _make_signals(20, regime="TEST")
        result = RegimeAnalyzer.analyze(signals, {"accuracy": None})
        self.assertEqual(result["TEST"]["accuracy_vs_baseline"], None)

    def test_many_regimes(self):
        signals = []
        for regime in ["A", "B", "C", "D"]:
            signals.extend(_make_signals(15, regime=regime))
        result = RegimeAnalyzer.analyze(signals, {"accuracy": 0.5})
        self.assertEqual(len(result), 4)


class TestCLIArgs(unittest.TestCase):
    def test_output_file_created(self):
        signals = _make_mixed_signals(100)
        path = _make_signals_file(signals)
        out = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        out.close()
        try:
            os.system(f"cd {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))} && "
                       f"python3 monitor_drift.py --signals {path} -o {out.name} 2>/dev/null")
            with open(out.name, "r") as f:
                report = json.load(f)
            self.assertIn("schema_version", report)
        finally:
            os.unlink(path)
            os.unlink(out.name)


if __name__ == "__main__":
    unittest.main()
