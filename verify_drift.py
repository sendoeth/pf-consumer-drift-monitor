#!/usr/bin/env python3
"""Zero-trust verifier for Consumer Drift Monitor reports.

Independently recomputes metrics, validates CUSUM/SPRT logic, checks schema
compliance, and produces a graded verification report.

Usage:
    python3 verify_drift.py drift_report.json --signals resolved_signals.json
"""

import argparse
import datetime
import hashlib
import json
import math
import sys


VERSION = "1.0.0"


class DriftVerifier:
    """Zero-trust verifier with categorized checks."""

    CATEGORIES = [
        "structure", "version", "meta", "adoption_baseline", "current_window",
        "rolling_windows", "cusum_structure", "cusum_logic", "sprt_structure",
        "sprt_logic", "regime_structure", "regime_logic", "alert_structure",
        "alert_logic", "remediation", "hash_chain", "content_hash",
        "limitations", "source_recompute", "baseline_recompute",
        "window_recompute",
    ]

    def __init__(self, report, signals_path=None):
        self.report = report
        self.signals_path = signals_path
        self.results = []

    def _record(self, category, name, passed, detail=""):
        self.results.append({
            "category": category,
            "name": name,
            "passed": passed,
            "detail": detail,
        })

    def verify_all(self):
        self._check_structure()
        self._check_version()
        self._check_meta()
        self._check_adoption_baseline()
        self._check_current_window()
        self._check_rolling_windows()
        self._check_cusum_structure()
        self._check_cusum_logic()
        self._check_sprt_structure()
        self._check_sprt_logic()
        self._check_regime_structure()
        self._check_regime_logic()
        self._check_alert_structure()
        self._check_alert_logic()
        self._check_remediation()
        self._check_hash_chain()
        self._check_content_hash()
        self._check_limitations()
        if self.signals_path:
            self._check_source_recompute()
            self._check_baseline_recompute()
            self._check_window_recompute()
        return self.results

    # -- structure --
    def _check_structure(self):
        required = [
            "schema_version", "meta", "adoption_baseline", "current_window",
            "rolling_windows", "cusum_verdicts", "sprt_verdicts",
            "regime_conditional", "alert_summary", "remediation",
            "hash_chain", "limitations",
        ]
        for field in required:
            self._record("structure", f"has_{field}",
                         field in self.report,
                         f"{'present' if field in self.report else 'MISSING'}")
        self._record("structure", "top_level_is_dict",
                     isinstance(self.report, dict), type(self.report).__name__)

    # -- version --
    def _check_version(self):
        sv = self.report.get("schema_version")
        self._record("version", "schema_version_present", sv is not None, str(sv))
        self._record("version", "schema_version_semver",
                     isinstance(sv, str) and len(sv.split(".")) == 3,
                     str(sv))

    # -- meta --
    def _check_meta(self):
        meta = self.report.get("meta", {})
        self._record("meta", "report_id_prefix",
                     str(meta.get("report_id", "")).startswith("CDM-"),
                     meta.get("report_id", ""))
        self._record("meta", "generated_at_present",
                     "generated_at" in meta, meta.get("generated_at", ""))
        self._record("meta", "generator_version",
                     meta.get("generator_version") == "1.0.0",
                     meta.get("generator_version", ""))
        ch = meta.get("content_hash", "")
        self._record("meta", "content_hash_format",
                     isinstance(ch, str) and len(ch) == 64,
                     f"len={len(ch) if isinstance(ch, str) else 'N/A'}")
        self._record("meta", "total_signals_positive",
                     isinstance(meta.get("total_signals"), int) and meta["total_signals"] > 0,
                     str(meta.get("total_signals")))
        self._record("meta", "window_size_days_positive",
                     isinstance(meta.get("window_size_days"), (int, float)) and meta["window_size_days"] > 0,
                     str(meta.get("window_size_days")))
        self._record("meta", "baseline_size_positive",
                     isinstance(meta.get("baseline_size"), int) and meta["baseline_size"] > 0,
                     str(meta.get("baseline_size")))
        self._record("meta", "source_artifact_present",
                     bool(meta.get("source_artifact")),
                     meta.get("source_artifact", ""))

    # -- adoption_baseline --
    def _check_adoption_baseline(self):
        bl = self.report.get("adoption_baseline", {})
        required_fields = ["start_date", "end_date", "signal_count", "accuracy", "brier_score", "karma", "per_symbol"]
        for f in required_fields:
            self._record("adoption_baseline", f"has_{f}", f in bl,
                         f"{'present' if f in bl else 'MISSING'}")
        acc = bl.get("accuracy")
        if acc is not None:
            self._record("adoption_baseline", "accuracy_range",
                         0 <= acc <= 1, f"{acc}")
        brier = bl.get("brier_score")
        if brier is not None:
            self._record("adoption_baseline", "brier_range",
                         0 <= brier <= 1, f"{brier}")
        ps = bl.get("per_symbol", {})
        self._record("adoption_baseline", "per_symbol_non_empty",
                     len(ps) > 0, f"{len(ps)} symbols")
        for sym, metrics in ps.items():
            self._record("adoption_baseline", f"symbol_{sym}_has_accuracy",
                         "accuracy" in metrics, sym)
            self._record("adoption_baseline", f"symbol_{sym}_has_count",
                         "signal_count" in metrics, sym)

    # -- current_window --
    def _check_current_window(self):
        cw = self.report.get("current_window", {})
        required_fields = ["start_date", "end_date", "signal_count", "accuracy",
                           "brier_score", "karma", "accuracy_delta", "brier_delta", "karma_delta"]
        for f in required_fields:
            self._record("current_window", f"has_{f}", f in cw,
                         f"{'present' if f in cw else 'MISSING'}")
        bl = self.report.get("adoption_baseline", {})
        if cw.get("accuracy") is not None and bl.get("accuracy") is not None:
            expected_delta = round(cw["accuracy"] - bl["accuracy"], 6)
            actual_delta = cw.get("accuracy_delta")
            self._record("current_window", "accuracy_delta_correct",
                         actual_delta is not None and abs(actual_delta - expected_delta) < 0.001,
                         f"expected {expected_delta}, got {actual_delta}")
        if cw.get("brier_score") is not None and bl.get("brier_score") is not None:
            expected = round(cw["brier_score"] - bl["brier_score"], 6)
            actual = cw.get("brier_delta")
            self._record("current_window", "brier_delta_correct",
                         actual is not None and abs(actual - expected) < 0.001,
                         f"expected {expected}, got {actual}")
        if cw.get("karma") is not None and bl.get("karma") is not None:
            expected = round(cw["karma"] - bl["karma"], 6)
            actual = cw.get("karma_delta")
            self._record("current_window", "karma_delta_correct",
                         actual is not None and abs(actual - expected) < 0.001,
                         f"expected {expected}, got {actual}")

    # -- rolling_windows --
    def _check_rolling_windows(self):
        rw = self.report.get("rolling_windows", [])
        self._record("rolling_windows", "is_array", isinstance(rw, list), type(rw).__name__)
        self._record("rolling_windows", "non_empty", len(rw) > 0, f"{len(rw)} windows")
        for i, w in enumerate(rw):
            self._record("rolling_windows", f"window_{i}_has_id",
                         "window_id" in w, str(w.get("window_id")))
            self._record("rolling_windows", f"window_{i}_has_dates",
                         "start_date" in w and "end_date" in w, "")
            self._record("rolling_windows", f"window_{i}_has_metrics",
                         "accuracy" in w and "brier_score" in w and "karma" in w, "")
        if len(rw) >= 2:
            ids = [w.get("window_id") for w in rw]
            self._record("rolling_windows", "ids_sequential",
                         ids == list(range(len(rw))),
                         f"ids: {ids[:5]}...")
        total_signals = sum(w.get("signal_count", 0) for w in rw)
        expected = self.report.get("meta", {}).get("total_signals", 0)
        self._record("rolling_windows", "signal_count_sums_to_total",
                     total_signals == expected,
                     f"windows sum={total_signals}, meta total={expected}")

    # -- cusum_structure --
    def _check_cusum_structure(self):
        cv = self.report.get("cusum_verdicts", {})
        for metric in ["accuracy", "brier", "karma"]:
            self._record("cusum_structure", f"has_{metric}", metric in cv,
                         f"{'present' if metric in cv else 'MISSING'}")
            r = cv.get(metric, {})
            self._record("cusum_structure", f"{metric}_has_verdict",
                         "verdict" in r, r.get("verdict", ""))
            self._record("cusum_structure", f"{metric}_verdict_enum",
                         r.get("verdict") in ["NOMINAL", "DRIFT_DETECTED", "INSUFFICIENT_DATA"],
                         r.get("verdict", ""))
            self._record("cusum_structure", f"{metric}_has_cusum_value",
                         "cusum_value" in r, str(r.get("cusum_value")))
            self._record("cusum_structure", f"{metric}_has_threshold",
                         "threshold" in r, str(r.get("threshold")))
            self._record("cusum_structure", f"{metric}_direction_enum",
                         r.get("direction") in ["DEGRADING", "IMPROVING", "STABLE", "UNKNOWN"],
                         r.get("direction", ""))

    # -- cusum_logic --
    def _check_cusum_logic(self):
        cv = self.report.get("cusum_verdicts", {})
        for metric in ["accuracy", "brier", "karma"]:
            r = cv.get(metric, {})
            if r.get("verdict") == "DRIFT_DETECTED":
                self._record("cusum_logic", f"{metric}_cusum_exceeds_threshold",
                             r.get("cusum_value", 0) > r.get("threshold", float("inf")),
                             f"value={r.get('cusum_value')}, threshold={r.get('threshold')}")
                self._record("cusum_logic", f"{metric}_drift_idx_present",
                             r.get("drift_detected_at_signal") is not None,
                             str(r.get("drift_detected_at_signal")))
            elif r.get("verdict") == "NOMINAL":
                self._record("cusum_logic", f"{metric}_cusum_below_threshold",
                             r.get("cusum_value", float("inf")) <= r.get("threshold", 0),
                             f"value={r.get('cusum_value')}, threshold={r.get('threshold')}")
                self._record("cusum_logic", f"{metric}_direction_stable",
                             r.get("direction") == "STABLE", r.get("direction", ""))

    # -- sprt_structure --
    def _check_sprt_structure(self):
        sv = self.report.get("sprt_verdicts", {})
        for metric in ["accuracy", "brier", "karma"]:
            self._record("sprt_structure", f"has_{metric}", metric in sv,
                         f"{'present' if metric in sv else 'MISSING'}")
            r = sv.get(metric, {})
            self._record("sprt_structure", f"{metric}_has_verdict",
                         "verdict" in r, r.get("verdict", ""))
            self._record("sprt_structure", f"{metric}_verdict_enum",
                         r.get("verdict") in ["NO_DRIFT", "DRIFT_DETECTED", "INCONCLUSIVE", "INSUFFICIENT_DATA"],
                         r.get("verdict", ""))
            self._record("sprt_structure", f"{metric}_has_llr",
                         "log_likelihood_ratio" in r, str(r.get("log_likelihood_ratio")))
            self._record("sprt_structure", f"{metric}_has_bounds",
                         "upper_bound" in r and "lower_bound" in r, "")
            self._record("sprt_structure", f"{metric}_decision_enum",
                         r.get("decision") in ["ACCEPT_H0", "ACCEPT_H1", "CONTINUE", "INSUFFICIENT_DATA"],
                         r.get("decision", ""))

    # -- sprt_logic --
    def _check_sprt_logic(self):
        sv = self.report.get("sprt_verdicts", {})
        for metric in ["accuracy", "brier", "karma"]:
            r = sv.get(metric, {})
            llr = r.get("log_likelihood_ratio", 0)
            ub = r.get("upper_bound", 0)
            lb = r.get("lower_bound", 0)
            verdict = r.get("verdict")
            decision = r.get("decision")
            if verdict == "DRIFT_DETECTED":
                self._record("sprt_logic", f"{metric}_llr_above_upper",
                             llr >= ub, f"LLR={llr}, upper={ub}")
                self._record("sprt_logic", f"{metric}_decision_h1",
                             decision == "ACCEPT_H1", decision)
            elif verdict == "NO_DRIFT":
                self._record("sprt_logic", f"{metric}_llr_below_lower",
                             llr <= lb, f"LLR={llr}, lower={lb}")
                self._record("sprt_logic", f"{metric}_decision_h0",
                             decision == "ACCEPT_H0", decision)
            elif verdict == "INCONCLUSIVE":
                self._record("sprt_logic", f"{metric}_llr_in_bounds",
                             lb < llr < ub, f"LLR={llr}, bounds=[{lb},{ub}]")
                self._record("sprt_logic", f"{metric}_decision_continue",
                             decision == "CONTINUE", decision)

    # -- regime_structure --
    def _check_regime_structure(self):
        rc = self.report.get("regime_conditional", {})
        self._record("regime_structure", "is_dict", isinstance(rc, dict), type(rc).__name__)
        self._record("regime_structure", "non_empty", len(rc) > 0, f"{len(rc)} regimes")
        for regime, data in rc.items():
            for f in ["signal_count", "accuracy", "brier_score", "karma", "accuracy_vs_baseline", "drift_status"]:
                self._record("regime_structure", f"{regime}_{f}_present",
                             f in data, f"{'present' if f in data else 'MISSING'}")
            self._record("regime_structure", f"{regime}_drift_status_enum",
                         data.get("drift_status") in ["NOMINAL", "DEGRADING", "IMPROVING", "INSUFFICIENT_DATA"],
                         data.get("drift_status", ""))

    # -- regime_logic --
    def _check_regime_logic(self):
        rc = self.report.get("regime_conditional", {})
        total_regime_signals = sum(d.get("signal_count", 0) for d in rc.values())
        monitored = self.report.get("current_window", {}).get("signal_count", 0)
        self._record("regime_logic", "regime_signals_sum_to_monitored",
                     total_regime_signals == monitored,
                     f"regimes sum={total_regime_signals}, monitored={monitored}")
        bl_acc = self.report.get("adoption_baseline", {}).get("accuracy")
        for regime, data in rc.items():
            if data.get("accuracy") is not None and bl_acc is not None:
                expected_vs = round(data["accuracy"] - bl_acc, 6)
                actual_vs = data.get("accuracy_vs_baseline")
                self._record("regime_logic", f"{regime}_accuracy_vs_baseline_correct",
                             actual_vs is not None and abs(actual_vs - expected_vs) < 0.001,
                             f"expected {expected_vs}, got {actual_vs}")

    # -- alert_structure --
    def _check_alert_structure(self):
        a = self.report.get("alert_summary", {})
        self._record("alert_structure", "has_overall_severity",
                     "overall_severity" in a, a.get("overall_severity", ""))
        self._record("alert_structure", "severity_enum",
                     a.get("overall_severity") in ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
                     a.get("overall_severity", ""))
        self._record("alert_structure", "has_alert_count",
                     "alert_count" in a, str(a.get("alert_count")))
        self._record("alert_structure", "has_alerts_array",
                     isinstance(a.get("alerts"), list), "")
        self._record("alert_structure", "count_matches_array",
                     a.get("alert_count") == len(a.get("alerts", [])),
                     f"count={a.get('alert_count')}, len={len(a.get('alerts', []))}")
        for i, alert in enumerate(a.get("alerts", [])):
            self._record("alert_structure", f"alert_{i}_has_id",
                         "alert_id" in alert, alert.get("alert_id", ""))
            self._record("alert_structure", f"alert_{i}_severity_enum",
                         alert.get("severity") in ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
                         alert.get("severity", ""))
            self._record("alert_structure", f"alert_{i}_has_metric",
                         bool(alert.get("metric")), alert.get("metric", ""))
            self._record("alert_structure", f"alert_{i}_has_description",
                         bool(alert.get("description")), "")
            self._record("alert_structure", f"alert_{i}_has_evidence",
                         bool(alert.get("evidence")), "")

    # -- alert_logic --
    def _check_alert_logic(self):
        a = self.report.get("alert_summary", {})
        alerts = a.get("alerts", [])
        if alerts:
            severity_order = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
            severities = [severity_order.index(al.get("severity", "NONE")) for al in alerts]
            self._record("alert_logic", "sorted_by_severity_desc",
                         severities == sorted(severities, reverse=True),
                         f"severities: {[alerts[i].get('severity') for i in range(min(3, len(alerts)))]}")
            highest = alerts[0].get("severity") if alerts else "NONE"
            self._record("alert_logic", "overall_matches_highest",
                         a.get("overall_severity") == highest,
                         f"overall={a.get('overall_severity')}, highest={highest}")
        else:
            self._record("alert_logic", "no_alerts_means_none",
                         a.get("overall_severity") == "NONE",
                         a.get("overall_severity", ""))

    # -- remediation --
    def _check_remediation(self):
        r = self.report.get("remediation", {})
        self._record("remediation", "has_items", "items" in r, "")
        items = r.get("items", [])
        self._record("remediation", "is_array", isinstance(items, list), "")
        for i, item in enumerate(items):
            self._record("remediation", f"item_{i}_has_severity",
                         "severity" in item, item.get("severity", ""))
            self._record("remediation", f"item_{i}_has_issue",
                         bool(item.get("issue")), "")
            self._record("remediation", f"item_{i}_has_action",
                         bool(item.get("action")), "")
            self._record("remediation", f"item_{i}_has_command",
                         bool(item.get("command")), "")

    # -- hash_chain --
    def _check_hash_chain(self):
        hc = self.report.get("hash_chain", {})
        self._record("hash_chain", "algorithm_sha256",
                     hc.get("algorithm") == "SHA-256", hc.get("algorithm", ""))
        rh = hc.get("report_hash", "")
        self._record("hash_chain", "report_hash_format",
                     isinstance(rh, str) and len(rh) == 64, f"len={len(rh) if isinstance(rh, str) else 'N/A'}")
        self._record("hash_chain", "chain_length_positive",
                     isinstance(hc.get("chain_length"), int) and hc["chain_length"] >= 1,
                     str(hc.get("chain_length")))
        self._record("hash_chain", "has_artifact_hashes",
                     isinstance(hc.get("artifact_hashes"), dict), "")
        ah = hc.get("artifact_hashes", {})
        self._record("hash_chain", "has_resolved_signals_hash",
                     "resolved_signals" in ah, "")

    # -- content_hash --
    def _check_content_hash(self):
        report_copy = json.loads(json.dumps(self.report))
        report_copy["meta"]["content_hash"] = "0" * 64
        report_copy["hash_chain"]["report_hash"] = "0" * 64
        content = json.dumps(report_copy, indent=2, sort_keys=True)
        expected = hashlib.sha256(content.encode("utf-8")).hexdigest()
        actual = self.report.get("meta", {}).get("content_hash", "")
        self._record("content_hash", "recomputed_matches",
                     actual == expected,
                     f"expected {expected[:16]}..., got {actual[:16]}...")
        rh = self.report.get("hash_chain", {}).get("report_hash", "")
        self._record("content_hash", "hash_chain_matches_meta",
                     rh == actual,
                     f"chain={rh[:16]}..., meta={actual[:16]}...")

    # -- limitations --
    def _check_limitations(self):
        lims = self.report.get("limitations", [])
        self._record("limitations", "is_array", isinstance(lims, list), "")
        self._record("limitations", "at_least_4", len(lims) >= 4, f"{len(lims)} items")
        ids_seen = set()
        for i, lim in enumerate(lims):
            self._record("limitations", f"lim_{i}_has_id",
                         bool(lim.get("id")), lim.get("id", ""))
            self._record("limitations", f"lim_{i}_id_unique",
                         lim.get("id") not in ids_seen, lim.get("id", ""))
            ids_seen.add(lim.get("id"))
            self._record("limitations", f"lim_{i}_has_description",
                         bool(lim.get("description")), "")
            self._record("limitations", f"lim_{i}_bias_direction_enum",
                         lim.get("bias_direction") in ["OVERSTATED_DRIFT", "UNDERSTATED_DRIFT", "INDETERMINATE"],
                         lim.get("bias_direction", ""))
            self._record("limitations", f"lim_{i}_bias_magnitude_enum",
                         lim.get("bias_magnitude") in ["LOW", "MODERATE", "HIGH"],
                         lim.get("bias_magnitude", ""))

    # -- source_recompute (requires signals file) --
    def _check_source_recompute(self):
        try:
            with open(self.signals_path, "rb") as f:
                raw = f.read()
            expected_hash = hashlib.sha256(raw).hexdigest()
            actual_hash = self.report.get("hash_chain", {}).get("artifact_hashes", {}).get("resolved_signals", "")
            self._record("source_recompute", "signals_hash_matches",
                         actual_hash == expected_hash,
                         f"expected {expected_hash[:16]}..., got {actual_hash[:16]}...")
            data = json.loads(raw)
            signals = data.get("signals", [])
            if not signals and isinstance(data, list):
                signals = data
            self._record("source_recompute", "signal_count_matches",
                         len(signals) == self.report.get("meta", {}).get("total_signals", 0),
                         f"file={len(signals)}, report={self.report.get('meta', {}).get('total_signals')}")
        except Exception as e:
            self._record("source_recompute", "signals_file_readable", False, str(e))

    # -- baseline_recompute (requires signals file) --
    def _check_baseline_recompute(self):
        try:
            with open(self.signals_path, "r") as f:
                data = json.load(f)
            signals = data.get("signals", [])
            if not signals and isinstance(data, list):
                signals = data
            parsed = []
            for s in signals:
                ts_str = s.get("timestamp", "")
                ts_str = ts_str.replace("+00:00", "Z").replace("+0000", "Z")
                ts = None
                for fmt in ["%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"]:
                    try:
                        ts = datetime.datetime.strptime(ts_str, fmt)
                        break
                    except ValueError:
                        continue
                if ts:
                    parsed.append({"ts": ts, "correct": s.get("direction_correct", False),
                                   "brier": s.get("brier_score", 0.25),
                                   "conf": s.get("confidence", 0.5)})
            parsed.sort(key=lambda x: x["ts"])

            bl = self.report.get("adoption_baseline", {})
            baseline_count = bl.get("signal_count", 0)
            bl_signals = parsed[:baseline_count]
            if bl_signals:
                hits = sum(1 for s in bl_signals if s["correct"])
                recomp_acc = hits / len(bl_signals)
                reported_acc = bl.get("accuracy", 0)
                self._record("baseline_recompute", "accuracy_matches",
                             abs(recomp_acc - reported_acc) < 0.001,
                             f"recomputed={recomp_acc:.6f}, reported={reported_acc:.6f}")
                recomp_brier = sum(s["brier"] for s in bl_signals) / len(bl_signals)
                reported_brier = bl.get("brier_score", 0)
                self._record("baseline_recompute", "brier_matches",
                             abs(recomp_brier - reported_brier) < 0.001,
                             f"recomputed={recomp_brier:.6f}, reported={reported_brier:.6f}")
                recomp_karma = sum((s["conf"] if s["correct"] else -s["conf"]) for s in bl_signals) / len(bl_signals)
                reported_karma = bl.get("karma", 0)
                self._record("baseline_recompute", "karma_matches",
                             abs(recomp_karma - reported_karma) < 0.001,
                             f"recomputed={recomp_karma:.6f}, reported={reported_karma:.6f}")
        except Exception as e:
            self._record("baseline_recompute", "recompute_failed", False, str(e))

    # -- window_recompute --
    def _check_window_recompute(self):
        try:
            with open(self.signals_path, "r") as f:
                data = json.load(f)
            signals = data.get("signals", [])
            if not signals and isinstance(data, list):
                signals = data
            parsed = []
            for s in signals:
                ts_str = s.get("timestamp", "")
                ts_str = ts_str.replace("+00:00", "Z").replace("+0000", "Z")
                ts = None
                for fmt in ["%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"]:
                    try:
                        ts = datetime.datetime.strptime(ts_str, fmt)
                        break
                    except ValueError:
                        continue
                if ts:
                    parsed.append({"ts": ts, "correct": s.get("direction_correct", False),
                                   "brier": s.get("brier_score", 0.25),
                                   "conf": s.get("confidence", 0.5)})
            parsed.sort(key=lambda x: x["ts"])

            bl_count = self.report.get("adoption_baseline", {}).get("signal_count", 0)
            remainder = parsed[bl_count:]
            cw = self.report.get("current_window", {})
            self._record("window_recompute", "monitored_count_matches",
                         len(remainder) == cw.get("signal_count", -1),
                         f"recomputed={len(remainder)}, reported={cw.get('signal_count')}")
            if remainder:
                hits = sum(1 for s in remainder if s["correct"])
                recomp_acc = hits / len(remainder)
                reported_acc = cw.get("accuracy", 0)
                self._record("window_recompute", "current_accuracy_matches",
                             abs(recomp_acc - reported_acc) < 0.001,
                             f"recomputed={recomp_acc:.6f}, reported={reported_acc:.6f}")
        except Exception as e:
            self._record("window_recompute", "recompute_failed", False, str(e))

    # -- Report generation --
    def grade(self):
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        if total == 0:
            return "F", 0, 0, 0
        rate = passed / total
        if rate >= 0.99:
            grade = "A"
        elif rate >= 0.90:
            grade = "B"
        elif rate >= 0.75:
            grade = "C"
        elif rate >= 0.50:
            grade = "D"
        else:
            grade = "F"
        return grade, rate, passed, total

    def summary(self):
        grade, rate, passed, total = self.grade()
        lines = []
        lines.append(f"Drift Monitor Verification: Grade {grade} — {passed}/{total} checks passed ({rate*100:.1f}%)")
        lines.append("")

        by_cat = {}
        for r in self.results:
            cat = r["category"]
            if cat not in by_cat:
                by_cat[cat] = {"passed": 0, "failed": 0, "checks": []}
            if r["passed"]:
                by_cat[cat]["passed"] += 1
            else:
                by_cat[cat]["failed"] += 1
                by_cat[cat]["checks"].append(r)

        for cat in self.CATEGORIES:
            if cat not in by_cat:
                continue
            data = by_cat[cat]
            total_cat = data["passed"] + data["failed"]
            status = "PASS" if data["failed"] == 0 else "FAIL"
            lines.append(f"  {cat:25s}: {status:4s} ({data['passed']}/{total_cat})")
            for check in data["checks"]:
                lines.append(f"    FAILED: {check['name']} — {check['detail']}")

        lines.append("")
        lines.append(f"Total checks: {total}")
        lines.append(f"Content hash verified: {'YES' if any(r['name'] == 'recomputed_matches' and r['passed'] for r in self.results) else 'NO'}")
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Verify Consumer Drift Monitor report")
    parser.add_argument("report", help="Path to drift_report.json")
    parser.add_argument("--signals", help="Path to resolved_signals.json for recomputation checks")
    args = parser.parse_args()

    with open(args.report, "r") as f:
        report = json.load(f)

    verifier = DriftVerifier(report, args.signals)
    verifier.verify_all()
    print(verifier.summary())

    grade, rate, passed, total = verifier.grade()
    sys.exit(0 if grade in ("A", "B") else 1)


if __name__ == "__main__":
    main()
