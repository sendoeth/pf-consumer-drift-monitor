#!/usr/bin/env python3
"""Consumer Drift Monitor — detects signal quality degradation relative to adoption baseline.

Zero external dependencies. Uses CUSUM and SPRT sequential detection on consumer-side
metrics (accuracy, Brier, karma) with regime-conditional breakdowns and alert severity.

Usage:
    python3 monitor_drift.py --signals resolved_signals.json -o drift_report.json
    python3 monitor_drift.py --signals resolved_signals.json --baseline-days 7 --window-days 3
    python3 monitor_drift.py --signals resolved_signals.json --summary
"""

import argparse
import datetime
import hashlib
import json
import math
import sys
import uuid

VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_get(obj, *keys, default=None):
    cur = obj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and isinstance(k, int) and 0 <= k < len(cur):
            cur = cur[k]
        else:
            return default
    return cur


def _round(v, n=6):
    if v is None:
        return None
    return round(v, n)


def _parse_timestamp(ts_str):
    if not ts_str:
        return None
    ts_str = ts_str.replace("+00:00", "Z").replace("+0000", "Z")
    for fmt in [
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
    ]:
        try:
            return datetime.datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return None


def _date_str(dt):
    if dt is None:
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Signal loading and sorting
# ---------------------------------------------------------------------------

class SignalLoader:
    """Load and sort resolved signals from backtest output."""

    @staticmethod
    def load(path):
        with open(path, "r") as f:
            data = json.load(f)
        signals = _safe_get(data, "signals", default=[])
        if not signals and isinstance(data, list):
            signals = data
        parsed = []
        for s in signals:
            ts = _parse_timestamp(_safe_get(s, "timestamp", default=""))
            if ts is None:
                continue
            parsed.append({
                "signal_id": _safe_get(s, "signal_id", default=str(uuid.uuid4())),
                "symbol": _safe_get(s, "symbol", default="UNKNOWN"),
                "direction": _safe_get(s, "direction", default="unknown"),
                "confidence": float(_safe_get(s, "confidence", default=0.5)),
                "timestamp": ts,
                "regime": _safe_get(s, "regime", default="UNKNOWN"),
                "direction_correct": bool(_safe_get(s, "direction_correct", default=False)),
                "outcome": float(_safe_get(s, "outcome", default=0.0)),
                "brier_score": float(_safe_get(s, "brier_score", default=0.25)),
            })
        parsed.sort(key=lambda x: x["timestamp"])
        return parsed


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

class MetricComputer:
    """Compute accuracy, Brier, karma from a list of signals."""

    @staticmethod
    def compute(signals):
        if not signals:
            return {"signal_count": 0, "accuracy": None, "brier_score": None, "karma": None}
        n = len(signals)
        hits = sum(1 for s in signals if s["direction_correct"])
        accuracy = hits / n
        brier = sum(s["brier_score"] for s in signals) / n
        karma = sum((s["confidence"] if s["direction_correct"] else -s["confidence"]) for s in signals) / n
        return {
            "signal_count": n,
            "accuracy": _round(accuracy),
            "brier_score": _round(brier),
            "karma": _round(karma),
        }

    @staticmethod
    def compute_per_symbol(signals):
        by_symbol = {}
        for s in signals:
            sym = s["symbol"]
            if sym not in by_symbol:
                by_symbol[sym] = []
            by_symbol[sym].append(s)
        return {sym: MetricComputer.compute(sigs) for sym, sigs in sorted(by_symbol.items())}


# ---------------------------------------------------------------------------
# Baseline and window computation
# ---------------------------------------------------------------------------

class WindowBuilder:
    """Split signals into adoption baseline and rolling windows."""

    @staticmethod
    def split_baseline(signals, baseline_days):
        if not signals:
            return [], []
        start = signals[0]["timestamp"]
        cutoff = start + datetime.timedelta(days=baseline_days)
        baseline = [s for s in signals if s["timestamp"] < cutoff]
        remainder = [s for s in signals if s["timestamp"] >= cutoff]
        return baseline, remainder

    @staticmethod
    def build_rolling_windows(signals, window_days):
        if not signals:
            return []
        start = signals[0]["timestamp"]
        end = signals[-1]["timestamp"]
        windows = []
        wid = 0
        current_start = start
        while current_start < end:
            current_end = current_start + datetime.timedelta(days=window_days)
            window_signals = [s for s in signals if current_start <= s["timestamp"] < current_end]
            metrics = MetricComputer.compute(window_signals)
            windows.append({
                "window_id": wid,
                "start_date": _date_str(current_start),
                "end_date": _date_str(current_end),
                "signal_count": metrics["signal_count"],
                "accuracy": metrics["accuracy"],
                "brier_score": metrics["brier_score"],
                "karma": metrics["karma"],
            })
            wid += 1
            current_start = current_end
        return windows


# ---------------------------------------------------------------------------
# CUSUM detector
# ---------------------------------------------------------------------------

class CUSUMDetector:
    """Cumulative Sum control chart for drift detection.

    Tracks deviations from the baseline mean. When the cumulative sum
    exceeds a threshold (h = 5 * baseline_std), drift is flagged.
    """

    @staticmethod
    def detect(values, baseline_mean, baseline_std, metric_name="metric", higher_is_worse=False):
        if len(values) < 5:
            return {
                "verdict": "INSUFFICIENT_DATA",
                "cusum_value": 0.0,
                "threshold": 0.0,
                "drift_detected_at_signal": None,
                "direction": "UNKNOWN",
            }
        std = baseline_std if baseline_std > 1e-9 else 0.01
        h = 5.0 * std
        slack = 0.5 * std
        cusum_pos = 0.0
        cusum_neg = 0.0
        max_cusum = 0.0
        drift_idx = None
        for i, v in enumerate(values):
            diff = v - baseline_mean
            cusum_pos = max(0.0, cusum_pos + diff - slack)
            cusum_neg = max(0.0, cusum_neg - diff - slack)
            current_max = max(cusum_pos, cusum_neg)
            if current_max > max_cusum:
                max_cusum = current_max
            if current_max > h and drift_idx is None:
                drift_idx = i
        if drift_idx is not None:
            mean_diff = (sum(values) / len(values)) - baseline_mean
            if higher_is_worse:
                direction = "DEGRADING" if mean_diff > 0 else "IMPROVING"
            else:
                direction = "DEGRADING" if mean_diff < 0 else "IMPROVING"
            return {
                "verdict": "DRIFT_DETECTED",
                "cusum_value": _round(max_cusum),
                "threshold": _round(h),
                "drift_detected_at_signal": drift_idx,
                "direction": direction,
            }
        return {
            "verdict": "NOMINAL",
            "cusum_value": _round(max_cusum),
            "threshold": _round(h),
            "drift_detected_at_signal": None,
            "direction": "STABLE",
        }


# ---------------------------------------------------------------------------
# SPRT detector
# ---------------------------------------------------------------------------

class SPRTDetector:
    """Sequential Probability Ratio Test for drift detection.

    Tests H0: metric = baseline_mean vs H1: metric = baseline_mean - delta
    (or + delta for higher-is-worse metrics like Brier).
    """

    @staticmethod
    def detect(values, baseline_mean, baseline_std, metric_name="metric",
               higher_is_worse=False, alpha=0.05, beta=0.10):
        if len(values) < 10:
            return {
                "verdict": "INSUFFICIENT_DATA",
                "log_likelihood_ratio": 0.0,
                "upper_bound": 0.0,
                "lower_bound": 0.0,
                "samples_used": len(values),
                "decision": "INSUFFICIENT_DATA",
            }
        std = baseline_std if baseline_std > 1e-9 else 0.01
        delta = 1.0 * std
        if higher_is_worse:
            mu0 = baseline_mean
            mu1 = baseline_mean + delta
        else:
            mu0 = baseline_mean
            mu1 = baseline_mean - delta
        upper = math.log((1.0 - beta) / alpha)
        lower = math.log(beta / (1.0 - alpha))
        llr = 0.0
        for v in values:
            if std < 1e-12:
                break
            lr0 = -0.5 * ((v - mu0) / std) ** 2
            lr1 = -0.5 * ((v - mu1) / std) ** 2
            llr += lr1 - lr0

        if llr >= upper:
            return {
                "verdict": "DRIFT_DETECTED",
                "log_likelihood_ratio": _round(llr),
                "upper_bound": _round(upper),
                "lower_bound": _round(lower),
                "samples_used": len(values),
                "decision": "ACCEPT_H1",
            }
        elif llr <= lower:
            return {
                "verdict": "NO_DRIFT",
                "log_likelihood_ratio": _round(llr),
                "upper_bound": _round(upper),
                "lower_bound": _round(lower),
                "samples_used": len(values),
                "decision": "ACCEPT_H0",
            }
        else:
            return {
                "verdict": "INCONCLUSIVE",
                "log_likelihood_ratio": _round(llr),
                "upper_bound": _round(upper),
                "lower_bound": _round(lower),
                "samples_used": len(values),
                "decision": "CONTINUE",
            }


# ---------------------------------------------------------------------------
# Regime-conditional analysis
# ---------------------------------------------------------------------------

class RegimeAnalyzer:
    """Per-regime performance breakdown with drift status."""

    @staticmethod
    def analyze(signals, baseline_metrics):
        by_regime = {}
        for s in signals:
            regime = s["regime"]
            if regime not in by_regime:
                by_regime[regime] = []
            by_regime[regime].append(s)

        baseline_acc = baseline_metrics.get("accuracy")
        result = {}
        for regime, sigs in sorted(by_regime.items()):
            metrics = MetricComputer.compute(sigs)
            acc = metrics["accuracy"]
            if acc is not None and baseline_acc is not None:
                delta = _round(acc - baseline_acc)
            else:
                delta = None

            if metrics["signal_count"] < 10:
                status = "INSUFFICIENT_DATA"
            elif delta is not None and delta < -0.05:
                status = "DEGRADING"
            elif delta is not None and delta > 0.05:
                status = "IMPROVING"
            else:
                status = "NOMINAL"

            result[regime] = {
                "signal_count": metrics["signal_count"],
                "accuracy": metrics["accuracy"],
                "brier_score": metrics["brier_score"],
                "karma": metrics["karma"],
                "accuracy_vs_baseline": delta,
                "drift_status": status,
            }
        return result


# ---------------------------------------------------------------------------
# Alert engine
# ---------------------------------------------------------------------------

class AlertEngine:
    """Generate alerts with severity levels from CUSUM/SPRT verdicts and metric deltas."""

    SEVERITY_ORDER = ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]

    @staticmethod
    def generate(cusum_verdicts, sprt_verdicts, current_window, baseline_metrics, regime_results):
        alerts = []
        aid = 0

        for metric in ["accuracy", "brier", "karma"]:
            cusum = cusum_verdicts.get(metric, {})
            sprt = sprt_verdicts.get(metric, {})
            cusum_direction = cusum.get("direction", "UNKNOWN")
            cusum_degrading = cusum_direction == "DEGRADING"

            if cusum.get("verdict") == "DRIFT_DETECTED" and sprt.get("verdict") == "DRIFT_DETECTED":
                severity = "CRITICAL" if cusum_degrading else "LOW"
                alerts.append({
                    "alert_id": f"ALERT-{aid:03d}",
                    "severity": severity,
                    "metric": metric,
                    "description": f"Both CUSUM and SPRT detect {metric} drift ({cusum_direction} direction).",
                    "evidence": f"CUSUM value {cusum.get('cusum_value', 0):.4f} > threshold {cusum.get('threshold', 0):.4f}; SPRT LLR {sprt.get('log_likelihood_ratio', 0):.4f} exceeds bound.",
                })
                aid += 1
            elif cusum.get("verdict") == "DRIFT_DETECTED":
                severity = "HIGH" if cusum_degrading else "LOW"
                alerts.append({
                    "alert_id": f"ALERT-{aid:03d}",
                    "severity": severity,
                    "metric": metric,
                    "description": f"CUSUM detects {metric} drift ({cusum_direction} direction).",
                    "evidence": f"CUSUM value {cusum.get('cusum_value', 0):.4f} > threshold {cusum.get('threshold', 0):.4f}.",
                })
                aid += 1
            elif sprt.get("verdict") == "DRIFT_DETECTED":
                severity = "HIGH" if cusum_degrading else "MEDIUM"
                alerts.append({
                    "alert_id": f"ALERT-{aid:03d}",
                    "severity": severity,
                    "metric": metric,
                    "description": f"SPRT detects {metric} drift.",
                    "evidence": f"SPRT LLR {sprt.get('log_likelihood_ratio', 0):.4f} exceeds upper bound {sprt.get('upper_bound', 0):.4f}.",
                })
                aid += 1

        acc_delta = current_window.get("accuracy_delta", 0)
        if acc_delta is not None and acc_delta < -0.10:
            alerts.append({
                "alert_id": f"ALERT-{aid:03d}",
                "severity": "HIGH",
                "metric": "accuracy",
                "description": f"Accuracy dropped {abs(acc_delta)*100:.1f}% vs adoption baseline.",
                "evidence": f"Current {current_window.get('accuracy', 0):.4f} vs baseline {baseline_metrics.get('accuracy', 0):.4f}.",
            })
            aid += 1
        elif acc_delta is not None and acc_delta < -0.03:
            alerts.append({
                "alert_id": f"ALERT-{aid:03d}",
                "severity": "MEDIUM",
                "metric": "accuracy",
                "description": f"Accuracy declined {abs(acc_delta)*100:.1f}% vs adoption baseline.",
                "evidence": f"Current {current_window.get('accuracy', 0):.4f} vs baseline {baseline_metrics.get('accuracy', 0):.4f}.",
            })
            aid += 1

        for regime, data in regime_results.items():
            if data.get("drift_status") == "DEGRADING":
                alerts.append({
                    "alert_id": f"ALERT-{aid:03d}",
                    "severity": "MEDIUM",
                    "metric": f"regime_{regime}",
                    "description": f"Regime {regime}: accuracy {data.get('accuracy_vs_baseline', 0):+.4f} vs baseline.",
                    "evidence": f"Accuracy {data.get('accuracy', 0):.4f} on {data.get('signal_count', 0)} signals.",
                })
                aid += 1

        alerts.sort(key=lambda a: AlertEngine.SEVERITY_ORDER.index(a["severity"]), reverse=True)

        if not alerts:
            overall = "NONE"
        else:
            overall = alerts[0]["severity"]

        return {
            "overall_severity": overall,
            "alert_count": len(alerts),
            "alerts": alerts,
        }


# ---------------------------------------------------------------------------
# Remediation builder
# ---------------------------------------------------------------------------

class RemediationBuilder:
    """Build remediation items from alerts."""

    REMEDIATION_MAP = {
        "accuracy": {
            "issue": "Accuracy has degraded relative to adoption baseline.",
            "action": "Re-run consumer tuner to check if threshold or symbol policy adjustments improve accuracy.",
            "command": "python3 tune_consumer.py --signals resolved_signals.json -o tuning_report.json",
        },
        "brier": {
            "issue": "Brier score (calibration) has worsened relative to adoption baseline.",
            "action": "Check confidence calibration and consider recalibrating the producer adapter.",
            "command": "python3 backtest_runner.py --signals resolved_signals.json -o backtest_report.json",
        },
        "karma": {
            "issue": "Karma (risk-adjusted return) has degraded relative to adoption baseline.",
            "action": "Run signal forensics to identify which gates or symbols are causing karma drag.",
            "command": "python3 trace_signal.py --signals resolved_signals.json -o forensic_report.json",
        },
    }

    @staticmethod
    def build(alerts):
        items = []
        seen_metrics = set()
        for alert in alerts:
            base_metric = alert["metric"].replace("regime_", "")
            if base_metric in seen_metrics:
                continue
            if base_metric in RemediationBuilder.REMEDIATION_MAP:
                seen_metrics.add(base_metric)
                template = RemediationBuilder.REMEDIATION_MAP[base_metric]
                items.append({
                    "severity": alert["severity"],
                    "issue": template["issue"],
                    "action": template["action"],
                    "command": template["command"],
                })
            else:
                items.append({
                    "severity": alert["severity"],
                    "issue": alert["description"],
                    "action": "Investigate the regime-conditional breakdown for this metric.",
                    "command": "python3 monitor_drift.py --signals resolved_signals.json --summary",
                })

        severity_order = AlertEngine.SEVERITY_ORDER
        items.sort(key=lambda x: severity_order.index(x["severity"]), reverse=True)
        return {"items": items}


# ---------------------------------------------------------------------------
# Limitations
# ---------------------------------------------------------------------------

LIMITATIONS = [
    {
        "id": "L01",
        "description": "Adoption baseline window is a fixed calendar slice. If the baseline period was atypically good or bad, drift detection may be biased.",
        "bias_direction": "INDETERMINATE",
        "bias_magnitude": "MODERATE",
    },
    {
        "id": "L02",
        "description": "CUSUM and SPRT assume approximately stationary variance. Regime transitions may cause variance spikes that trigger false drift alarms.",
        "bias_direction": "OVERSTATED_DRIFT",
        "bias_magnitude": "MODERATE",
    },
    {
        "id": "L03",
        "description": "Rolling windows use fixed calendar boundaries. Uneven signal density across windows may produce noisy accuracy estimates in sparse windows.",
        "bias_direction": "INDETERMINATE",
        "bias_magnitude": "LOW",
    },
    {
        "id": "L04",
        "description": "Regime-conditional analysis requires sufficient per-regime sample size. Regimes with fewer than 10 signals are marked INSUFFICIENT_DATA but regime boundaries themselves are not validated.",
        "bias_direction": "UNDERSTATED_DRIFT",
        "bias_magnitude": "LOW",
    },
    {
        "id": "L05",
        "description": "Karma computation uses simple confidence-weighted accuracy. It does not account for position sizing, correlation structure, or portfolio-level effects.",
        "bias_direction": "INDETERMINATE",
        "bias_magnitude": "MODERATE",
    },
    {
        "id": "L06",
        "description": "SPRT delta is set to 1.0 standard deviations. This trades detection speed for sensitivity — subtle degradation below 1 sigma may not trigger an alert.",
        "bias_direction": "UNDERSTATED_DRIFT",
        "bias_magnitude": "LOW",
    },
]


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

class DriftMonitorBuilder:
    """Orchestrate drift report generation."""

    def __init__(self, signals_path, baseline_days=7, window_days=3):
        self.signals_path = signals_path
        self.baseline_days = baseline_days
        self.window_days = window_days

    def generate(self):
        signals = SignalLoader.load(self.signals_path)
        if not signals:
            print("ERROR: No signals loaded.", file=sys.stderr)
            sys.exit(1)

        baseline_signals, remainder = WindowBuilder.split_baseline(signals, self.baseline_days)
        if not baseline_signals:
            print("ERROR: No signals in baseline window.", file=sys.stderr)
            sys.exit(1)

        baseline_metrics = MetricComputer.compute(baseline_signals)
        baseline_per_symbol = MetricComputer.compute_per_symbol(baseline_signals)
        adoption_baseline = {
            "start_date": _date_str(baseline_signals[0]["timestamp"]),
            "end_date": _date_str(baseline_signals[-1]["timestamp"]),
            "signal_count": baseline_metrics["signal_count"],
            "accuracy": baseline_metrics["accuracy"],
            "brier_score": baseline_metrics["brier_score"],
            "karma": baseline_metrics["karma"],
            "per_symbol": baseline_per_symbol,
        }

        current_metrics = MetricComputer.compute(remainder) if remainder else MetricComputer.compute([])
        current_window = {
            "start_date": _date_str(remainder[0]["timestamp"]) if remainder else None,
            "end_date": _date_str(remainder[-1]["timestamp"]) if remainder else None,
            "signal_count": current_metrics["signal_count"],
            "accuracy": current_metrics["accuracy"],
            "brier_score": current_metrics["brier_score"],
            "karma": current_metrics["karma"],
            "accuracy_delta": _round((current_metrics["accuracy"] or 0) - (baseline_metrics["accuracy"] or 0)),
            "brier_delta": _round((current_metrics["brier_score"] or 0) - (baseline_metrics["brier_score"] or 0)),
            "karma_delta": _round((current_metrics["karma"] or 0) - (baseline_metrics["karma"] or 0)),
        }

        rolling = WindowBuilder.build_rolling_windows(signals, self.window_days)

        acc_values = [s["outcome"] for s in remainder]
        brier_values = [s["brier_score"] for s in remainder]
        karma_values = [(s["confidence"] if s["direction_correct"] else -s["confidence"]) for s in remainder]

        bl_acc_vals = [s["outcome"] for s in baseline_signals]
        bl_brier_vals = [s["brier_score"] for s in baseline_signals]
        bl_karma_vals = [(s["confidence"] if s["direction_correct"] else -s["confidence"]) for s in baseline_signals]

        def _std(vals):
            if len(vals) < 2:
                return 0.01
            m = sum(vals) / len(vals)
            return max(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)), 1e-9)

        cusum_verdicts = {
            "accuracy": CUSUMDetector.detect(
                acc_values, baseline_metrics["accuracy"] or 0.5,
                _std(bl_acc_vals), "accuracy", higher_is_worse=False),
            "brier": CUSUMDetector.detect(
                brier_values, baseline_metrics["brier_score"] or 0.25,
                _std(bl_brier_vals), "brier", higher_is_worse=True),
            "karma": CUSUMDetector.detect(
                karma_values, baseline_metrics["karma"] or 0.0,
                _std(bl_karma_vals), "karma", higher_is_worse=False),
        }

        sprt_verdicts = {
            "accuracy": SPRTDetector.detect(
                acc_values, baseline_metrics["accuracy"] or 0.5,
                _std(bl_acc_vals), "accuracy", higher_is_worse=False),
            "brier": SPRTDetector.detect(
                brier_values, baseline_metrics["brier_score"] or 0.25,
                _std(bl_brier_vals), "brier", higher_is_worse=True),
            "karma": SPRTDetector.detect(
                karma_values, baseline_metrics["karma"] or 0.0,
                _std(bl_karma_vals), "karma", higher_is_worse=False),
        }

        regime_results = RegimeAnalyzer.analyze(remainder, baseline_metrics)

        alert_summary = AlertEngine.generate(
            cusum_verdicts, sprt_verdicts, current_window, baseline_metrics, regime_results)

        remediation = RemediationBuilder.build(alert_summary["alerts"])

        with open(self.signals_path, "rb") as f:
            signals_hash = hashlib.sha256(f.read()).hexdigest()

        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        report_id = f"CDM-{now.replace(':', '').replace('-', '').replace('T', '').replace('Z', '')}"

        report = {
            "schema_version": "1.0.0",
            "meta": {
                "report_id": report_id,
                "generated_at": now,
                "generator_version": VERSION,
                "content_hash": "0" * 64,
                "source_artifact": self.signals_path,
                "total_signals": len(signals),
                "window_size_days": self.window_days,
                "baseline_size": len(baseline_signals),
            },
            "adoption_baseline": adoption_baseline,
            "current_window": current_window,
            "rolling_windows": rolling,
            "cusum_verdicts": cusum_verdicts,
            "sprt_verdicts": sprt_verdicts,
            "regime_conditional": regime_results,
            "alert_summary": alert_summary,
            "remediation": remediation,
            "hash_chain": {
                "algorithm": "SHA-256",
                "report_hash": "0" * 64,
                "previous_report_hash": None,
                "chain_length": 1,
                "artifact_hashes": {
                    "resolved_signals": signals_hash,
                },
            },
            "limitations": LIMITATIONS,
        }

        content = json.dumps(report, indent=2, sort_keys=True)
        content_hash = _sha256(content)
        report["meta"]["content_hash"] = content_hash
        report["hash_chain"]["report_hash"] = content_hash

        return report

    def summary(self, report):
        lines = []
        lines.append(f"Consumer Drift Monitor Report — {report['meta']['generated_at']}")
        lines.append(f"Signals: {report['meta']['total_signals']} total, "
                      f"baseline {report['adoption_baseline']['signal_count']}, "
                      f"monitored {report['current_window']['signal_count']}")
        lines.append("")

        bl = report["adoption_baseline"]
        cw = report["current_window"]
        lines.append(f"Adoption Baseline: accuracy {bl['accuracy']:.4f}, "
                      f"Brier {bl['brier_score']:.4f}, karma {bl['karma']:.6f}")
        lines.append(f"Current Window:    accuracy {cw['accuracy']:.4f} ({cw['accuracy_delta']:+.4f}), "
                      f"Brier {cw['brier_score']:.4f} ({cw['brier_delta']:+.4f}), "
                      f"karma {cw['karma']:.6f} ({cw['karma_delta']:+.6f})")
        lines.append("")

        lines.append("CUSUM Verdicts:")
        for m in ["accuracy", "brier", "karma"]:
            v = report["cusum_verdicts"][m]
            lines.append(f"  {m:10s}: {v['verdict']:20s} (value {v['cusum_value']:.4f}, "
                          f"threshold {v['threshold']:.4f}, direction {v['direction']})")

        lines.append("SPRT Verdicts:")
        for m in ["accuracy", "brier", "karma"]:
            v = report["sprt_verdicts"][m]
            lines.append(f"  {m:10s}: {v['verdict']:20s} (LLR {v['log_likelihood_ratio']:.4f}, "
                          f"decision {v['decision']})")
        lines.append("")

        lines.append("Regime Conditional:")
        for regime, data in sorted(report["regime_conditional"].items()):
            delta_str = f"{data['accuracy_vs_baseline']:+.4f}" if data['accuracy_vs_baseline'] is not None else "N/A"
            lines.append(f"  {regime:20s}: n={data['signal_count']:5d}, "
                          f"acc={data['accuracy']:.4f} ({delta_str}), "
                          f"status={data['drift_status']}")
        lines.append("")

        alert = report["alert_summary"]
        lines.append(f"Alert Summary: {alert['overall_severity']} ({alert['alert_count']} alerts)")
        for a in alert["alerts"]:
            lines.append(f"  [{a['severity']:8s}] {a['description']}")
        if not alert["alerts"]:
            lines.append("  No alerts.")
        lines.append("")

        lines.append(f"Content Hash: {report['meta']['content_hash']}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Consumer Drift Monitor")
    parser.add_argument("--signals", required=True, help="Path to resolved_signals.json")
    parser.add_argument("-o", "--output", help="Output path for drift report JSON")
    parser.add_argument("--baseline-days", type=float, default=7,
                        help="Number of days for adoption baseline (default: 7)")
    parser.add_argument("--window-days", type=float, default=3,
                        help="Rolling window size in days (default: 3)")
    parser.add_argument("--summary", action="store_true", help="Print human-readable summary")
    args = parser.parse_args()

    builder = DriftMonitorBuilder(args.signals, args.baseline_days, args.window_days)
    report = builder.generate()

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Drift report written to {args.output}", file=sys.stderr)

    if args.summary:
        print(builder.summary(report))

    if not args.output and not args.summary:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
