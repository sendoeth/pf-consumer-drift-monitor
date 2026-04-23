# pf-consumer-drift-monitor

Canonical Consumer Drift Monitor — detects when a live consumer's realized signal quality is degrading relative to its own adoption baseline.

## What it does

Ingests resolved signals, splits them into an **adoption baseline** (first N days) and a **monitoring window** (everything after), then runs sequential detection to answer: **is quality getting worse?**

- **Rolling windows** of accuracy, Brier, and karma across the full signal timeline
- **Adoption-baseline comparison** — current metrics vs the consumer's own starting point
- **CUSUM control charts** — cumulative sum detection for gradual drift
- **SPRT sequential test** — log-likelihood ratio test for statistically significant degradation
- **Regime-conditional breakdown** — per-regime accuracy with drift status (NOMINAL/DEGRADING/IMPROVING)
- **Alert severity** (NONE/LOW/MEDIUM/HIGH/CRITICAL) with concrete remediation guidance
- **SHA-256 hash chain** for auditability

## One-command rerun

```bash
python3 monitor_drift.py \
  --signals ../pf-consumer-backtest/resolved_signals.json \
  --baseline-days 7 \
  --window-days 3 \
  -o drift_report.json \
  --summary
```

## Verify

```bash
python3 verify_drift.py drift_report.json \
  --signals ../pf-consumer-backtest/resolved_signals.json
```

## Test

```bash
python3 -m pytest tests/ -v
```

## Current drift report (2026-04-23)

| Metric | Baseline (7d) | Current | Delta |
|--------|--------------|---------|-------|
| Accuracy | 0.4588 | 0.5488 | +0.0900 |
| Brier | 0.2536 | 0.2462 | -0.0074 |
| Karma | -0.0417 | 0.0542 | +0.0959 |

**Alert: LOW — all 3 metrics IMPROVING post-calibration.**

### CUSUM verdicts

| Metric | Verdict | Direction | Value | Threshold |
|--------|---------|-----------|-------|-----------|
| Accuracy | DRIFT_DETECTED | IMPROVING | 38.163 | 2.492 |
| Brier | DRIFT_DETECTED | IMPROVING | 0.478 | 0.243 |
| Karma | DRIFT_DETECTED | IMPROVING | 41.015 | 2.634 |

### SPRT verdicts

| Metric | Verdict | Decision | LLR |
|--------|---------|----------|-----|
| Accuracy | NO_DRIFT | ACCEPT_H0 | -4069.88 |
| Brier | NO_DRIFT | ACCEPT_H0 | -3902.55 |
| Karma | NO_DRIFT | ACCEPT_H0 | -4078.95 |

CUSUM detects distribution shift (post-calibration improvement), SPRT confirms no degradation.

### Regime conditional

| Regime | Signals | Accuracy | vs Baseline | Status |
|--------|---------|----------|-------------|--------|
| SYSTEMIC | 5,980 | 0.5488 | +0.0900 | IMPROVING |

## Source artifacts

- [resolved_signals.json](https://github.com/sendoeth/pf-consumer-backtest/blob/main/resolved_signals.json) — 8,676 signals, March 19 - April 11 2026

## File inventory

| File | Description |
|------|-------------|
| `drift_monitor_schema.json` | JSON Schema (draft 2020-12) field contract, 16 $defs |
| `monitor_drift.py` | Zero-dependency drift monitor generator |
| `verify_drift.py` | Zero-trust verifier (222 checks, 21 categories) |
| `tests/test_drift.py` | 131 tests across 24 test classes |
| `examples/drift_report.json` | Dated drift report from real signals |

## Zero dependencies

All files use Python 3 stdlib only. No pip install required.
