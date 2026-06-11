"""
OMEGA 2.0 Shadow Evaluation
=============================
Forward-collection and disagreement logging between OMEGA 1.0 and 2.0.

NOT a performance proof — framed honestly as forward-collection.
Outcomes are enriched after the fact when available.
Append-only JSONL for auditability.

v2.1.0: Schema-versioned entries, versioned log path, correction-unit normalization.
"""

import os
import json
import time
from typing import Dict, Optional, Any, List

from omega2_ml_features import (
    OMEGA2_RESULTS_VERSION,
    SCHEMA_VERSION,
    extract_omega_correction_units,
)


class Omega2ShadowEval:
    """Logs OMEGA 1.0 vs 2.0 predictions side-by-side for forward evaluation."""

    def __init__(self, log_path: str = "omega_data/omega2_shadow_log_v2.1.1.jsonl"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def record(
        self,
        prediction_id: str,
        omega1_output: Any,
        omega2_advisory: Dict[str, Any],
        market_data_snapshot: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log both predictions side-by-side with correction-unit normalization.

        All corrections are stored in BOTH decimal and percent forms to prevent
        unit confusion in downstream analysis.
        """
        # Normalize OMEGA 1.0 correction to both units
        o1_decimal, o1_pct, _ = extract_omega_correction_units(omega1_output)
        o1_decimal = float(o1_decimal or 0.0)
        o1_pct = float(o1_pct or 0.0)

        # OMEGA 2.0 correction (already in both units from inference)
        o2_decimal = float(omega2_advisory.get("omega2_correction_decimal", 0) or 0)
        o2_pct = float(omega2_advisory.get("omega2_correction_pct", 0) or 0)

        entry = {
            "prediction_id": prediction_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "schema_version": SCHEMA_VERSION,
            "results_version": OMEGA2_RESULTS_VERSION,
            "omega1": _safe_serialize(omega1_output),
            "omega1_correction_decimal": o1_decimal,
            "omega1_correction_pct": o1_pct,
            "omega2": _safe_serialize(omega2_advisory),
            "omega2_correction_decimal": o2_decimal,
            "omega2_correction_pct": o2_pct,
            "market_snapshot": _safe_serialize(market_data_snapshot) if market_data_snapshot else None,
            "outcome": None,
        }

        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def record_outcome(
        self,
        prediction_id: str,
        actual_return: float,
        actual_price: Optional[float] = None,
    ) -> bool:
        """
        Enrich an existing log entry with outcome data.
        Returns True if the entry was found and updated.
        """
        if not os.path.exists(self.log_path):
            return False

        lines: List[str] = []
        found = False

        with open(self.log_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if entry.get("prediction_id") == prediction_id and entry.get("outcome") is None:
                    entry["outcome"] = {
                        "actual_return": actual_return,
                        "actual_price": actual_price,
                        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    found = True
                lines.append(json.dumps(entry))

        if found:
            with open(self.log_path, "w") as f:
                f.write("\n".join(lines) + "\n")

        return found

    def summary(self) -> Dict[str, Any]:
        """
        Produce summary statistics from the shadow log.
        Only processes entries matching the current results/log version.
        Honest about what data is available (may have 0 outcomes).
        MAE computed from decimal corrections vs actual_return (both decimal).
        """
        if not os.path.exists(self.log_path):
            return {
                "total_logged": 0,
                "with_outcomes": 0,
                "agreement_rate": None,
                "disagreement_cases": 0,
                "schema_version": SCHEMA_VERSION,
                "results_version": OMEGA2_RESULTS_VERSION,
            }

        all_entries = self._load_all()

        # Filter to current results version only — ignore stale semantics
        entries = [e for e in all_entries if e.get("results_version") == OMEGA2_RESULTS_VERSION]
        total = len(entries)
        skipped = len(all_entries) - total

        with_outcomes = [e for e in entries if e.get("outcome") is not None]
        n_outcomes = len(with_outcomes)

        # Agreement: do v1 and v2 signals agree?
        agree = 0
        disagree = 0
        for e in entries:
            o1 = e.get("omega1", {})
            o2 = e.get("omega2", {})
            sig1 = str(o1.get("signal", o1.get("omega_signal", "HOLD"))).upper()
            sig2 = str(o2.get("omega2_signal", "HOLD")).upper()
            if sig1 == sig2:
                agree += 1
            else:
                disagree += 1

        agreement_rate = agree / total if total > 0 else None

        result: Dict[str, Any] = {
            "total_logged": total,
            "skipped_other_schema": skipped,
            "with_outcomes": n_outcomes,
            "agreement_rate": agreement_rate,
            "disagreement_cases": disagree,
            "schema_version": SCHEMA_VERSION,
            "results_version": OMEGA2_RESULTS_VERSION,
        }

        # If outcomes available (≥5), compute directional accuracy and MAE
        if n_outcomes >= 5:
            o1_hits = 0
            o2_hits = 0
            o1_errors: List[float] = []
            o2_errors: List[float] = []
            non_hold_1 = 0
            non_hold_2 = 0

            for e in with_outcomes:
                ret = float(e["outcome"]["actual_return"])

                # Direction accuracy
                o1 = e.get("omega1", {})
                o2 = e.get("omega2", {})
                sig1 = str(o1.get("signal", o1.get("omega_signal", "HOLD"))).upper()
                sig2 = str(o2.get("omega2_signal", "HOLD")).upper()

                if sig1 != "HOLD":
                    non_hold_1 += 1
                    correct1 = ("BUY" in sig1 and ret > 0) or ("SELL" in sig1 and ret < 0)
                    o1_hits += int(correct1)

                if sig2 != "HOLD":
                    non_hold_2 += 1
                    correct2 = ("BUY" in sig2 and ret > 0) or ("SELL" in sig2 and ret < 0)
                    o2_hits += int(correct2)

                # MAE: decimal correction vs decimal actual_return
                corr1_decimal = float(e.get("omega1_correction_decimal", 0) or 0)
                corr2_decimal = float(e.get("omega2_correction_decimal", 0) or 0)
                o1_errors.append(abs(corr1_decimal - ret))
                o2_errors.append(abs(corr2_decimal - ret))

            result["omega1_direction_hit"] = o1_hits / non_hold_1 if non_hold_1 > 0 else None
            result["omega2_direction_hit"] = o2_hits / non_hold_2 if non_hold_2 > 0 else None
            result["omega1_mae_decimal"] = float(sum(o1_errors) / len(o1_errors)) if o1_errors else None
            result["omega2_mae_decimal"] = float(sum(o2_errors) / len(o2_errors)) if o2_errors else None
        else:
            result["omega1_direction_hit"] = None
            result["omega2_direction_hit"] = None
            result["omega1_mae_decimal"] = None
            result["omega2_mae_decimal"] = None

        return result

    def _load_all(self) -> List[Dict[str, Any]]:
        """Load all entries from the JSONL log."""
        entries: List[Dict[str, Any]] = []
        if not os.path.exists(self.log_path):
            return entries
        with open(self.log_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return entries

def _safe_serialize(obj: Any) -> Any:
    """Convert an object to JSON-safe dict, handling custom objects."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: _safe_val(v) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        return {k: _safe_val(v) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return _safe_val(obj)


def _safe_val(v: Any) -> Any:
    """Convert a value to JSON-safe type."""
    if v is None:
        return None
    if isinstance(v, (int, float, str, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_safe_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _safe_val(val) for k, val in v.items()}
    return str(v)
