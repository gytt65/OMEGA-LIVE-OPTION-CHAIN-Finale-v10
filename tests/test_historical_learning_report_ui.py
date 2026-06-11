import ast
import json
from pathlib import Path
from typing import Any, Dict, Tuple


APP_PATH = Path(__file__).resolve().parents[1] / "opmAI_app.py"


def _load_report_helpers():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {
        "_cached_historical_learning_report_view",
        "_format_historical_training_skip",
        "_historical_learning_completion_status",
    }
    blocks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            blocks.append(ast.get_source_segment(source, node))
    missing = wanted - {ast.parse(block).body[0].name for block in blocks}
    assert not missing, f"Missing helpers in opmAI_app.py: {sorted(missing)}"

    class _FakeStreamlit:
        @staticmethod
        def cache_data(*_args, **_kwargs):
            def _decorator(fn):
                return fn

            return _decorator

    ns = {
        "Any": Any,
        "Dict": Dict,
        "Tuple": Tuple,
        "json": json,
        "st": _FakeStreamlit(),
    }
    exec("\n\n".join(blocks), ns)
    return ns


def test_expired_instruments_skip_is_warning_with_actionable_copy():
    ns = _load_report_helpers()
    report = {
        "rows_raw_candles": 0,
        "rows_processed": 0,
        "rows_labeled": 0,
        "pull_diagnostics": {
            "expired_instruments_permission_denied": True,
            "expired_instruments_error_code": "UDAPI100067",
            "expired_instruments_error": "HTTP 401 read only token",
        },
        "training": {
            "rows_train": 0,
            "rows_test": 0,
            "diagnostics": {
                "training_skipped": True,
                "training_skip_reason": "expired_instruments_permission_denied",
                "label_quality": {"pct_clipped_total": 0.0, "unique_label_count": 0},
            },
        },
        "artifacts": {
            "training_report_path": "omega_data/historical/processed/training_report.json",
        },
    }

    view = ns["_cached_historical_learning_report_view"](json.dumps(report))
    title, reason = ns["_format_historical_training_skip"](view)
    level, message = ns["_historical_learning_completion_status"](report)

    assert view["expired_instruments_permission_denied"] is True
    assert view["expired_instruments_error_code"] == "UDAPI100067"
    assert title == "Training skipped: Upstox permission required"
    assert "read-only token" in reason
    assert level == "warning"
    assert "expired instruments API" in message
