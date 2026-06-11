from types import SimpleNamespace

import numpy as np
import pandas as pd

import backtest_learning as bl


def _snapshot(day: int, *, spot: float = 22000.0) -> SimpleNamespace:
    date = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=day)
    expiry = date + pd.Timedelta(days=7)
    ce = {21900.0: 120.0, 22000.0: 100.0, 22100.0: 82.0}
    pe = {21900.0: 78.0, 22000.0: 96.0, 22100.0: 115.0}
    return SimpleNamespace(
        day=day,
        spot=spot,
        india_vix=14.5,
        option_prices_ce=ce,
        option_prices_pe=pe,
        bid_prices_ce={k: v * 0.995 for k, v in ce.items()},
        ask_prices_ce={k: v * 1.005 for k, v in ce.items()},
        bid_prices_pe={k: v * 0.995 for k, v in pe.items()},
        ask_prices_pe={k: v * 1.005 for k, v in pe.items()},
        fii_net=0.0,
        dii_net=0.0,
        pcr_oi=1.0,
        returns_30d=np.zeros(30),
        date=date,
        expiry_date=expiry,
    )


def _pool_row(
    *,
    run_id: str = "run-1",
    ts: str = "2026-01-01T00:00:00Z",
    strike: float = 22000.0,
    option_type: str = "CE",
    is_synthetic: bool = False,
) -> dict:
    close = 100.0
    fair = 95.0
    return {
        "run_id": run_id,
        "run_ts": "2026-01-01T00:00:00Z",
        "source_mode": "Synthetic Simulation (Heston Model)" if is_synthetic else "Real Market Data (Upstox/Angel)",
        "is_synthetic": is_synthetic,
        "model_version": "omega-test",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "timestamp": ts,
        "expiry_date": "2026-01-08",
        "strike_price": strike,
        "option_type": option_type,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 0.0,
        "open_interest": 0.0,
        "underlying_spot_price": 22050.0,
        "spot": 22050.0,
        "rv_20": 0.15,
        "model_fair_value": fair,
        "residual_label": (close - fair) / fair,
        "spread_pct": 0.01,
        "run_omega_sharpe": 1.2,
        "run_omega_win_rate": 56.0,
        "run_omega_max_drawdown_pct": 12.0,
    }


def test_extract_learning_rows_from_backtest_payload(monkeypatch):
    def _stub_get_omega_pricer(_payload):
        def _price(**kwargs):
            return float(kwargs["market_price"]) * 0.95

        return _price, "omega-test", None

    monkeypatch.setattr(bl, "_get_omega_pricer", _stub_get_omega_pricer)

    payload = {
        "run_id": "run-xyz",
        "run_ts": "2026-01-01T10:00:00Z",
        "instrument_key": "NSE_INDEX|Nifty 50",
        "snapshots": [_snapshot(0), _snapshot(1)],
        "all_results": {
            "omega": {
                "metrics": {"sharpe": 1.8, "win_rate": 61.0, "max_drawdown_pct": 9.5}
            }
        },
    }

    out = bl.extract_learning_rows(payload, source_mode="Real Market Data (Upstox/Angel)")

    assert len(out) > 0
    assert (out["run_id"] == "run-xyz").all()
    assert (out["is_synthetic"] == False).all()  # noqa: E712
    assert set(out["option_type"].unique()).issubset({"CE", "PE"})
    assert np.isfinite(out["residual_label"]).all()
    assert np.isfinite(out["model_fair_value"]).all()


def test_append_learning_pool_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame(
        [
            _pool_row(run_id="run-1", option_type="CE"),
            _pool_row(run_id="run-1", option_type="CE"),  # duplicate dedup key
        ]
    )

    first = bl.append_learning_pool(df)
    second = bl.append_learning_pool(df)

    assert first["ok"] is True
    assert first["rows_total"] == 1
    assert second["rows_added"] == 0
    assert second["rows_total"] == 1

    runs_path = tmp_path / "omega_data" / "backtest" / "runs.jsonl"
    lines = runs_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_get_pool_health_counts_real_vs_synthetic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame(
        [
            _pool_row(run_id="run-real", option_type="CE", is_synthetic=False),
            _pool_row(run_id="run-synth", option_type="PE", is_synthetic=True),
        ]
    )
    bl.append_learning_pool(df)

    health = bl.get_pool_health()

    assert health["rows_total"] == 2
    assert health["rows_real"] == 1
    assert health["rows_synthetic"] == 1


def test_train_omega_from_pool_rolls_back_when_gate_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = pd.DataFrame(
        [
            _pool_row(run_id="run-real", ts="2026-01-01T00:00:00Z", option_type="CE", is_synthetic=False),
            _pool_row(run_id="run-synth", ts="2026-01-02T00:00:00Z", option_type="PE", is_synthetic=True),
        ]
    )
    bl.append_learning_pool(df)

    omega_root = tmp_path / "omega_data"
    model_path = omega_root / "pricing_model.joblib"
    backup_path = omega_root / "models" / "backups" / "pricing_model_20260101T000000Z.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text("current-model", encoding="utf-8")
    backup_path.write_text("backup-model", encoding="utf-8")

    def _fake_train(labeled_df, _config):
        # Candidate worsens materially versus baseline -> gate should fail.
        assert len(labeled_df) >= 1
        return {
            "trained": True,
            "rows_train": 5,
            "rows_test": 2,
            "mae_test": 0.22,
            "baseline_metrics": {"mae": 0.10, "direction_hit_rate": 0.62},
            "candidate_metrics": {"mae": 0.22, "direction_hit_rate": 0.58},
            "rolled_back": False,
            "backup_model_path": str(backup_path),
            "model_path": str(model_path),
        }

    monkeypatch.setattr(bl, "_train_with_historical_learning", _fake_train)

    report = bl.train_omega_from_pool(
        {
            "output_root": "omega_data",
            "model_path": "omega_data/pricing_model.joblib",
            "allow_synthetic": False,   # real-only default policy
            "include_historical": False,
            "min_rows": 1,
            "walk_forward_splits": 2,
            "mae_tolerance_pct": 2.0,
        }
    )

    assert report["trained"] is True
    assert report["rows_train_input"] == 1
    assert report["balanced_gate"]["promoted"] is False
    assert report["training"]["rolled_back"] is True
    assert model_path.read_text(encoding="utf-8") == "backup-model"
