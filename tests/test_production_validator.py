import json
from pathlib import Path

import pandas as pd

from backtester import (
    ProductionStrategyValidator,
    StrategyValidationResult,
    classify_fill_confidence,
    derive_promotion_decision,
)


def _daily_candles(closes, start="2025-12-01", freq="D", opens=None):
    ts = pd.date_range(start, periods=len(closes), freq=freq, tz="UTC")
    opens = opens or [float(c) - 1.0 for c in closes]
    return pd.DataFrame(
        {
            "datetime": ts,
            "open": [float(o) for o in opens],
            "high": [float(c) + 1.0 for c in closes],
            "low": [float(c) - 2.0 for c in closes],
            "close": [float(c) for c in closes],
            "volume": [1000.0 for _ in closes],
            "oi": [2500.0 for _ in closes],
        }
    )


class _AuditAwareProvider:
    def __init__(self, *, audit_close=110.0, audit_closes=None, primary_closes=None, primary_opens=None):
        self.audit_close = audit_close
        self.audit_closes = audit_closes
        self.primary_closes = primary_closes or [110.0, 111.0, 112.0]
        self.primary_opens = primary_opens or [109.0, 110.0, 111.0]

    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        _ = (unit, interval, to_date, from_date)
        if "VIX" in instrument_key:
            return _daily_candles([14.0, 14.2, 14.4])
        return _daily_candles([22000.0, 22025.0, 22050.0])

    def get_expiries_in_range(self, instrument_key, start_date, end_date):
        _ = (instrument_key, start_date, end_date)
        return ["2025-12-04"]

    def get_expired_option_contracts_all_sources(self, instrument_key, expiry_date):
        _ = instrument_key
        row = {
            "strike_price": 22000.0,
            "instrument_type": "CE",
            "expiry_date": expiry_date,
        }
        return {
            "upstox": [
                {
                    "instrument_key": "NSE_FO|UP|22000CE|2025-12-04",
                    **row,
                }
            ],
            "nse_bhavcopy": [
                {
                    "instrument_key": "NSE_BHAV|NIFTY|22000|CE|2025-12-04",
                    **row,
                }
            ],
        }

    def get_expired_option_contracts(self, *, instrument_key, expiry_date, page=None):
        _ = (instrument_key, page)
        return [
            {
                "instrument_key": "NSE_FO|UP|22000CE|2025-12-04",
                "strike_price": 22000.0,
                "instrument_type": "CE",
                "expiry_date": expiry_date,
            }
        ]

    def get_expired_historical_candle_data_for_source(
        self,
        source_name,
        *,
        expired_instrument_key,
        interval,
        to_date,
        from_date,
        normalized_meta=None,
    ):
        _ = (expired_instrument_key, interval, to_date, from_date, normalized_meta)
        if source_name == "upstox":
            return _daily_candles(self.primary_closes, opens=self.primary_opens)
        if source_name == "nse_bhavcopy":
            audit_closes = self.audit_closes or [self.audit_close, self.audit_close, self.audit_close]
            return _daily_candles(audit_closes)
        return None

    def get_source_summary(self):
        return {"upstox": 3, "nse_bhavcopy": 3}

    def get_diagnostics_summary(self):
        return {"active_providers": ["upstox", "nse_bhavcopy"], "source_summary": self.get_source_summary()}


class _WideUniverseProvider:
    def __init__(self):
        self.primary_fetch_keys = []
        self.audit_fetch_keys = []
        self.primary_fetch_intervals = []

    def fetch_historical_candles(self, instrument_key, unit="days", interval="1", to_date=None, from_date=None):
        _ = (unit, interval, to_date, from_date)
        if "VIX" in instrument_key:
            return _daily_candles([14.0, 14.2, 14.4])
        return _daily_candles([22000.0, 22010.0, 22020.0])

    def get_expiries_in_range(self, instrument_key, start_date, end_date):
        _ = (instrument_key, start_date, end_date)
        return ["2025-12-04"]

    def get_expired_option_contracts_all_sources(self, instrument_key, expiry_date):
        _ = instrument_key
        strikes = [21800, 21850, 21900, 21950, 22000, 22050, 22100, 22150, 22200]
        upstox = []
        bhav = []
        for strike in strikes:
            for opt_type in ("CE", "PE"):
                row = {
                    "strike_price": float(strike),
                    "instrument_type": opt_type,
                    "expiry_date": expiry_date,
                }
                upstox.append({"instrument_key": f"NSE_FO|UP|{strike}{opt_type}", **row})
                bhav.append({"instrument_key": f"NSE_BHAV|NIFTY|{strike}|{opt_type}|{expiry_date}", **row})
        return {"upstox": upstox, "nse_bhavcopy": bhav}

    def get_expired_historical_candle_data_for_source(
        self,
        source_name,
        *,
        expired_instrument_key,
        interval,
        to_date,
        from_date,
        normalized_meta=None,
    ):
        _ = (interval, to_date, from_date, normalized_meta)
        if source_name == "upstox":
            self.primary_fetch_keys.append(expired_instrument_key)
            self.primary_fetch_intervals.append(interval)
            if interval == "1minute":
                return pd.DataFrame(
                    {
                        "datetime": pd.to_datetime(
                            [
                                "2025-12-02 09:15:00+00:00",
                                "2025-12-02 09:16:00+00:00",
                                "2025-12-03 09:15:00+00:00",
                                "2025-12-03 09:16:00+00:00",
                            ],
                            utc=True,
                        ),
                        "open": [101.0, 102.0, 99.0, 98.0],
                        "high": [102.0, 103.0, 100.0, 99.0],
                        "low": [100.0, 101.0, 98.0, 97.0],
                        "close": [101.5, 102.5, 99.5, 98.5],
                        "volume": [100, 100, 100, 100],
                        "oi": [1000, 1000, 1000, 1000],
                    }
                )
            return _daily_candles([100.0, 101.0, 102.0])
        if source_name == "nse_bhavcopy":
            self.audit_fetch_keys.append(expired_instrument_key)
            return _daily_candles([100.0, 101.0, 102.0])
        return None

    def get_source_summary(self):
        return {"upstox": len(self.primary_fetch_keys), "nse_bhavcopy": len(self.audit_fetch_keys)}

    def get_diagnostics_summary(self):
        return {"active_providers": ["upstox", "nse_bhavcopy"], "source_summary": self.get_source_summary()}


def test_fill_confidence_tiers_are_explicit():
    assert classify_fill_confidence(has_minute_data=True, has_audit=True, audit_match=True) == "AUDITED_CANDLE"
    assert classify_fill_confidence(has_minute_data=True, has_audit=False, audit_match=False) == "PRIMARY_CANDLE_ONLY"
    assert classify_fill_confidence(has_minute_data=False, has_audit=True, audit_match=True) == "AUDITED_DAILY"


def test_market_tape_prefers_upstox_and_keeps_bhavcopy_as_audit_rail():
    provider = _AuditAwareProvider(audit_close=112.0)
    validator = ProductionStrategyValidator(data_provider=provider)

    rows = validator.build_market_tape(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-12-01",
        end_date="2025-12-03",
        interval="day",
    )

    assert rows
    assert all(row.source == "upstox" for row in rows)
    assert all(row.audit_source == "nse_bhavcopy" for row in rows)
    assert all(not row.quarantined for row in rows)


def test_market_tape_quarantines_rows_when_audit_close_disagrees_materially():
    provider = _AuditAwareProvider(audit_close=150.0)
    validator = ProductionStrategyValidator(data_provider=provider, audit_price_tolerance=5.0)

    rows = validator.build_market_tape(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-12-01",
        end_date="2025-12-03",
        interval="day",
    )

    assert rows
    assert any(row.quarantined for row in rows)
    assert any("audit_close_mismatch" in row.disagreement_flags for row in rows)


def test_promotion_decision_requires_paper_shadow_before_live_candidate():
    result = StrategyValidationResult(
        benchmark_name="theta_benchmark",
        challenger_name="pricing_candidate",
        trade_log=[],
        fill_confidence_summary={"AUDITED_CANDLE": 12},
        benchmark_metrics={"sharpe": 1.8, "total_return_pct": 12.0},
        challenger_metrics={"sharpe": 2.1, "total_return_pct": 16.0},
        same_universe_verified=True,
        candidate_beats_benchmark=True,
        verdict="RESEARCH",
        verdict_blockers=[],
        paper_reconciliation={"completed_trades": 0, "avg_gap_per_lot": None, "tolerance_per_lot": 150.0},
        historical_passed=True,
        live_pilot={"completed_trades": 0, "within_risk_bounds": False},
    )

    decision = derive_promotion_decision(result)

    assert decision.verdict == "PAPER_CANDIDATE"
    assert any("paper" in blocker.lower() for blocker in decision.blockers)


def test_promotion_decision_can_reach_live_candidate_after_paper_reconciliation():
    result = StrategyValidationResult(
        benchmark_name="theta_benchmark",
        challenger_name="pricing_candidate",
        trade_log=[],
        fill_confidence_summary={"AUDITED_CANDLE": 30},
        benchmark_metrics={"sharpe": 1.8, "total_return_pct": 12.0},
        challenger_metrics={"sharpe": 2.1, "total_return_pct": 16.0},
        same_universe_verified=True,
        candidate_beats_benchmark=True,
        verdict="RESEARCH",
        verdict_blockers=[],
        paper_reconciliation={"completed_trades": 35, "avg_gap_per_lot": 90.0, "tolerance_per_lot": 150.0},
        historical_passed=True,
        live_pilot={"completed_trades": 0, "within_risk_bounds": False},
    )

    decision = derive_promotion_decision(result)

    assert decision.verdict == "LIVE_CANDIDATE"
    assert decision.blockers == []


def test_strategy_validation_uses_next_session_entry_not_signal_close():
    provider = _AuditAwareProvider(
        audit_closes=[110.0, 130.0, 90.0],
        primary_closes=[110.0, 130.0, 90.0],
        primary_opens=[50.0, 200.0, 80.0],
    )
    validator = ProductionStrategyValidator(data_provider=provider)

    tape = validator.build_market_tape(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-12-01",
        end_date="2025-12-03",
        interval="day",
    )
    result = validator.evaluate_strategies(tape, challenger_model="bsm")

    assert result.trade_log
    first_trade = result.trade_log[0]
    assert first_trade["signal_date"] == "2025-12-01"
    assert first_trade["entry_date"] == "2025-12-02"
    assert first_trade["signal_close"] == 110.0
    assert first_trade["entry_price"] == 200.0


def test_data_health_reports_disagreement_counts():
    provider = _AuditAwareProvider(audit_close=150.0)
    validator = ProductionStrategyValidator(data_provider=provider, audit_price_tolerance=5.0)

    validator.build_market_tape(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-12-01",
        end_date="2025-12-03",
        interval="day",
    )

    counts = validator.last_data_health.get("disagreement_counts", {})
    assert counts.get("audit_close_mismatch", 0) > 0


def test_market_tape_prefilters_to_near_atm_contracts_before_fetching_candles():
    provider = _WideUniverseProvider()
    validator = ProductionStrategyValidator(data_provider=provider, atm_strike_window=1)

    rows = validator.build_market_tape(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-12-01",
        end_date="2025-12-03",
        interval="day",
    )

    assert rows
    assert len(provider.primary_fetch_keys) == 6
    assert len(provider.audit_fetch_keys) == 6
    assert all(any(s in key for s in ["21950", "22000", "22050"]) for key in provider.primary_fetch_keys)


def test_wide_minute_runs_are_downgraded_to_daily_to_avoid_runaway_fetches():
    provider = _WideUniverseProvider()
    validator = ProductionStrategyValidator(data_provider=provider, minute_replay_max_range_days=21)

    report = validator.run(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-11-01",
        end_date="2025-12-15",
        interval="1minute",
    )

    assert validator.last_data_health.get("requested_interval") == "1minute"
    assert validator.last_data_health.get("effective_interval") == "1minute_batched"
    assert validator.last_data_health.get("interval_downgraded") is True
    assert validator.last_data_health.get("minute_replay_contracts_fetched", 0) >= 1
    assert "1minute" in provider.primary_fetch_intervals
    assert report["strategy_validation"].trade_log


def test_batched_minute_replay_refines_entry_exit_prices_for_shortlisted_trades():
    provider = _WideUniverseProvider()
    validator = ProductionStrategyValidator(data_provider=provider, minute_replay_max_range_days=10)

    report = validator.run(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-12-01",
        end_date="2025-12-03",
        interval="1minute",
    )

    trades = report["strategy_validation"].trade_log
    assert trades
    assert trades[0]["entry_price"] == 101.0
    assert trades[0]["exit_price"] == 99.0


def test_build_validation_artifact_writes_manifest_and_outputs(tmp_path):
    provider = _WideUniverseProvider()
    validator = ProductionStrategyValidator(
        data_provider=provider,
        artifact_root=tmp_path / "omega_data" / "backtests" / "production",
        minute_replay_max_range_days=21,
    )

    run_spec = validator.make_run_spec(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-11-01",
        end_date="2025-12-15",
        requested_interval="1minute",
        capital=500000,
        pricing_models=["bsm"],
        candidate_model="bsm",
        mispricing_threshold=0.03,
        audit_tolerance=2.5,
        atm_strike_window=1,
        paper_inputs={"completed_trades": 0},
        live_inputs={"completed_trades": 0},
    )

    artifact = validator.build_validation_artifact(run_spec)
    artifact_dir = Path(artifact["artifact_dir"])

    assert artifact["manifest"]["status"] == "READY"
    assert artifact["manifest"]["logs"]
    assert (artifact_dir / "manifest.json").exists()
    assert (artifact_dir / "market_tape.parquet").exists()
    assert (artifact_dir / "trade_log.parquet").exists()
    assert (artifact_dir / "pricing_summary.json").exists()
    assert (artifact_dir / "strategy_summary.json").exists()


def test_build_validation_artifact_reuses_existing_ready_artifact(tmp_path):
    provider = _WideUniverseProvider()
    validator = ProductionStrategyValidator(
        data_provider=provider,
        artifact_root=tmp_path / "omega_data" / "backtests" / "production",
        minute_replay_max_range_days=21,
    )

    run_spec = validator.make_run_spec(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-11-01",
        end_date="2025-12-15",
        requested_interval="1minute",
        capital=500000,
        pricing_models=["bsm"],
        candidate_model="bsm",
        mispricing_threshold=0.03,
        audit_tolerance=2.5,
        atm_strike_window=1,
        paper_inputs={"completed_trades": 0},
        live_inputs={"completed_trades": 0},
    )

    first = validator.build_validation_artifact(run_spec)
    provider.primary_fetch_keys.clear()
    provider.primary_fetch_intervals.clear()

    second = validator.build_validation_artifact(run_spec)

    assert second["manifest"]["cache_hit"] is True
    assert provider.primary_fetch_keys == []
    assert first["artifact_dir"] == second["artifact_dir"]


def test_score_validation_artifact_round_trips_saved_outputs(tmp_path):
    provider = _WideUniverseProvider()
    validator = ProductionStrategyValidator(
        data_provider=provider,
        artifact_root=tmp_path / "omega_data" / "backtests" / "production",
        minute_replay_max_range_days=21,
    )

    run_spec = validator.make_run_spec(
        instrument_key="NSE_INDEX|Nifty 50",
        start_date="2025-11-01",
        end_date="2025-12-15",
        requested_interval="1minute",
        capital=500000,
        pricing_models=["bsm"],
        candidate_model="bsm",
        mispricing_threshold=0.03,
        audit_tolerance=2.5,
        atm_strike_window=1,
        paper_inputs={"completed_trades": 0},
        live_inputs={"completed_trades": 0},
    )

    artifact = validator.build_validation_artifact(run_spec)
    scored = validator.score_validation_artifact(artifact["artifact_dir"])

    assert scored["artifact"]["status"] == "READY"
    assert scored["artifact"]["logs"]
    assert scored["strategy_validation"]["trade_log"]
    assert scored["pricing_validation"]["metrics_by_model"]
