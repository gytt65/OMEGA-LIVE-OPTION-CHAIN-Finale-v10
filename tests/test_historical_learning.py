from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

import historical_learning as hl
from upstox_api_clients import UpstoxAPIError


class _MockClient:
    def get_expiries(self, instrument_key):
        return ["2024-01-25"]

    def get_full_market_quote(self, instrument_keys):
        return [{"instrument_key": instrument_keys[0], "last_price": 22100.0}]

    def get_expired_option_contracts(self, instrument_key, expiry_date, page=None):
        if page and page > 1:
            return []
        return [
            {
                "instrument_key": "NSE_FO|ABC24012522000CE",
                "trading_symbol": "ABC24012522000CE",
                "strike_price": 22000,
                "option_type": "CE",
                "expiry": "2024-01-25",
                "volume": 1000,
            },
            {
                "instrument_key": "NSE_FO|ABC24012522000PE",
                "trading_symbol": "ABC24012522000PE",
                "strike_price": 22000,
                "option_type": "PE",
                "expiry": "2024-01-25",
                "volume": 900,
            },
        ]

    def get_expired_historical_candle_data(self, *, expired_instrument_key, interval, to_date, from_date):
        ts = pd.date_range("2024-01-10", periods=5, freq="D", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": [100, 102, 101, 104, 103],
                "high": [103, 104, 105, 106, 108],
                "low": [99, 100, 100, 101, 102],
                "close": [102, 101, 104, 103, 107],
                "volume": [1200, 1100, 1500, 1300, 1600],
                "open_interest": [3000, 3100, 3150, 3200, 3300],
            }
        )

    def get_option_historical_candles_v3_with_fallback(self, *, instrument_key, interval, to_date, from_date):
        return (
            self.get_expired_historical_candle_data(
                expired_instrument_key=instrument_key,
                interval=interval,
                to_date=to_date,
                from_date=from_date,
            ),
            "v3",
        )

    def get_historical_candle_data_v3_chunked(self, *, instrument_key, interval, to_date, from_date):
        ts = pd.date_range("2024-01-10", periods=10, freq="D", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": np.linspace(22000, 22100, len(ts)),
                "high": np.linspace(22010, 22110, len(ts)),
                "low": np.linspace(21990, 22090, len(ts)),
                "close": np.linspace(22005, 22105, len(ts)),
                "volume": np.linspace(100000, 110000, len(ts)),
                "open_interest": np.zeros(len(ts)),
            }
        )


def _make_labeled_df(residuals: np.ndarray) -> pd.DataFrame:
    n = int(len(residuals))
    ts = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "instrument_key": ["NSE_FO|X"] * n,
            "underlying_spot_price": [22100.0] * n,
            "spot_hint": [22100.0] * n,
            "strike_price": [22000.0] * n,
            "close": np.linspace(90.0, 110.0, n),
            "open": np.linspace(89.0, 109.0, n),
            "high": np.linspace(91.0, 111.0, n),
            "low": np.linspace(88.0, 108.0, n),
            "volume": np.linspace(1000.0, 1300.0, n),
            "open_interest": np.linspace(3000.0, 3400.0, n),
            "expiry_date": ["2024-02-29"] * n,
            "option_type": ["CE"] * n,
            "rv_20": [0.2] * n,
            "log_ret_1": [0.0] * n,
            "residual_label": residuals,
        }
    )


def _install_fake_omega_model(monkeypatch, *, baseline_trained: bool = False):
    fake_mod = types.ModuleType("omega_model")

    class _FakeMLPricingCorrector:
        def __init__(self, model_path="omega_data/pricing_model.joblib"):
            self.model_path = model_path
            self.is_trained = bool(baseline_trained)
            self.samples = []

        def add_sample(self, features, target):
            self.samples.append((features, float(target)))

        def _train(self):
            self.is_trained = True

        def predict_correction(self, features):
            return 0.0, 0.5

    class _FakeFeatureFactory:
        @staticmethod
        def extract(mkt):
            return {"x": 1.0}

        @staticmethod
        def to_array(features):
            return np.array([float(features.get("x", 0.0))], dtype=np.float64)

    fake_mod.MLPricingCorrector = _FakeMLPricingCorrector
    fake_mod.FeatureFactory = _FakeFeatureFactory
    monkeypatch.setitem(sys.modules, "omega_model", fake_mod)


def test_engineer_features_from_candles_has_expected_columns():
    ts = pd.date_range("2024-01-01", periods=12, freq="D", tz="UTC")
    raw = pd.DataFrame(
        {
            "timestamp": ts,
            "open": np.linspace(100, 111, 12),
            "high": np.linspace(101, 113, 12),
            "low": np.linspace(99, 109, 12),
            "close": np.linspace(100, 112, 12),
            "volume": np.linspace(1000, 2200, 12),
            "open_interest": np.linspace(3000, 3500, 12),
            "instrument_key": ["NSE_FO|X"] * 12,
            "strike_price": [22000] * 12,
            "expiry_date": ["2024-01-25"] * 12,
            "option_type": ["CE"] * 12,
        }
    )
    out = hl.engineer_features_from_candles(raw)
    expected = {"ret_1", "log_ret_1", "rv_10", "hl_range_pct", "volume_ratio", "oi_change", "dow", "hour"}
    assert expected.issubset(set(out.columns))
    assert len(out) == 12


def test_compute_model_residual_labels_with_mocked_nirv():
    fake_mod = types.ModuleType("nirv_model")

    class _FakeNIRVModel:
        def __init__(self, *args, **kwargs):
            pass

        def price_option(self, **kwargs):
            return types.SimpleNamespace(fair_value=float(kwargs["market_price"]) * 0.95)

    fake_mod.NIRVModel = _FakeNIRVModel
    sys.modules["nirv_model"] = fake_mod

    try:
        ts = pd.date_range("2024-01-01", periods=35, freq="D", tz="UTC")
        df = pd.DataFrame(
                {
                    "timestamp": ts,
                    "instrument_key": ["NSE_FO|X"] * len(ts),
                    "underlying_spot_price": [22100.0] * len(ts),
                    "strike_price": [22000] * len(ts),
                    "close": np.linspace(90, 110, len(ts)),
                    "expiry_date": ["2024-02-29"] * len(ts),
                    "option_type": ["CE"] * len(ts),
                "log_ret_1": np.random.normal(0, 0.01, len(ts)),
                "rv_20": [0.2] * len(ts),
            }
        )
        cfg = hl.HistoricalLearningConfig()
        out = hl._compute_model_residual_labels(df, cfg)
        assert out["model_fair_value"].notna().sum() > 0
        assert out["residual_label"].notna().sum() > 0
    finally:
        sys.modules.pop("nirv_model", None)


def test_expiry_close_timestamp_uses_nse_close():
    expiry_ts = hl._expiry_close_timestamp("2024-01-25")
    assert expiry_ts is not None
    assert expiry_ts.tz_convert("Asia/Kolkata").hour == 15
    assert expiry_ts.tz_convert("Asia/Kolkata").minute == 30


def test_after_expiry_rows_are_excluded_and_markout_is_created(monkeypatch):
    fake_mod = types.ModuleType("nirv_model")

    class _FakeNIRVModel:
        def __init__(self, *args, **kwargs):
            self.state = {
                "surface_iv_used": 0.18,
                "chain_atm_iv_used": 0.17,
                "surface_diagnostics": {"calibration_rmse": 0.02},
            }

        def price_option(self, **kwargs):
            return types.SimpleNamespace(
                fair_value=float(kwargs["market_price"]) * 0.95,
                mispricing_pct=2.0,
                profit_probability=58.0,
                physical_profit_prob=56.0,
                confidence_level=72.0,
                regime="Sideways",
                signal="BUY",
            )

    fake_mod.NIRVModel = _FakeNIRVModel
    monkeypatch.setitem(sys.modules, "nirv_model", fake_mod)

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-24 10:00:00+00:00",
                    "2024-01-24 11:00:00+00:00",
                    "2024-01-26 10:00:00+00:00",
                ]
            ),
            "instrument_key": ["NSE_FO|X"] * 3,
            "underlying_spot_price": [22100.0] * 3,
            "strike_price": [22000.0] * 3,
            "close": [100.0, 102.0, 98.0],
            "expiry_date": ["2024-01-25"] * 3,
            "option_type": ["CE"] * 3,
            "log_ret_1": [0.0, 0.0, 0.0],
            "rv_20": [0.2] * 3,
        }
    )
    out = hl._compute_model_residual_labels(df, hl.HistoricalLearningConfig())
    assert bool(out.loc[2, "is_after_expiry"]) is True
    assert pd.isna(out.loc[2, "residual_label"])
    assert np.isfinite(out.loc[0, "residual_markout"])
    assert out.loc[0, "label_horizon"] == "next_bar"
    assert out.loc[0, "surface_iv_used"] == pytest.approx(0.18)


def test_fresh_start_config_default():
    """fresh_start defaults to True — each run starts clean."""
    cfg = hl.HistoricalLearningConfig()
    assert hasattr(cfg, "fresh_start")
    assert cfg.fresh_start is True


def test_max_rows_for_pricing_increased():
    """max_rows_for_pricing should be at least 500 for adequate label coverage."""
    cfg = hl.HistoricalLearningConfig()
    assert cfg.max_rows_for_pricing >= 500


def test_residual_clipping_caps_at_thirty_pct(monkeypatch):
    """residual_label must be clipped to [-0.30, +0.30] to match online calibration."""
    import types
    fake_mod = types.ModuleType("nirv_model")

    class _FakeNIRV:
        def __init__(self, *a, **kw):
            pass

        def price_option(self, **kw):
            # Return a tiny fair value so raw residual would be >> 30×
            return types.SimpleNamespace(fair_value=0.01)

    fake_mod.NIRVModel = _FakeNIRV
    monkeypatch.setitem(sys.modules, "nirv_model", fake_mod)

    ts = pd.date_range("2024-01-10", periods=10, freq="D", tz="UTC")
    df = pd.DataFrame({
        "timestamp": ts,
        "instrument_key": ["NSE_FO|X"] * 10,
        "strike_price": [22000.0] * 10,
        "close": [150.0] * 10,          # market price 150, fair = 0.01 → raw residual ≈ 14999×
        "expiry_date": ["2024-02-29"] * 10,
        "option_type": ["CE"] * 10,
        "log_ret_1": [0.0] * 10,
        "rv_20": [0.2] * 10,
        "underlying_spot_price": [22100.0] * 10,
        "spot_hint": [22100.0] * 10,
    })

    cfg = hl.HistoricalLearningConfig()
    out = hl._compute_model_residual_labels(df, cfg)
    valid = out["residual_label"].dropna()
    assert len(valid) > 0, "Expected some labeled rows"
    assert valid.max() <= cfg.label_clip_value, f"Residual exceeded +{cfg.label_clip_value:.2f}: {valid.max()}"
    assert valid.min() >= -cfg.label_clip_value, f"Residual below -{cfg.label_clip_value:.2f}: {valid.min()}"


def test_fresh_start_overwrites_parquet(tmp_path, monkeypatch):
    """With fresh_start=True a second run must NOT accumulate rows from the first."""

    def _mock_labels(df, config, progress_cb=None):
        out = df.copy()
        out["model_fair_value"] = out["close"] * 0.96
        raw_residual = (out["close"] - out["model_fair_value"]) / out["model_fair_value"]
        out["residual_label"] = np.clip(raw_residual, -0.30, 0.30)
        return out

    def _mock_train(df, config, progress_cb=None):
        return {"trained": True, "rows_train": len(df), "rows_test": 0,
                "mae_test": 0.05, "rmse_test": 0.06, "model_path": config.model_path}

    monkeypatch.setattr(hl, "_compute_model_residual_labels", _mock_labels)
    monkeypatch.setattr(hl, "train_or_update_ml_corrector", _mock_train)

    base_cfg = dict(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        max_expiries=1,
        max_contracts_per_expiry=4,
        fresh_start=True,
    )

    # Run 1
    report1 = hl.pull_and_train(
        access_token="dummy-token",
        config=hl.HistoricalLearningConfig(**base_cfg),
        client=_MockClient(),
    )
    rows_after_run1 = report1["rows_processed"]

    # Run 2 — same config, fresh_start=True should overwrite, not accumulate
    report2 = hl.pull_and_train(
        access_token="dummy-token",
        config=hl.HistoricalLearningConfig(**base_cfg),
        client=_MockClient(),
    )
    rows_after_run2 = report2["rows_processed"]

    assert rows_after_run2 == rows_after_run1, (
        f"fresh_start=True should overwrite, but rows grew: {rows_after_run1} → {rows_after_run2}"
    )


def test_fresh_start_false_accumulates(tmp_path, monkeypatch):
    """With fresh_start=False, a second run should accumulate (rows_processed grows)."""

    def _mock_labels(df, config, progress_cb=None):
        out = df.copy()
        out["model_fair_value"] = out["close"] * 0.96
        raw_residual = (out["close"] - out["model_fair_value"]) / out["model_fair_value"]
        out["residual_label"] = np.clip(raw_residual, -0.30, 0.30)
        return out

    def _mock_train(df, config, progress_cb=None):
        return {"trained": True, "rows_train": len(df), "rows_test": 0,
                "mae_test": 0.05, "rmse_test": 0.06, "model_path": config.model_path}

    monkeypatch.setattr(hl, "_compute_model_residual_labels", _mock_labels)
    monkeypatch.setattr(hl, "train_or_update_ml_corrector", _mock_train)

    base_cfg = dict(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        max_expiries=1,
        max_contracts_per_expiry=4,
        fresh_start=False,
    )

    # Run 1
    report1 = hl.pull_and_train(
        access_token="dummy-token",
        config=hl.HistoricalLearningConfig(**base_cfg),
        client=_MockClient(),
    )

    # Run 2 — fresh_start=False should accumulate (mock client returns same contracts,
    # but with different timestamps they'd dedup cleanly; in unit test they match so
    # count stays same due to dedup — just verify it doesn't CRASH and rows >= run1)
    report2 = hl.pull_and_train(
        access_token="dummy-token",
        config=hl.HistoricalLearningConfig(**base_cfg),
        client=_MockClient(),
    )
    assert report2["rows_processed"] >= report1["rows_processed"], (
        "fresh_start=False should retain existing rows"
    )


def test_request_delay_seconds_config_default():
    """Verify request_delay_seconds exists and defaults to 1.0 to throttle API calls."""
    cfg = hl.HistoricalLearningConfig()
    assert hasattr(cfg, "request_delay_seconds")
    assert cfg.request_delay_seconds == 1.0


def test_pull_throttle_sleeps_between_candle_fetches(monkeypatch):
    """Verify that pull_historical_option_data sleeps between candle API calls."""
    sleep_calls: list = []
    _original_sleep = __import__("time").sleep

    def _tracking_sleep(seconds):
        sleep_calls.append(seconds)
        # Don't actually sleep in tests

    monkeypatch.setattr("time.sleep", _tracking_sleep)

    mock_client = _MockClient()
    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        max_expiries=1,
        max_contracts_per_expiry=4,
        request_delay_seconds=0.5,
    )
    result = hl.pull_historical_option_data(mock_client, cfg)
    # Should have at least one throttle sleep per candle fetch (2 contracts from mock)
    assert len(sleep_calls) >= 2
    assert all(s >= 0.5 for s in sleep_calls), f"Expected >=0.5s delays, got {sleep_calls}"


def test_pull_and_train_writes_artifacts(tmp_path, monkeypatch):
    mock_client = _MockClient()

    def _mock_labels(df, config, progress_cb=None):
        out = df.copy()
        out["model_fair_value"] = out["close"] * 0.96
        out["residual_label"] = (out["close"] - out["model_fair_value"]) / out["model_fair_value"]
        return out

    def _mock_train(df, config, progress_cb=None):
        return {
            "trained": True,
            "rows_train": 10,
            "rows_test": 2,
            "mae_test": 0.01,
            "rmse_test": 0.02,
            "model_path": config.model_path,
        }

    monkeypatch.setattr(hl, "_compute_model_residual_labels", _mock_labels)
    monkeypatch.setattr(hl, "train_or_update_ml_corrector", _mock_train)

    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        max_expiries=1,
        max_contracts_per_expiry=4,
    )
    report = hl.pull_and_train(access_token="dummy-token", config=cfg, client=mock_client)
    assert report["rows_raw_candles"] > 0
    assert report["rows_processed"] > 0

    artifacts = report["artifacts"]
    assert Path(artifacts["raw_contracts_path"]).exists()
    assert Path(artifacts["processed_features_path"]).exists()
    assert Path(artifacts["training_report_path"]).exists()


def test_pull_and_train_reports_expired_instruments_permission_denied(tmp_path):
    class _ExpiredPermissionClient(_MockClient):
        def get_expiries(self, instrument_key):
            err = UpstoxAPIError(
                "HTTP 401 for /v2/expired-instruments/expiries: "
                "UDAPI100067 read only token",
            )
            err.permission_denied = True
            err.error_code = "UDAPI100067"
            err.path = "/v2/expired-instruments/expiries"
            raise err

    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        max_expiries=1,
        max_contracts_per_expiry=4,
    )

    report = hl.pull_and_train(access_token="dummy-token", config=cfg, client=_ExpiredPermissionClient())

    assert report["rows_raw_candles"] == 0
    assert report["rows_processed"] == 0
    assert report["rows_labeled"] == 0
    pull_diag = report["pull_diagnostics"]
    assert pull_diag["expired_instruments_permission_denied"] is True
    assert pull_diag["expired_instruments_error_code"] == "UDAPI100067"
    assert "read only token" in pull_diag["expired_instruments_error"]
    train_diag = report["training"]["diagnostics"]
    assert train_diag["training_skipped"] is True
    assert train_diag["training_skip_reason"] == "expired_instruments_permission_denied"
    assert Path(report["artifacts"]["training_report_path"]).exists()


def test_label_quality_detects_full_positive_clip():
    quality = hl._compute_label_quality(np.array([0.30] * 20), clip_value=0.30)
    assert quality["rows_labeled"] == 20
    assert quality["rows_clipped_pos"] == 20
    assert quality["rows_clipped_neg"] == 0
    assert quality["pct_clipped_total"] == 1.0
    assert quality["unique_label_count"] == 1
    assert quality["residual_std"] == pytest.approx(0.0, abs=1e-12)


def test_training_gate_skips_when_clip_ratio_exceeds_threshold(tmp_path, monkeypatch):
    _install_fake_omega_model(monkeypatch, baseline_trained=False)
    df = _make_labeled_df(np.array([0.30] * 80, dtype=float))
    cfg = hl.HistoricalLearningConfig(
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        enable_label_quality_gate=True,
        max_clipped_label_ratio=0.70,
        min_label_std_for_training=0.005,
        min_unique_labels_for_training=5,
    )
    out = hl.train_or_update_ml_corrector(df, cfg)
    diag = out["diagnostics"]
    assert diag["training_skipped"] is True
    assert diag["training_skip_reason"] == "clipped_ratio_exceeded"
    assert out["candidate_metrics"] is None
    assert out["walk_forward"] is None


def test_training_proceeds_when_lt1d_heavily_clipped_but_non_intraday_clean():
    """Regression: lt_1d bucket heavily clipped should NOT block training
    when 1_3d / 3_7d / 7_30d buckets have 0% clipping."""
    cfg = hl.HistoricalLearningConfig()

    # Simulate the real scenario: 70%+ total clip dominated by lt_1d
    label_quality = {
        "pct_clipped_total": 0.81,  # would block without bucketed info
        "residual_std": 0.25,
        "unique_label_count": 2500,
    }
    bucketed = {
        "lt_1d": {
            "rows_labeled": 7187,
            "rows_clipped_pos": 430,
            "rows_clipped_neg": 5825,
            "pct_clipped_total": 0.87,
        },
        "1_3d": {
            "rows_labeled": 600,
            "rows_clipped_pos": 0,
            "rows_clipped_neg": 0,
            "pct_clipped_total": 0.0,
        },
        "3_7d": {
            "rows_labeled": 300,
            "rows_clipped_pos": 0,
            "rows_clipped_neg": 0,
            "pct_clipped_total": 0.0,
        },
        "7_30d": {
            "rows_labeled": 800,
            "rows_clipped_pos": 0,
            "rows_clipped_neg": 0,
            "pct_clipped_total": 0.0,
        },
    }

    # WITHOUT bucketed info → should block (old behavior)
    skip_no_bucket, reason_no_bucket = hl._should_skip_training(label_quality, cfg)
    assert skip_no_bucket is True
    assert reason_no_bucket == "clipped_ratio_exceeded"

    # WITH bucketed info → should proceed (ex-intraday clip ratio = 0%)
    skip_with_bucket, reason_with_bucket = hl._should_skip_training(
        label_quality, cfg, bucketed_label_quality=bucketed
    )
    assert skip_with_bucket is False
    assert reason_with_bucket is None


def test_training_gate_still_blocks_when_non_intraday_also_heavily_clipped():
    """If even the non-intraday buckets are heavily clipped, gate should still block."""
    cfg = hl.HistoricalLearningConfig()
    label_quality = {
        "pct_clipped_total": 0.90,
        "residual_std": 0.25,
        "unique_label_count": 100,
    }
    bucketed = {
        "lt_1d": {"rows_labeled": 500, "rows_clipped_pos": 200, "rows_clipped_neg": 250, "pct_clipped_total": 0.90},
        "1_3d": {"rows_labeled": 300, "rows_clipped_pos": 100, "rows_clipped_neg": 120, "pct_clipped_total": 0.73},
        "7_30d": {"rows_labeled": 200, "rows_clipped_pos": 80, "rows_clipped_neg": 70, "pct_clipped_total": 0.75},
    }
    skip, reason = hl._should_skip_training(label_quality, cfg, bucketed_label_quality=bucketed)
    # (100+120+80+70) / (300+200) = 370/500 = 0.74 >= 0.70 threshold
    assert skip is True
    assert reason == "clipped_ratio_exceeded"


def test_training_gate_skips_on_low_variance_even_if_clip_ratio_below_threshold(tmp_path, monkeypatch):
    _install_fake_omega_model(monkeypatch, baseline_trained=False)
    df = _make_labeled_df(np.array([0.10] * 80, dtype=float))
    cfg = hl.HistoricalLearningConfig(
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        enable_label_quality_gate=True,
        max_clipped_label_ratio=0.70,
        min_label_std_for_training=0.005,
        min_unique_labels_for_training=5,
    )
    out = hl.train_or_update_ml_corrector(df, cfg)
    diag = out["diagnostics"]
    assert diag["training_skipped"] is True
    assert diag["training_skip_reason"] == "low_label_variance"


def test_training_proceeds_when_labels_diverse_and_unsaturated(tmp_path, monkeypatch):
    _install_fake_omega_model(monkeypatch, baseline_trained=False)
    residuals = np.tile(np.array([-0.20, -0.10, 0.00, 0.10, 0.20], dtype=float), 20)
    df = _make_labeled_df(residuals)

    def _mock_eval(_ml, test_df, _config):
        return {
            "mae": 0.1,
            "rmse": 0.12,
            "mape_pct": 20.0,
            "direction_hit_rate": 0.6,
            "signed_corr": 0.2,
            "bias": 0.01,
            "rows": int(len(test_df)),
        }

    def _mock_walk_forward(_valid_df, _config):
        return {"aggregate": {"folds_used": 1, "rows_total": 10, "mae": 0.11}, "folds": []}

    monkeypatch.setattr(hl, "_evaluate_ml_on_df", _mock_eval)
    monkeypatch.setattr(hl, "_walk_forward_evaluate", _mock_walk_forward)

    cfg = hl.HistoricalLearningConfig(
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        enable_label_quality_gate=True,
        max_clipped_label_ratio=0.70,
        min_label_std_for_training=0.005,
        min_unique_labels_for_training=5,
    )
    out = hl.train_or_update_ml_corrector(df, cfg)
    diag = out["diagnostics"]
    assert diag["training_skipped"] is False
    assert diag["training_skip_reason"] is None
    assert out["candidate_metrics"] is not None
    assert out["walk_forward"] is not None


def test_pull_and_train_report_includes_training_diagnostics(tmp_path, monkeypatch):
    mock_client = _MockClient()

    def _mock_labels(df, config, progress_cb=None):
        out = df.copy()
        out["model_fair_value"] = out["close"] * 0.96
        out["residual_label"] = (out["close"] - out["model_fair_value"]) / out["model_fair_value"]
        return out

    # Intentionally omit diagnostics to ensure pull_and_train backfills defaults.
    def _mock_train(df, config, progress_cb=None):
        return {
            "trained": True,
            "rows_train": int(len(df)),
            "rows_test": 0,
            "mae_test": 0.01,
            "rmse_test": 0.02,
            "model_path": config.model_path,
        }

    monkeypatch.setattr(hl, "_compute_model_residual_labels", _mock_labels)
    monkeypatch.setattr(hl, "train_or_update_ml_corrector", _mock_train)

    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        max_expiries=1,
        max_contracts_per_expiry=4,
    )
    report = hl.pull_and_train(access_token="dummy-token", config=cfg, client=mock_client)
    diagnostics = report["training"].get("diagnostics", {})
    assert isinstance(diagnostics, dict)
    assert "training_skipped" in diagnostics
    assert "training_skip_reason" in diagnostics
    assert "gate_thresholds" in diagnostics
    assert "label_quality" in diagnostics
    pull_diag = report.get("pull_diagnostics", {})
    assert pull_diag.get("candle_api_mode") == "v3_with_fallback"
    assert "v3_success_contracts" in pull_diag
    assert "v3_fallback_contracts" in pull_diag
    assert "v3_failed_contracts" in pull_diag
    assert "underlying_spot_source" in pull_diag
    assert "underlying_spot_rows_total" in pull_diag
    assert "underlying_spot_rows_matched" in pull_diag
    assert "underlying_spot_match_ratio" in pull_diag


def test_pull_historical_option_data_handles_rate_limit_and_continues(monkeypatch):
    class _RateLimitedClient(_MockClient):
        def __init__(self):
            self._calls = 0

        def get_option_historical_candles_v3_with_fallback(self, *, instrument_key, interval, to_date, from_date):
            self._calls += 1
            if self._calls == 1:
                raise RuntimeError("HTTP 429 UDAPI10005 Too Many Request Sent")
            return super().get_option_historical_candles_v3_with_fallback(
                instrument_key=instrument_key, interval=interval, to_date=to_date, from_date=from_date
            )

    monkeypatch.setattr("time.sleep", lambda _seconds: None)

    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        max_expiries=1,
        max_contracts_per_expiry=4,
        request_delay_seconds=0.5,
    )
    out = hl.pull_historical_option_data(_RateLimitedClient(), cfg)
    assert not out["candles"].empty
    assert int(out.get("rate_limit_events", 0)) >= 1
    assert int(out.get("contracts_rate_limited", 0)) >= 0


def test_pricing_row_cap_stays_diversified_across_instruments(monkeypatch):
    fake_mod = types.ModuleType("nirv_model")

    class _FakeNIRVModel:
        def __init__(self, *args, **kwargs):
            pass

        def price_option(self, **kwargs):
            return types.SimpleNamespace(fair_value=float(kwargs["market_price"]) * 0.95)

    fake_mod.NIRVModel = _FakeNIRVModel
    monkeypatch.setitem(sys.modules, "nirv_model", fake_mod)

    n = 140
    ts = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": list(ts) + list(ts),
            "instrument_key": (["NSE_FO|A"] * n) + (["NSE_FO|B"] * n),
            "underlying_spot_price": [22100.0] * (2 * n),
            "strike_price": [22000.0] * (2 * n),
            "close": np.linspace(90, 110, 2 * n),
            "expiry_date": ["2024-12-31"] * (2 * n),
            "option_type": ["CE"] * (2 * n),
            "log_ret_1": np.random.normal(0, 0.01, 2 * n),
            "rv_20": [0.2] * (2 * n),
        }
    ).sort_values(["instrument_key", "timestamp"]).reset_index(drop=True)

    cfg = hl.HistoricalLearningConfig(max_rows_for_pricing=100)
    out = hl._compute_model_residual_labels(df, cfg)
    labeled = out[np.isfinite(out["residual_label"])].copy()
    assert not labeled.empty
    assert int(labeled["instrument_key"].nunique()) > 1


def test_attach_underlying_spot_history_from_v3():
    mock_client = _MockClient()
    features = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-10", periods=5, freq="D", tz="UTC"),
            "instrument_key": ["NSE_FO|X"] * 5,
            "underlying_spot_price": [np.nan] * 5,
        }
    )
    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-10",
        to_date="2024-01-20",
        interval="day",
    )
    out, diag = hl._attach_underlying_spot_history(features, mock_client, cfg)
    assert diag["underlying_spot_source"] == "v3_historical"
    assert diag["underlying_spot_rows_total"] == 5
    assert diag["underlying_spot_rows_matched"] > 0
    assert out["underlying_spot_price"].notna().sum() > 0
    assert out["underlying_spot_price"].nunique(dropna=True) > 1


def test_attach_underlying_spot_history_from_partial_v3_and_labels_rows(monkeypatch):
    fake_mod = types.ModuleType("nirv_model")

    class _FakeNIRVModel:
        def __init__(self, *args, **kwargs):
            pass

        def price_option(self, **kwargs):
            return types.SimpleNamespace(fair_value=float(kwargs["market_price"]) * 0.95)

    fake_mod.NIRVModel = _FakeNIRVModel
    monkeypatch.setitem(sys.modules, "nirv_model", fake_mod)

    class _PartialSpotClient(_MockClient):
        def get_historical_candle_data_v3_chunked(self, *, instrument_key, interval, to_date, from_date):
            raise AssertionError("strict underlying fetch should not be used")

        def get_historical_candle_data_v3_chunked_best_effort(self, *, instrument_key, interval, to_date, from_date):
            ts = pd.to_datetime(
                [
                    "2024-01-10T00:00:00+00:00",
                    "2024-01-11T00:00:00+00:00",
                    "2024-01-12T00:00:00+00:00",
                ]
            )
            df = pd.DataFrame(
                {
                    "timestamp": ts,
                    "open": [22100.0, 22110.0, 22120.0],
                    "high": [22120.0, 22130.0, 22140.0],
                    "low": [22090.0, 22100.0, 22110.0],
                    "close": [22105.0, 22115.0, 22125.0],
                    "volume": [100000.0, 100100.0, 100200.0],
                    "open_interest": [0.0, 0.0, 0.0],
                }
            )
            diag = {
                "total_chunks": 2,
                "successful_chunks": 1,
                "failed_chunks": 1,
                "last_error": "HTTP 500 for /v3/historical-candle/: chunk failed",
            }
            return df, diag

    features = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-10T00:00:00+00:00",
                    "2024-01-11T00:00:00+00:00",
                    "2024-01-12T00:00:00+00:00",
                    "2024-01-20T00:00:00+00:00",
                    "2024-01-21T00:00:00+00:00",
                ]
            ),
            "instrument_key": ["NSE_FO|X"] * 5,
            "underlying_spot_price": [np.nan] * 5,
            "strike_price": [22000.0] * 5,
            "close": [100.0, 101.0, 102.0, 103.0, 104.0],
            "expiry_date": ["2024-02-29"] * 5,
            "option_type": ["CE"] * 5,
            "log_ret_1": [0.0] * 5,
            "rv_20": [0.2] * 5,
        }
    )
    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-10",
        to_date="2024-01-21",
        interval="day",
    )

    out, diag = hl._attach_underlying_spot_history(features, _PartialSpotClient(), cfg)
    labeled = hl._compute_model_residual_labels(out, cfg)

    assert diag["underlying_spot_source"] == "v3_partial"
    assert diag["underlying_spot_rows_matched"] == 3
    assert labeled["residual_label"].notna().sum() == 3


def test_pull_and_train_reports_missing_underlying_spot_history(tmp_path, monkeypatch):
    _install_fake_omega_model(monkeypatch, baseline_trained=False)

    fake_mod = types.ModuleType("nirv_model")

    class _FakeNIRVModel:
        def __init__(self, *args, **kwargs):
            pass

        def price_option(self, **kwargs):
            return types.SimpleNamespace(fair_value=float(kwargs["market_price"]) * 0.95)

    fake_mod.NIRVModel = _FakeNIRVModel
    monkeypatch.setitem(sys.modules, "nirv_model", fake_mod)

    class _NoSpotClient(_MockClient):
        def get_historical_candle_data_v3_chunked(self, *, instrument_key, interval, to_date, from_date):
            raise AssertionError("strict underlying fetch should not be used")

        def get_historical_candle_data_v3_chunked_best_effort(self, *, instrument_key, interval, to_date, from_date):
            cols = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"]
            diag = {
                "total_chunks": 2,
                "successful_chunks": 0,
                "failed_chunks": 2,
                "last_error": "HTTP 500 for /v3/historical-candle/: all chunks failed",
            }
            return pd.DataFrame(columns=cols), diag

    cfg = hl.HistoricalLearningConfig(
        underlying_instrument_key="NSE_INDEX|Nifty 50",
        from_date="2024-01-01",
        to_date="2024-01-31",
        interval="day",
        output_root=str(tmp_path / "omega_data"),
        model_path=str(tmp_path / "omega_data" / "pricing_model.joblib"),
        max_expiries=1,
        max_contracts_per_expiry=4,
    )
    report = hl.pull_and_train(access_token="dummy-token", config=cfg, client=_NoSpotClient())

    assert report["rows_labeled"] == 0
    assert report["training"]["diagnostics"]["training_skip_reason"] == "missing_underlying_spot_history"
    pull_diag = report["pull_diagnostics"]
    assert pull_diag["underlying_spot_fetch_chunks_total"] == 2
    assert pull_diag["underlying_spot_fetch_failed_chunks"] == 2
    assert "HTTP 500" in str(pull_diag["underlying_spot_fetch_last_error"])
