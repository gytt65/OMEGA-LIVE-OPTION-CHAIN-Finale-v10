from datetime import datetime, timedelta

from backtester import DailySnapshot, NirvBacktester


def _make_snapshot(day, *, ce_prices=None, pe_prices=None, spot=22000.0):
    ce_prices = dict(ce_prices or {})
    pe_prices = dict(pe_prices or {})
    date = datetime(2025, 8, 1) + timedelta(days=day)
    expiry_date = date + timedelta(days=7)

    bid_ce = {k: float(v) * 0.995 for k, v in ce_prices.items()}
    ask_ce = {k: float(v) * 1.005 for k, v in ce_prices.items()}
    bid_pe = {k: float(v) * 0.995 for k, v in pe_prices.items()}
    ask_pe = {k: float(v) * 1.005 for k, v in pe_prices.items()}

    return DailySnapshot(
        day=day,
        spot=float(spot),
        india_vix=15.0,
        iv_surface={},
        option_prices_ce=ce_prices,
        option_prices_pe=pe_prices,
        bid_prices_ce=bid_ce,
        ask_prices_ce=ask_ce,
        bid_prices_pe=bid_pe,
        ask_prices_pe=ask_pe,
        greeks_ce={},
        greeks_pe={},
        fii_net=0.0,
        dii_net=0.0,
        pcr_oi=1.0,
        returns_30d=[],
        regime_true="Real Market",
        date=date,
        expiry_date=expiry_date,
    )


def test_generate_signals_handles_empty_strikes():
    bt = NirvBacktester(model_type="bsm", regime_filter=False)
    snap = _make_snapshot(6, ce_prices={}, pe_prices={})

    out = bt._generate_signals(snap, model=None)

    assert out == []


def test_generate_signals_handles_pe_only_strikes():
    bt = NirvBacktester(model_type="bsm", regime_filter=False, signal_threshold=3.0)
    snap = _make_snapshot(6, ce_prices={}, pe_prices={23000.0: 10.0}, spot=22000.0)

    out = bt._generate_signals(snap, model=None)

    assert isinstance(out, list)
    assert any(s["option_type"] == "PE" and s["strike"] == 23000.0 for s in out)


def test_run_skips_no_quote_days_without_crash():
    bt = NirvBacktester(model_type="bsm", regime_filter=False, initial_capital=500000)
    snapshots = [_make_snapshot(i, ce_prices={}, pe_prices={}) for i in range(8)]

    result = bt.run(snapshots)

    assert isinstance(result, dict)
    assert len(result["equity_curve"]) == len(snapshots) + 1
    assert result["final_capital"] == 500000
