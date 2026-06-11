import pytest


def test_backtester_rejects_tvr_when_unavailable():
    import backtester as bt

    if bt.TVRModel is None:
        with pytest.raises(ValueError, match=r"model_type must be one of"):
            bt.NirvBacktester(model_type="tvr")
    else:
        # If TVR is available in some future/runtime variant, it should be accepted.
        bt.NirvBacktester(model_type="tvr")

