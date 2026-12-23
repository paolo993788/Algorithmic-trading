"""NinjaScript sources: the defaults of the plans, other defaults and the rules."""

import inspect

import pytest

from backtest_engine.bars import plans
from backtest_engine.bars.instruments import INSTRUMENTS
from backtest_engine.ninjatrader import scripts


@pytest.mark.parametrize("name", list(scripts.STRATEGIES))
def test_defaults_are_those_of_the_plan(name):
    source, (_, properties) = scripts.render(name), scripts.STRATEGIES[name]
    arguments = inspect.signature(getattr(plans, name)).parameters
    assert set(properties) == set(arguments) - {"bars", "inst", "session"}
    for argument, name_in_source in properties.items():
        expected = arguments[argument].default
        assert scripts.default(source, name_in_source) == (0.0 if expected is None else expected)


@pytest.mark.parametrize("name", list(scripts.STRATEGIES))
def test_sources_are_complete(name):
    source = scripts.render(name)
    assert source.count("{") == source.count("}")
    assert source.count(f"public class {scripts.STRATEGIES[name][0]} : Strategy") == 1
    assert source.count("protected override void OnBarUpdate()") == 1
    assert (
        "Calculate = Calculate.OnBarClose;" in source and "OrderFillResolution.Standard" in source
    )
    assert "TimeInForce = TimeInForce.Gtc;" in source
    assert f"backtest_engine.bars.plans.{name}" in source


def test_other_defaults_keep_the_type_of_the_property():
    params = {"entry_period": 55, "stop_atr": 1, "risk_per_trade": 1000}
    source = scripts.render("donchian_breakout", params, INSTRUMENTS["ES"])
    for line in (
        "EntryPeriod = 55;",
        "ExitPeriod = 10;",
        "StopAtr = 1.0;",
        "RiskPerTrade = 1000.0;",
    ):
        assert source.count(f"                {line}\n") == 1
    assert "Slippage = 1.0;" in source and "IsFillLimitOnTouch = false;" in source
    assert "AllowShort = true;" in scripts.render("rsi2", {"short": True})
    changed = [
        a != b for a, b in zip(source.split("\n"), scripts.render("donchian_breakout").split("\n"))
    ]
    assert sum(changed) == 4  # the three parameters and the slippage
    with pytest.raises(KeyError):
        scripts.render("rsi2", {"unknown": 1})


def test_exit_on_session_close():
    line = "IsExitOnSessionCloseStrategy = true;"
    flat = INSTRUMENTS["ES"].with_(exit_on_session_close=True, limit_on_touch=True)
    assert line in scripts.render("opening_range_breakout", inst=INSTRUMENTS["ES"])
    assert line not in scripts.render("rsi2", inst=INSTRUMENTS["ES"])
    assert line in scripts.render("rsi2", inst=flat)
    assert "IsFillLimitOnTouch = true;" in scripts.render("rsi2", inst=flat)


def test_strategies_are_written_with_the_chosen_parameters(tmp_path):
    params = {"rsi2": {"entry_level": 5.0}, "turn_of_month": {}}
    paths = scripts.write(tmp_path, params, INSTRUMENTS["MES"])
    assert [p.name for p in paths] == ["BtRsi2MeanReversion.cs", "BtTurnOfMonth.cs"]
    text = paths[0].read_text(encoding="utf-8")
    assert text == scripts.render("rsi2", {"entry_level": 5.0}, INSTRUMENTS["MES"])
