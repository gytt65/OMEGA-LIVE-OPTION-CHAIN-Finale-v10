from options_strategies_ui import (
    STRATEGY_NAMES_BY_SKILL,
    build_strategy_catalog,
    build_strategy_status_items,
    build_strategy_preview,
    build_strategy_seed_payload,
    filter_strategy_catalog,
    group_strategy_catalog_by_skill,
)


def test_strategy_catalog_contains_every_requested_strategy():
    catalog = build_strategy_catalog()
    names = {item["name"] for item in catalog}

    for strategies in STRATEGY_NAMES_BY_SKILL.values():
        for strategy_name in strategies:
            assert strategy_name in names


def test_every_strategy_has_required_metadata_fields():
    catalog = build_strategy_catalog()
    required = {
        "name",
        "skill_level",
        "family",
        "goal",
        "conditions",
        "outlook",
        "trading_style",
        "tags",
        "overview",
        "usage",
        "risk_profile",
        "considerations",
        "template_legs",
        "supports_quick_build",
    }

    for strategy in catalog:
        assert required.issubset(strategy.keys())
        assert isinstance(strategy["tags"], list)
        assert isinstance(strategy["overview"], list)
        assert isinstance(strategy["usage"], list)
        assert isinstance(strategy["risk_profile"], list)
        assert isinstance(strategy["considerations"], list)


def test_group_strategy_catalog_by_skill_keeps_all_four_skill_levels():
    grouped = group_strategy_catalog_by_skill(build_strategy_catalog())

    assert set(grouped.keys()) == {"Novice", "Intermediate", "Advanced", "Expert"}
    assert any(item["name"] == "Long Call" for item in grouped["Novice"])
    assert any(item["name"] == "Bull Call Spread" for item in grouped["Intermediate"])
    assert any(item["name"] == "Jade Lizard" for item in grouped["Advanced"])
    assert any(item["name"] == "Double Diagonal" for item in grouped["Expert"])


def test_filter_strategy_catalog_supports_skill_outlook_and_search():
    catalog = build_strategy_catalog()
    filtered = filter_strategy_catalog(
        catalog,
        skill_levels={"Intermediate"},
        outlooks={"Bearish"},
        query="bear",
    )

    names = {item["name"] for item in filtered}
    assert "Bear Call Spread" in names
    assert "Bear Put Spread" in names
    assert "Bull Call Spread" not in names


def test_quick_build_seed_payload_exists_for_supported_strategy():
    catalog = build_strategy_catalog()
    strategy = next(item for item in catalog if item["name"] == "Bull Call Spread")

    seed = build_strategy_seed_payload(strategy, lots=2)

    assert seed["strategy_name"] == "Bull Call Spread"
    assert seed["lots"] == 2
    assert seed["source"] == "options_strategies_tab"


def test_quick_build_seed_payload_is_none_for_display_only_strategy():
    catalog = build_strategy_catalog()
    strategy = next(item for item in catalog if item["name"] == "Double Diagonal")

    seed = build_strategy_seed_payload(strategy, lots=1)

    assert seed is None


def test_display_only_strategy_can_still_generate_preview_analysis():
    catalog = build_strategy_catalog()
    strategy = next(item for item in catalog if item["name"] == "Covered Call")
    raw_chain = {
        "data": [
            {
                "strike_price": 24000.0,
                "call_options": {
                    "market_data": {"ltp": 120.0},
                    "option_greeks": {"delta": 0.5, "gamma": 0.1, "theta": -2.0, "vega": 1.0},
                },
                "put_options": {
                    "market_data": {"ltp": 90.0},
                    "option_greeks": {"delta": -0.5, "gamma": 0.1, "theta": -2.0, "vega": 1.0},
                },
            }
        ]
    }

    preview = build_strategy_preview(
        strategy,
        raw_option_chain=raw_chain,
        spot_price=24000.0,
        strikes=[24000.0],
        lots=1,
        lot_size=50,
    )

    assert preview is not None
    assert preview["strategy_analysis"]["payoff_available"] is True


def test_build_strategy_status_items_describes_preview_and_build_capabilities():
    catalog = build_strategy_catalog()
    covered_call = next(item for item in catalog if item["name"] == "Covered Call")
    bull_call = next(item for item in catalog if item["name"] == "Bull Call Spread")

    covered_items = build_strategy_status_items(covered_call)
    bull_items = build_strategy_status_items(bull_call)

    covered_labels = {item["label"]: item["value"] for item in covered_items}
    bull_labels = {item["label"]: item["value"] for item in bull_items}

    assert covered_labels["Preview"] == "Available"
    assert covered_labels["Quick Build"] == "Later"
    assert bull_labels["Quick Build"] == "Ready"
