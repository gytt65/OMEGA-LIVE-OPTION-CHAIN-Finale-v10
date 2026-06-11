from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import streamlit as st

from paper_trade_ui import (
    build_basket_payoff_figure,
    build_basket_risk_zoom_figure,
    build_strategy_overview_items,
)


STRATEGY_NAMES_BY_SKILL: Dict[str, List[str]] = {
    "Novice": [
        "Long Call",
        "Long Put",
        "Cash Secured Put",
        "Covered Call",
        "Protective Put",
    ],
    "Intermediate": [
        "Bear Call Spread",
        "Bear Put Spread",
        "Bull Call Spread",
        "Bull Put Spread",
        "Calendar Call Spread",
        "Calendar Put Spread",
        "Collar",
        "Diagonal Call Spread",
        "Diagonal Put Spread",
        "Inverse Iron Butterfly",
        "Inverse Iron Condor",
        "Iron Butterfly",
        "Iron Condor",
        "Long Call Butterfly",
        "Long Call Condor",
        "Long Put Butterfly",
        "Long Put Condor",
        "Short Call Butterfly",
        "Short Call Condor",
        "Short Put Butterfly",
        "Short Put Condor",
        "Straddle",
        "Strangle",
    ],
    "Advanced": [
        "Bear Call Ladder",
        "Bear Put Ladder",
        "Bull Call Ladder",
        "Bull Put Ladder",
        "Call Broken Wing",
        "Call Ratio Backspread",
        "Covered Short Straddle",
        "Covered Short Strangle",
        "Inverse Call Broken Wing",
        "Inverse Put Broken Wing",
        "Jade Lizard",
        "Put Broken Wing",
        "Put Ratio Backspread",
        "Reverse Jade Lizard",
        "Short Call",
        "Short Put",
        "Short Straddle",
        "Short Strangle",
        "Synthetic Put",
    ],
    "Expert": [
        "Call Ratio Spread",
        "Double Diagonal",
        "Guts",
        "Long Combo",
        "Long Synthetic Future",
        "Put Ratio Spread",
        "Short Combo",
        "Short Guts",
        "Short Synthetic Future",
        "Strap",
        "Strip",
    ],
}


QUICK_BUILD_ALIASES: Dict[str, str] = {
    "Bear Call Spread": "Bear Call Spread",
    "Bear Put Spread": "Bear Put Spread",
    "Bull Call Spread": "Bull Call Spread",
    "Bull Put Spread": "Bull Put Spread",
    "Iron Butterfly": "Iron Butterfly",
    "Iron Condor": "Iron Condor",
    "Jade Lizard": "Jade Lizard",
    "Long Call": "Long Call",
    "Long Put": "Long Put",
    "Long Call Butterfly": "Long Call Butterfly",
    "Short Straddle": "Short Straddle",
    "Short Strangle": "Short Strangle",
    "Short Call": "Short Call",
    "Short Put": "Short Put",
    "Straddle": "Long Straddle",
    "Strangle": "Long Strangle",
}


QUICK_BUILD_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "Long Call": {
        "legs": [{"type": "CALL", "action": "BUY", "strike_offset": 0}],
        "bias": "Bullish",
    },
    "Long Put": {
        "legs": [{"type": "PUT", "action": "BUY", "strike_offset": 0}],
        "bias": "Bearish",
    },
    "Short Call": {
        "legs": [{"type": "CALL", "action": "SELL", "strike_offset": 0}],
        "bias": "Bearish / Income",
    },
    "Short Put": {
        "legs": [{"type": "PUT", "action": "SELL", "strike_offset": 0}],
        "bias": "Bullish / Income",
    },
    "Bear Call Spread": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
        ],
        "bias": "Bearish",
    },
    "Bear Put Spread": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
        ],
        "bias": "Bearish",
    },
    "Bull Call Spread": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
        ],
        "bias": "Bullish",
    },
    "Bull Put Spread": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
        ],
        "bias": "Bullish",
    },
    "Iron Butterfly": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
        ],
        "bias": "Neutral",
    },
    "Iron Condor": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": -2},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "CALL", "action": "BUY", "strike_offset": 2},
        ],
        "bias": "Neutral",
    },
    "Long Call Butterfly": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": -1},
            {"type": "CALL", "action": "SELL", "strike_offset": 0, "quantity": 2},
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
        ],
        "bias": "Neutral",
    },
    "Long Straddle": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
        ],
        "bias": "Volatility",
    },
    "Long Strangle": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
        ],
        "bias": "Volatility",
    },
    "Short Straddle": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Neutral Income",
    },
    "Short Strangle": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
        ],
        "bias": "Neutral Income",
    },
    "Jade Lizard": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "CALL", "action": "BUY", "strike_offset": 2},
        ],
        "bias": "Neutral to Bullish",
    },
}


DISPLAY_PREVIEW_TEMPLATES: Dict[str, Dict[str, Any]] = {
    **QUICK_BUILD_TEMPLATES,
    "Cash Secured Put": {
        "legs": [{"type": "PUT", "action": "SELL", "strike_offset": 0}],
        "bias": "Income",
    },
    "Covered Call": {
        "legs": [
            {"type": "STOCK", "action": "BUY", "quantity": 1, "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Income",
    },
    "Protective Put": {
        "legs": [
            {"type": "STOCK", "action": "BUY", "quantity": 1, "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
        ],
        "bias": "Protection",
    },
    "Calendar Call Spread": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Neutral",
        "conceptual_preview": True,
    },
    "Calendar Put Spread": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Neutral",
        "conceptual_preview": True,
    },
    "Collar": {
        "legs": [
            {"type": "STOCK", "action": "BUY", "quantity": 1, "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
        ],
        "bias": "Hedge",
    },
    "Diagonal Call Spread": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
        ],
        "bias": "Bullish",
        "conceptual_preview": True,
    },
    "Diagonal Put Spread": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
        ],
        "bias": "Bearish",
        "conceptual_preview": True,
    },
    "Long Call Condor": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": -2},
            {"type": "CALL", "action": "SELL", "strike_offset": -1},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "CALL", "action": "BUY", "strike_offset": 2},
        ],
        "bias": "Neutral",
    },
    "Long Put Butterfly": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 1},
            {"type": "PUT", "action": "SELL", "strike_offset": 0, "quantity": 2},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
        ],
        "bias": "Neutral",
    },
    "Long Put Condor": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 2},
            {"type": "PUT", "action": "SELL", "strike_offset": 1},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
            {"type": "PUT", "action": "BUY", "strike_offset": -2},
        ],
        "bias": "Neutral",
    },
    "Short Call Butterfly": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": -1},
            {"type": "CALL", "action": "BUY", "strike_offset": 0, "quantity": 2},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
        ],
        "bias": "Neutral",
    },
    "Short Call Condor": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": -2},
            {"type": "CALL", "action": "BUY", "strike_offset": -1},
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
            {"type": "CALL", "action": "SELL", "strike_offset": 2},
        ],
        "bias": "Neutral",
    },
    "Short Put Butterfly": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": 1},
            {"type": "PUT", "action": "BUY", "strike_offset": 0, "quantity": 2},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
        ],
        "bias": "Neutral",
    },
    "Short Put Condor": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": 2},
            {"type": "PUT", "action": "BUY", "strike_offset": 1},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
            {"type": "PUT", "action": "SELL", "strike_offset": -2},
        ],
        "bias": "Neutral",
    },
    "Straddle": QUICK_BUILD_TEMPLATES["Long Straddle"],
    "Strangle": QUICK_BUILD_TEMPLATES["Long Strangle"],
    "Bear Call Ladder": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
            {"type": "CALL", "action": "BUY", "strike_offset": 2},
        ],
        "bias": "Bearish",
    },
    "Bear Put Ladder": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
            {"type": "PUT", "action": "BUY", "strike_offset": -2},
        ],
        "bias": "Bearish",
    },
    "Bull Call Ladder": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "CALL", "action": "SELL", "strike_offset": 2},
        ],
        "bias": "Bullish",
    },
    "Bull Put Ladder": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
            {"type": "PUT", "action": "SELL", "strike_offset": -2},
        ],
        "bias": "Bullish",
    },
    "Call Broken Wing": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": -1},
            {"type": "CALL", "action": "SELL", "strike_offset": 0, "quantity": 2},
            {"type": "CALL", "action": "BUY", "strike_offset": 2},
        ],
        "bias": "Neutral",
    },
    "Call Ratio Backspread": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "CALL", "action": "BUY", "strike_offset": 1, "quantity": 2},
        ],
        "bias": "Bullish",
    },
    "Covered Short Straddle": {
        "legs": [
            {"type": "STOCK", "action": "BUY", "quantity": 1, "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Income",
    },
    "Covered Short Strangle": {
        "legs": [
            {"type": "STOCK", "action": "BUY", "quantity": 1, "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
        ],
        "bias": "Income",
    },
    "Inverse Call Broken Wing": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": -1},
            {"type": "CALL", "action": "BUY", "strike_offset": 0, "quantity": 2},
            {"type": "CALL", "action": "SELL", "strike_offset": 2},
        ],
        "bias": "Neutral",
    },
    "Inverse Put Broken Wing": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": 1},
            {"type": "PUT", "action": "BUY", "strike_offset": 0, "quantity": 2},
            {"type": "PUT", "action": "SELL", "strike_offset": -2},
        ],
        "bias": "Neutral",
    },
    "Put Broken Wing": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 1},
            {"type": "PUT", "action": "SELL", "strike_offset": 0, "quantity": 2},
            {"type": "PUT", "action": "BUY", "strike_offset": -2},
        ],
        "bias": "Neutral",
    },
    "Put Ratio Backspread": {
        "legs": [
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": -1, "quantity": 2},
        ],
        "bias": "Bearish",
    },
    "Reverse Jade Lizard": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 1},
            {"type": "PUT", "action": "SELL", "strike_offset": -1},
            {"type": "PUT", "action": "BUY", "strike_offset": -2},
        ],
        "bias": "Neutral to Bearish",
    },
    "Synthetic Put": {
        "legs": [
            {"type": "STOCK", "action": "SELL", "quantity": 1, "strike_offset": 0},
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
        ],
        "bias": "Bearish",
    },
    "Call Ratio Spread": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "CALL", "action": "SELL", "strike_offset": 1, "quantity": 2},
        ],
        "bias": "Income / Bullish",
    },
    "Double Diagonal": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 1},
            {"type": "CALL", "action": "SELL", "strike_offset": 2},
            {"type": "PUT", "action": "BUY", "strike_offset": -1},
            {"type": "PUT", "action": "SELL", "strike_offset": -2},
        ],
        "bias": "Neutral",
        "conceptual_preview": True,
    },
    "Guts": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": -1},
            {"type": "PUT", "action": "BUY", "strike_offset": 1},
        ],
        "bias": "Volatility",
    },
    "Long Combo": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Bullish",
    },
    "Long Synthetic Future": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": 0},
        ],
        "bias": "Bullish",
    },
    "Put Ratio Spread": {
        "legs": [
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "SELL", "strike_offset": -1, "quantity": 2},
        ],
        "bias": "Bearish",
    },
    "Short Combo": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
        ],
        "bias": "Bearish",
    },
    "Short Guts": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": -1},
            {"type": "PUT", "action": "SELL", "strike_offset": 1},
        ],
        "bias": "Income",
    },
    "Short Synthetic Future": {
        "legs": [
            {"type": "CALL", "action": "SELL", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
        ],
        "bias": "Bearish",
    },
    "Strap": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0, "quantity": 2},
            {"type": "PUT", "action": "BUY", "strike_offset": 0},
        ],
        "bias": "Bullish Volatility",
    },
    "Strip": {
        "legs": [
            {"type": "CALL", "action": "BUY", "strike_offset": 0},
            {"type": "PUT", "action": "BUY", "strike_offset": 0, "quantity": 2},
        ],
        "bias": "Bearish Volatility",
    },
}


def _infer_family(name: str) -> str:
    if "Butterfly" in name:
        return "Butterfly Spread"
    if "Condor" in name:
        return "Condor"
    if "Calendar" in name:
        return "Calendar Spread"
    if "Diagonal" in name:
        return "Diagonal Spread"
    if "Ladder" in name:
        return "Ladder Spread"
    if "Broken Wing" in name:
        return "Broken Wing"
    if "Ratio" in name:
        return "Ratio Spread"
    if "Straddle" in name:
        return "Straddle"
    if "Strangle" in name:
        return "Strangle"
    if "Combo" in name or "Synthetic" in name:
        return "Synthetic"
    if "Covered" in name or "Cash Secured" in name or "Protective" in name or "Collar" in name:
        return "Hedge / Income"
    if "Call" in name or "Put" in name:
        return "Single-Leg" if "Spread" not in name else "Spread"
    return "Options Strategy"


def _infer_goal(name: str) -> str:
    if any(token in name for token in ["Covered", "Cash Secured", "Condor", "Butterfly", "Jade Lizard", "Short"]):
        return "Income"
    if any(token in name for token in ["Long Call", "Long Put", "Bull", "Bear", "Backspread", "Synthetic", "Combo", "Strap", "Strip"]):
        return "Growth"
    return "Income"


def _infer_conditions(name: str) -> str:
    if any(token in name for token in ["Straddle", "Strangle", "Ladder", "Broken Wing", "Backspread", "Guts", "Strap", "Strip"]):
        return "Volatile"
    return "Stable"


def _infer_outlook(name: str) -> str:
    if any(token in name for token in ["Bull", "Long Call", "Cash Secured Put", "Short Put", "Covered Call", "Jade Lizard", "Long Combo", "Long Synthetic Future"]):
        return "Bullish"
    if any(token in name for token in ["Bear", "Long Put", "Short Call", "Synthetic Put", "Short Combo", "Short Synthetic Future"]):
        return "Bearish"
    if any(token in name for token in ["Straddle", "Strangle", "Condor", "Butterfly", "Calendar", "Diagonal", "Guts", "Collar"]):
        return "Neutral"
    return "Neutral"


def _infer_trading_style(name: str) -> str:
    if any(token in name for token in ["Condor", "Covered", "Cash Secured", "Calendar"]):
        return "Low Risk, High Probability"
    if any(token in name for token in ["Bull Put Spread", "Bear Call Spread", "Iron Butterfly", "Iron Condor", "Butterfly"]):
        return "Balanced Risk"
    return "High Risk, High Reward"


def _derive_tags(name: str, goal: str, conditions: str, outlook: str) -> List[str]:
    tags: List[str] = []
    if "Long" in name and "Short" not in name:
        tags.append("Defined Risk")
    if any(token in name for token in ["Covered", "Cash Secured", "Condor", "Butterfly", "Spread"]):
        tags.append("Capped Profit")
    if any(token in name for token in ["Long Call", "Long Put", "Straddle", "Strangle", "Backspread", "Long Combo", "Long Synthetic Future"]):
        tags.append("High Convexity")
    if "Short" in name or "Covered" in name or "Cash Secured" in name:
        tags.append("Income Focus")
    if conditions == "Volatile":
        tags.append("Volatility Sensitive")
    if outlook == "Bullish":
        tags.append("Bullish Bias")
    elif outlook == "Bearish":
        tags.append("Bearish Bias")
    else:
        tags.append("Neutral Outlook")
    return tags[:6]


def _build_text_blocks(name: str, family: str, goal: str, conditions: str, outlook: str, trading_style: str) -> Dict[str, List[str]]:
    overview = [
        f"{name} is a {family.lower()} strategy aligned with a {outlook.lower()} market thesis.",
        f"It is commonly used for {goal.lower()} objectives when conditions are {conditions.lower()}.",
        f"The structure is designed to match a {trading_style.lower()} profile.",
    ]
    usage = [
        f"Use when your underlying view is {outlook.lower()} and you want a {goal.lower()} setup.",
        f"It fits traders who prefer {trading_style.lower()} positioning.",
        "Best applied with liquid strikes and a clearly defined expiration plan.",
    ]
    risk_profile = [
        f"Primary behavior: {family}.",
        f"Market sensitivity: {conditions.lower()} environments matter materially.",
        "Risk should be monitored through strike selection, time decay, and assignment exposure where relevant.",
    ]
    considerations = [
        "Check liquidity, bid/ask spreads, and open interest before building.",
        "Monitor time decay and volatility changes as expiration approaches.",
        "Re-evaluate the structure if your directional thesis changes materially.",
    ]
    return {
        "overview": overview,
        "usage": usage,
        "risk_profile": risk_profile,
        "considerations": considerations,
    }


def build_strategy_catalog(available_templates: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    available = {str(item) for item in (available_templates or QUICK_BUILD_TEMPLATES.keys())}
    catalog: List[Dict[str, Any]] = []
    for skill_level, names in STRATEGY_NAMES_BY_SKILL.items():
        for name in names:
            family = _infer_family(name)
            goal = _infer_goal(name)
            conditions = _infer_conditions(name)
            outlook = _infer_outlook(name)
            trading_style = _infer_trading_style(name)
            texts = _build_text_blocks(name, family, goal, conditions, outlook, trading_style)
            build_name = QUICK_BUILD_ALIASES.get(name)
            supports_quick_build = bool(build_name and build_name in available)
            preview_template = DISPLAY_PREVIEW_TEMPLATES.get(name) or DISPLAY_PREVIEW_TEMPLATES.get(build_name or "")
            template_legs = list(preview_template.get("legs", [])) if preview_template else []
            catalog.append(
                {
                    "name": name,
                    "skill_level": skill_level,
                    "family": family,
                    "goal": goal,
                    "conditions": conditions,
                    "outlook": outlook,
                    "trading_style": trading_style,
                    "tags": _derive_tags(name, goal, conditions, outlook),
                    "overview": texts["overview"],
                    "usage": texts["usage"],
                    "risk_profile": texts["risk_profile"],
                    "considerations": texts["considerations"],
                    "template_legs": template_legs,
                    "supports_quick_build": supports_quick_build,
                    "supports_preview": bool(preview_template),
                    "conceptual_preview": bool(preview_template.get("conceptual_preview")) if preview_template else False,
                    "build_name": build_name,
                }
            )
    return catalog


def filter_strategy_catalog(
    catalog: Sequence[Mapping[str, Any]],
    *,
    query: str = "",
    skill_levels: Optional[Iterable[str]] = None,
    goals: Optional[Iterable[str]] = None,
    conditions: Optional[Iterable[str]] = None,
    outlooks: Optional[Iterable[str]] = None,
    trading_styles: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    q = str(query or "").strip().lower()
    skill_set = {str(item) for item in (skill_levels or [])}
    goal_set = {str(item) for item in (goals or [])}
    condition_set = {str(item) for item in (conditions or [])}
    outlook_set = {str(item) for item in (outlooks or [])}
    style_set = {str(item) for item in (trading_styles or [])}
    out: List[Dict[str, Any]] = []
    for strategy in catalog:
        if skill_set and str(strategy["skill_level"]) not in skill_set:
            continue
        if goal_set and str(strategy["goal"]) not in goal_set:
            continue
        if condition_set and str(strategy["conditions"]) not in condition_set:
            continue
        if outlook_set and str(strategy["outlook"]) not in outlook_set:
            continue
        if style_set and str(strategy["trading_style"]) not in style_set:
            continue
        haystack = " ".join(
            [
                str(strategy["name"]),
                str(strategy["family"]),
                str(strategy["goal"]),
                str(strategy["conditions"]),
                str(strategy["outlook"]),
                str(strategy["trading_style"]),
            ]
        ).lower()
        if q and q not in haystack:
            continue
        out.append(dict(strategy))
    return out


def group_strategy_catalog_by_skill(catalog: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {skill: [] for skill in STRATEGY_NAMES_BY_SKILL}
    for strategy in catalog:
        skill = str(strategy["skill_level"])
        groups.setdefault(skill, []).append(dict(strategy))
    for skill in groups:
        groups[skill].sort(key=lambda item: item["name"])
    return groups


def sort_strategy_catalog(catalog: Sequence[Mapping[str, Any]], sort_by: str) -> List[Dict[str, Any]]:
    rows = [dict(item) for item in catalog]
    if sort_by == "Skill Level":
        skill_order = {name: idx for idx, name in enumerate(STRATEGY_NAMES_BY_SKILL)}
        rows.sort(key=lambda item: (skill_order.get(item["skill_level"], 99), item["name"]))
    elif sort_by == "Quick Build":
        rows.sort(key=lambda item: (not bool(item["supports_quick_build"]), item["name"]))
    else:
        rows.sort(key=lambda item: item["name"])
    return rows


def build_strategy_seed_payload(strategy: Mapping[str, Any], *, lots: int = 1, expiry_horizon: str = "1M") -> Optional[Dict[str, Any]]:
    if not bool(strategy.get("supports_quick_build")):
        return None
    return {
        "strategy_name": str(strategy.get("build_name") or strategy["name"]),
        "display_name": str(strategy["name"]),
        "lots": int(lots),
        "expiry_horizon": str(expiry_horizon),
        "source": "options_strategies_tab",
    }


def build_strategy_status_items(strategy: Mapping[str, Any]) -> List[Dict[str, str]]:
    preview_value = "Available" if bool(strategy.get("supports_preview")) else "Later"
    build_value = "Ready" if bool(strategy.get("supports_quick_build")) else "Later"
    preview_mode = "Conceptual" if bool(strategy.get("conceptual_preview")) else "Direct"
    return [
        {"label": "Preview", "value": preview_value, "tone": "positive" if preview_value == "Available" else "neutral"},
        {"label": "Quick Build", "value": build_value, "tone": "credit" if build_value == "Ready" else "neutral"},
        {"label": "Preview Mode", "value": preview_mode, "tone": "accent"},
    ]


def _extract_option_data(raw_chain: Mapping[str, Any], strike: float, option_type: str) -> Optional[Dict[str, Any]]:
    if str(option_type).upper() == "STOCK":
        return {
            "strike": float(strike),
            "type": "STOCK",
            "ltp": float(strike),
            "delta": 1.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
        }
    side_key = "call_options" if str(option_type).upper() in {"CALL", "CE"} else "put_options"
    for item in list(raw_chain.get("data") or []):
        if float(item.get("strike_price") or 0.0) != float(strike):
            continue
        block = item.get(side_key) or {}
        market_data = block.get("market_data") or {}
        greeks = block.get("option_greeks") or {}
        return {
            "strike": float(strike),
            "type": "CALL" if str(option_type).upper() in {"CALL", "CE"} else "PUT",
            "ltp": float(market_data.get("ltp") or 0.0),
            "delta": float(greeks.get("delta") or 0.0),
            "gamma": float(greeks.get("gamma") or 0.0),
            "theta": float(greeks.get("theta") or 0.0),
            "vega": float(greeks.get("vega") or 0.0),
        }
    return None


def _build_strategy_from_template(
    strategy: Mapping[str, Any],
    *,
    raw_option_chain: Mapping[str, Any],
    spot_price: float,
    strikes: Sequence[float],
    lots: int,
    lot_size: int,
) -> Optional[Dict[str, Any]]:
    template_legs = list(strategy.get("template_legs") or [])
    if not template_legs or not strikes:
        return None
    sorted_strikes = sorted(float(item) for item in strikes)
    atm_strike = min(sorted_strikes, key=lambda item: abs(item - float(spot_price)))
    atm_index = sorted_strikes.index(atm_strike)

    legs = []
    total_premium = 0.0
    total_delta = 0.0
    total_theta = 0.0
    for leg_template in template_legs:
        strike_idx = atm_index + int(leg_template.get("strike_offset", 0))
        if strike_idx < 0 or strike_idx >= len(sorted_strikes):
            continue
        strike = sorted_strikes[strike_idx]
        option_data = _extract_option_data(raw_option_chain, strike, str(leg_template.get("type") or "CALL"))
        if not option_data:
            continue
        quantity = int(leg_template.get("quantity", 1)) * int(lots)
        action = str(leg_template.get("action") or "BUY").upper()
        if action == "BUY":
            leg_premium = -float(option_data["ltp"]) * quantity
            direction = 1
        else:
            leg_premium = float(option_data["ltp"]) * quantity
            direction = -1
        total_premium += leg_premium
        total_delta += float(option_data.get("delta") or 0.0) * quantity * direction
        total_theta += float(option_data.get("theta") or 0.0) * quantity * direction
        legs.append(
            {
                **option_data,
                "action": action,
                "quantity": quantity,
                "leg_premium": leg_premium,
            }
        )
    if not legs:
        return None
    return {
        "name": strategy["name"],
        "legs": legs,
        "net_premium": total_premium * int(lot_size),
        "net_delta": total_delta,
        "net_theta": total_theta,
        "lot_size": int(lot_size),
        "conceptual_preview": bool(strategy.get("conceptual_preview")),
    }


def _calculate_strategy_payoff(strategy_preview: Mapping[str, Any], *, spot_price: float) -> Dict[str, Any]:
    legs = list(strategy_preview.get("legs") or [])
    lot_size = int(strategy_preview.get("lot_size") or 1)
    spot_range = np.linspace(float(spot_price) * 0.85, float(spot_price) * 1.15, 201)
    payoffs = np.zeros(len(spot_range))
    for leg in legs:
        for idx, spot in enumerate(spot_range):
            if str(leg["type"]).upper() == "STOCK":
                intrinsic = float(spot)
            elif str(leg["type"]).upper() == "CALL":
                intrinsic = max(float(spot) - float(leg["strike"]), 0.0)
            else:
                intrinsic = max(float(leg["strike"]) - float(spot), 0.0)
            if str(leg["action"]).upper() == "BUY":
                leg_payoff = (intrinsic - float(leg["ltp"])) * int(leg["quantity"])
            else:
                leg_payoff = (float(leg["ltp"]) - intrinsic) * int(leg["quantity"])
            payoffs[idx] += leg_payoff
    payoffs *= lot_size
    breakevens: List[float] = []
    for idx in range(1, len(payoffs)):
        prev_pnl = float(payoffs[idx - 1])
        curr_pnl = float(payoffs[idx])
        if (prev_pnl < 0 <= curr_pnl) or (prev_pnl > 0 >= curr_pnl):
            x0 = float(spot_range[idx - 1])
            x1 = float(spot_range[idx])
            be = x0 + (x1 - x0) * (-prev_pnl) / (curr_pnl - prev_pnl) if curr_pnl != prev_pnl else x0
            breakevens.append(round(be, 2))
    max_profit = float(np.max(payoffs))
    max_loss = float(np.min(payoffs))
    return {
        "expiry_mode": "same_expiry",
        "strategy_label": str(strategy_preview["name"]),
        "spot_price": round(float(spot_price), 2),
        "payoff_available": True,
        "net_premium_total": round(abs(float(strategy_preview.get("net_premium") or 0.0)), 2),
        "net_premium_type": "Credit" if float(strategy_preview.get("net_premium") or 0.0) > 0 else "Debit",
        "max_profit": round(max_profit, 2) if np.isfinite(max_profit) else float("inf"),
        "max_loss": round(max_loss, 2) if np.isfinite(max_loss) else float("-inf"),
        "breakevens": breakevens,
        "payoff_curve": {
            "spot_range": [round(float(x), 2) for x in spot_range.tolist()],
            "pnl_values": [round(float(y), 2) for y in payoffs.tolist()],
        },
        "payoff_table_rows": [
            {"spot": round(float(spot_range[0]), 2), "pnl": round(float(payoffs[0]), 2)},
            {"spot": round(float(spot_price), 2), "pnl": round(float(payoffs[len(payoffs)//2]), 2)},
            {"spot": round(float(spot_range[-1]), 2), "pnl": round(float(payoffs[-1]), 2)},
        ],
        "diagnostics": ["Conceptual mixed-expiry preview" if strategy_preview.get("conceptual_preview") else ""],
    }


def build_strategy_preview(
    strategy: Mapping[str, Any],
    *,
    raw_option_chain: Optional[Mapping[str, Any]],
    spot_price: float,
    strikes: Sequence[float],
    lots: int,
    lot_size: int,
) -> Optional[Dict[str, Any]]:
    template_legs = list(strategy.get("template_legs") or [])
    if not template_legs:
        return None
    preview = _build_strategy_from_template(
        strategy,
        raw_option_chain=raw_option_chain or {"data": []},
        spot_price=float(spot_price),
        strikes=strikes,
        lots=lots,
        lot_size=lot_size,
    )
    if not preview:
        return None
    analysis = _calculate_strategy_payoff(preview, spot_price=float(spot_price))
    if preview.get("conceptual_preview"):
        notes = list(analysis.get("diagnostics") or [])
        notes.append("Preview shown using a conceptual same-expiry approximation for a multi-expiry structure.")
        analysis["diagnostics"] = [note for note in notes if note]
    return {"strategy_preview": preview, "strategy_analysis": analysis}


def _render_chips(values: Sequence[str], *, accent: str = "#6d7df7") -> None:
    chip_html = "".join(
        f"<span style='display:inline-block;margin:4px 8px 0 0;padding:6px 10px;border-radius:999px;"
        f"background:rgba(255,255,255,0.08);color:#d4d8e1;font-size:0.82rem;border:1px solid rgba(255,255,255,0.08);'>{value}</span>"
        for value in values
    )
    if chip_html:
        st.markdown(chip_html, unsafe_allow_html=True)


def _render_info_cards(items: Sequence[Mapping[str, str]]) -> None:
    tone_map = {
        "positive": ("#edf8f1", "#2d8f64"),
        "negative": ("#fdeeee", "#c85b5b"),
        "credit": ("#eef5ff", "#3f6ed8"),
        "debit": ("#fff8ea", "#b07a22"),
        "accent": ("#eef3ff", "#506dbe"),
        "neutral": ("#f7f7f8", "#4d5562"),
    }
    rows = [list(items)[:4], list(items)[4:]]
    for group in rows:
        if not group:
            continue
        cols = st.columns(len(group))
        for col, item in zip(cols, group):
            bg, fg = tone_map.get(str(item.get("tone") or "neutral"), tone_map["neutral"])
            col.markdown(
                f"""
                <div style="border:1px solid rgba(15,23,42,0.07);border-radius:14px;padding:14px 16px;
                background:{bg};min-height:88px;display:flex;flex-direction:column;justify-content:center;">
                    <div style="font-size:0.82rem;letter-spacing:0.03em;color:#667085;text-transform:uppercase;">
                        {item.get('label', '')}
                    </div>
                    <div style="margin-top:6px;font-size:1.1rem;font-weight:700;color:{fg};line-height:1.3;">
                        {item.get('value', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_options_strategies_tab(
    *,
    available_templates: Optional[Iterable[str]],
    raw_option_chain: Optional[Mapping[str, Any]],
    parsed_option: Optional[Mapping[str, Any]],
    lot_size: int,
    underlying_name: str,
) -> None:
    st.markdown(
        """
        <div style="padding:12px 0 18px 0;">
          <h2 style="margin:0;color:#f8fafc;font-size:2rem;">Options Strategies</h2>
          <div style="margin-top:8px;color:#98a2b3;">Explore, compare, and quick-build options structures with a strategy-first workflow.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    catalog = build_strategy_catalog(available_templates)
    all_names = [item["name"] for item in catalog]
    current_selected = st.session_state.get("options_strategies_selected_name", all_names[0] if all_names else "")
    if current_selected not in all_names and all_names:
        current_selected = all_names[0]

    header_left, header_right = st.columns([3, 2])
    with header_left:
        st.markdown("### Explore Strategies")
    with header_right:
        jump_col1, jump_col2 = st.columns([2, 1])
        with jump_col1:
            ready_choice = st.selectbox(
                "Ready to jump in?",
                all_names,
                index=all_names.index(current_selected) if current_selected in all_names else 0,
                key="options_strategies_quick_choice",
            )
        with jump_col2:
            quick_strategy = next(item for item in catalog if item["name"] == ready_choice) if ready_choice in all_names else None
            quick_payload = build_strategy_seed_payload(quick_strategy, lots=1) if quick_strategy else None
            if st.button("Quick Build", use_container_width=True, key="options_strategies_quick_build", disabled=quick_payload is None):
                if quick_payload:
                    st.session_state["options_strategy_seed"] = quick_payload
                    st.success(f"Seeded {quick_strategy['name']}. Open Strategy Builder to continue.")
                else:
                    st.info("Quick Build is not available for this strategy yet.")

    filter_box = st.container()
    with filter_box:
        st.markdown("---")
        filt1, filt2 = st.columns(2)
        with filt1:
            ticker = st.text_input("Ticker / Underlying", value=str(underlying_name or "Nifty 50"), key="options_strategies_ticker")
        with filt2:
            expiry_horizon = st.radio("Expiration", ["1W", "1M", "3M", "6M", "1Y"], horizontal=True, index=1, key="options_strategies_expiry_horizon")
        filt3, filt4 = st.columns(2)
        with filt3:
            goals = st.multiselect("Goal", ["Income", "Growth"], default=[], key="options_strategies_goal")
            outlooks = st.multiselect("Outlook", ["Very Bearish", "Bearish", "Neutral", "Bullish", "Very Bullish"], default=[], key="options_strategies_outlook")
        with filt4:
            conditions = st.multiselect("Conditions", ["Stable", "Volatile"], default=[], key="options_strategies_conditions")
            skill_levels = st.multiselect("Skill Level", list(STRATEGY_NAMES_BY_SKILL.keys()), default=[], key="options_strategies_skill")
        filt5, filt6 = st.columns(2)
        with filt5:
            trading_styles = st.multiselect(
                "Trading Style",
                ["High Risk, High Reward", "Balanced Risk", "Low Risk, High Probability"],
                default=[],
                key="options_strategies_trading_style",
            )
        with filt6:
            query = st.text_input("Search strategies", key="options_strategies_search")
            sort_by = st.selectbox("Sort By", ["Name", "Skill Level", "Quick Build"], key="options_strategies_sort")

    filtered = filter_strategy_catalog(
        catalog,
        query=query,
        skill_levels=skill_levels,
        goals=goals,
        conditions=conditions,
        outlooks=outlooks,
        trading_styles=trading_styles,
    )
    filtered = sort_strategy_catalog(filtered, sort_by)
    grouped = group_strategy_catalog_by_skill(filtered)

    st.markdown("### Strategy Catalog")
    cols = st.columns(4)
    for idx, skill in enumerate(["Novice", "Intermediate", "Advanced", "Expert"]):
        with cols[idx]:
            st.markdown(
                f"""
                <div style="padding:10px 12px;border-radius:14px;background:#161b26;border:1px solid rgba(255,255,255,0.06);margin-bottom:10px;">
                  <div style="font-size:1.45rem;font-weight:700;color:#f8fafc;">{skill}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for strategy in grouped.get(skill, []):
                status = build_strategy_status_items(strategy)
                preview_text = next(item["value"] for item in status if item["label"] == "Preview")
                build_text = next(item["value"] for item in status if item["label"] == "Quick Build")
                st.markdown(
                    f"""
                    <div style="padding:10px 12px;border-radius:14px;background:#11151f;border:1px solid rgba(255,255,255,0.05);margin-bottom:8px;">
                      <div style="font-size:1rem;font-weight:600;color:#f8fafc;">{strategy['name']}</div>
                      <div style="margin-top:4px;color:#98a2b3;font-size:0.88rem;">{strategy['goal']} • {strategy['outlook']} • {strategy['conditions']}</div>
                      <div style="margin-top:6px;color:#7aa2ff;font-size:0.82rem;">Preview: {preview_text} | Quick Build: {build_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Select {strategy['name']}", key=f"options_strategy_pick_{strategy['name']}", use_container_width=True):
                    st.session_state["options_strategies_selected_name"] = strategy["name"]

    selected_name = st.session_state.get("options_strategies_selected_name", current_selected)
    selected_strategy = next((item for item in catalog if item["name"] == selected_name), catalog[0] if catalog else None)
    if not selected_strategy:
        st.info("No strategy selected.")
        return

    st.markdown("---")
    st.markdown(
        f"""
        <div style="padding:18px;border-radius:18px;background:#11151f;border:1px solid rgba(255,255,255,0.06);margin-bottom:16px;">
          <div style="font-size:2rem;font-weight:800;color:#f8fafc;">{selected_strategy['name']}</div>
          <div style="margin-top:8px;color:#7aa2ff;font-size:1.3rem;font-weight:600;">{selected_strategy['skill_level']}</div>
          <div style="margin-top:4px;color:#98a2b3;font-size:1.05rem;">{selected_strategy['family']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_chips([selected_strategy["goal"], selected_strategy["outlook"], selected_strategy["conditions"]])
    _render_chips(list(selected_strategy.get("tags") or []))
    _render_info_cards(build_strategy_status_items(selected_strategy))

    strategy_analysis = None
    preview_payload = None
    if selected_strategy.get("supports_preview") and raw_option_chain and parsed_option and parsed_option.get("all_strikes"):
        preview_payload = build_strategy_preview(
            selected_strategy,
            raw_option_chain=raw_option_chain,
            spot_price=float(parsed_option.get("spot_price") or 0.0),
            strikes=list(parsed_option.get("all_strikes") or []),
            lots=1,
            lot_size=int(lot_size or 1),
        )
        if preview_payload:
            strategy_analysis = preview_payload["strategy_analysis"]
            metric_items = build_strategy_overview_items(strategy_analysis)
            _render_info_cards(metric_items)
            st.plotly_chart(build_basket_payoff_figure(strategy_analysis), use_container_width=True, key=f"options_strategy_payoff_{selected_strategy['name']}")
            zoom = build_basket_risk_zoom_figure(strategy_analysis)
            if zoom is not None:
                st.plotly_chart(zoom, use_container_width=True, key=f"options_strategy_zoom_{selected_strategy['name']}")
            if selected_strategy.get("conceptual_preview"):
                st.info("This chart is a conceptual preview for a structure that often spans expiries or includes stock-like exposure.")
        else:
            st.info("Live market preview was unavailable for the selected structure on the current chain.")
    else:
        if not selected_strategy.get("supports_preview"):
            st.info("Detailed payoff preview is not available for this strategy yet.")
        else:
            st.info("Load an option chain in the app to see live strategy metrics and payoff for this strategy.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Overview")
        for item in selected_strategy["overview"]:
            st.markdown(f"- {item}")
        st.markdown("### Usage")
        for item in selected_strategy["usage"]:
            st.markdown(f"- {item}")
    with c2:
        st.markdown("### Risk Profile")
        for item in selected_strategy["risk_profile"]:
            st.markdown(f"- {item}")
        st.markdown("### Considerations")
        for item in selected_strategy["considerations"]:
            st.markdown(f"- {item}")

    seed_cols = st.columns([2, 1])
    with seed_cols[0]:
        build_lots = st.number_input("Quick Build Lots", min_value=1, value=1, step=1, key="options_strategies_build_lots")
    with seed_cols[1]:
        seed_payload = build_strategy_seed_payload(selected_strategy, lots=int(build_lots), expiry_horizon=expiry_horizon)
        if st.button("Quick Build Strategy", key=f"options_strategies_build_{selected_strategy['name']}", use_container_width=True, disabled=seed_payload is None):
            if seed_payload:
                st.session_state["options_strategy_seed"] = seed_payload
                st.success(f"Seeded {selected_strategy['name']}. Open Strategy Builder to continue.")
            else:
                st.info("Quick Build is not available for this strategy yet, but you can still use the preview here.")
