import ast
from pathlib import Path


APP_PATH = Path(__file__).resolve().parents[1] / "opmAI_app.py"


def _extract_main_tab_labels():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue

        if not any(isinstance(target, ast.Name) and target.id == "main_tabs" for target in node.targets):
            continue

        call = node.value
        if not isinstance(call, ast.Call):
            continue
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "tabs":
            continue
        if not call.args or not isinstance(call.args[0], ast.List):
            continue

        return [ast.literal_eval(label) for label in call.args[0].elts]

    raise AssertionError("Could not find the main Streamlit tab definition in opmAI_app.py")


def test_main_navigation_tab_order_matches_requested_layout():
    assert _extract_main_tab_labels() == [
        "🏠 Dashboard",
        "📊 Analyzer",
        "🔀 Strategy Builder",
        "🧩 Options Strategies",
        "🔍 Scanner",
        "🌐 Multi-Expiry",
        "🇺🇸 American Pricer",
        "⚛ TVR Model",
        "🧿 NIRV Model",
        "🧠 OMEGA",
        "🚀 OMEGA 2.0",
        "🌌 NOVA Architecture",
        "💵 Paper Trade",
        "📈 Positions",
        "📄 Journal",
        "🔔 Alerts",
        "📅 Events",
        "📉 IV Analysis",
        "🤖 AI Assistant",
        "🎯 AI Picks",
        "🔬 Backtest",
        "🔮 Predictive",
        "📤 Export",
    ]
