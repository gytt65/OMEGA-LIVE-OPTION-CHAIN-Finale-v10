import ast
from pathlib import Path


APP_PATH = Path(__file__).resolve().parents[1] / "opmAI_app.py"


def _extract_backtest_subtab_labels():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "bt_top_tabs" for target in node.targets):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "tabs":
            continue
        if not call.args or not isinstance(call.args[0], ast.List):
            continue
        return [ast.literal_eval(label) for label in call.args[0].elts]

    raise AssertionError("Could not find bt_top_tabs definition in opmAI_app.py")


def _extract_source_block(source: str, start_marker: str, end_marker: str) -> str:
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    return source[start:end]


def _extract_production_validator_block(source: str) -> str:
    start = source.index("with bt_top_tabs[2]:")
    return source[start:]


def test_backtest_workbench_includes_production_validator_tab():
    assert _extract_backtest_subtab_labels() == [
        "📊 Snapshot Backtest",
        "🚀 Pro Backtest Engine (Real/Synthetic)",
        "🏁 Production Validator",
    ]


def test_production_validator_sections_exist_in_app_source():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "Latest production validation is loaded below." in source
    assert "Production validation complete." in source
    assert "No market-tape rows were produced for this run." in source
    assert "prod_report_payload" in source
    assert "prod_report = prod_report_payload" in source
    assert "Build High-Fidelity Backtest" in source
    assert "Load Existing Artifact" in source
    assert "Artifact Status" in source
    assert "Cache Hit" in source
    assert "Build / Artifact Logs" in source
    assert "No build logs available yet." in source
    assert "Data Health" in source
    assert "Requested Interval" in source
    assert "Effective Interval" in source
    assert "Contracts Seen" in source
    assert "Contracts Selected" in source
    assert "Audit Disagreements" in source
    assert "Fill Confidence Mix" in source
    assert "Pricing Validation" in source
    assert "Window Stability" in source
    assert "Strategy Validation" in source
    assert "Promotion Decision" in source
    assert "Recommended Next Step" in source
    assert "Paper Reconciliation" in source


def test_pro_backtesting_source_labels_are_present_in_real_data_source_block():
    source = APP_PATH.read_text(encoding="utf-8")
    block = _extract_source_block(
        source,
        'with st.expander("📡 Data Sources (priority order — first success wins)", expanded=False):',
        'with st.expander("⚙️ Advanced Strategy Parameters", expanded=False):',
    )

    assert "Upstox API (primary)" in block
    assert "Angel One SmartAPI (fallback)" in block


def test_production_validator_source_labels_and_caption_are_present_in_source_block():
    source = APP_PATH.read_text(encoding="utf-8")
    block = _extract_source_block(
        source,
        'with st.expander("📡 Data Sources (Upstox primary, BhavCopy audit rail)", expanded=False):',
        'with st.expander("🧪 Paper / Live Inputs", expanded=False):',
    )

    assert "Angel One SmartAPI (optional fallback)" in block
    assert "Upstox API (required primary)" in block
    assert "NSE Bhav Copy audit rail" in block
    assert "Upstox is the formal primary historical engine" in block
    assert "Angel One may fill missing coverage and provide overlap validation" in block
    assert "BhavCopy remains the independent audit rail" in block


def test_production_validator_source_coverage_summary_labels_exist():
    source = APP_PATH.read_text(encoding="utf-8")
    block = _extract_production_validator_block(source)

    assert "Source Coverage Summary" in block
    assert "Upstox-covered days" in block
    assert "Angel One-filled days" in block
    assert "BhavCopy-filled days" in block
    assert "Overlap mismatches" in block


def test_production_validator_detailed_source_audit_table_exists():
    source = APP_PATH.read_text(encoding="utf-8")
    block = _extract_production_validator_block(source)

    assert "Detailed Source Audit" in block
    assert "fallback_source_used" in block
    assert "reason_code" in block
