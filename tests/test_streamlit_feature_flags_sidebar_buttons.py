import ast
from pathlib import Path


def _get_str_constant(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def test_feature_flag_profile_buttons_do_not_use_explicit_keys():
    """
    Streamlit throws StreamlitDuplicateElementKey if a widget key is registered twice
    within a single script run. We avoid explicit keys for the feature-flag profile
    buttons in the sidebar expander and let Streamlit compute stable IDs.
    """
    app_path = Path(__file__).resolve().parents[1] / "opmAI_app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_v6_feature_flags_from_sidebar":
            fn = node
            break
    assert fn is not None, "Expected _apply_v6_feature_flags_from_sidebar() to exist"

    targets = {"Baseline", "MacBook Profile", "Max Accuracy", "Max Results"}
    seen = set()
    saw_ff_box_columns = False
    saw_st_columns = False

    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue

        # Ensure columns layout is created off the expander container, not the global st.
        if isinstance(node.func, ast.Attribute) and node.func.attr == "columns":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "_ff_box":
                saw_ff_box_columns = True
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "st":
                saw_st_columns = True

        # Match st.button("Label", ...)
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "button"):
            continue
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "st"):
            continue
        if not node.args:
            continue

        label = _get_str_constant(node.args[0])
        if label not in targets:
            continue

        seen.add(label)
        assert all(kw.arg != "key" for kw in node.keywords), f"{label!r} button should not pass key="

    assert seen == targets, f"Expected to find all target buttons; saw {seen}"
    assert saw_ff_box_columns, "Expected expander container (_ff_box) to be used for columns layout"
    assert not saw_st_columns, "Expected to avoid st.columns(...) inside the expander (use _ff_box.columns instead)"
