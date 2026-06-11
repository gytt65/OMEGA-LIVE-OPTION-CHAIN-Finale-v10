from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Omega2Decision:
    signal: str = "HOLD"
    action: str = "HOLD / NO EDGE"
    conviction_score: int = 0
    expected_edge_pct: float = 0.0
    expected_edge_abs: float = 0.0
    fair_value: float = 0.0
    market_price: float = 0.0
    option_type: str = ""
    strike: float = 0.0
    confidence_interval: Tuple[float, float] = (0.0, 0.0)
    why: str = "No structural edge."
    actionability_score: float = 0.0
    actionability_reasons: List[str] = field(default_factory=list)
    dealer_gamma_regime: str = "UNKNOWN"
    dealer_total_gex: float = 0.0
    dealer_zero_gamma_strike: float = 0.0
    dealer_cascade_score: float = 0.0
    stackelberg_score: float = 0.0
    structural_break_score: float = 0.0
    boring_regime_score: float = 1.0
    abstain: bool = True
    abstention_reason: str = "NO_EDGE"
    observed_iv: Optional[float] = None
    expected_iv: Optional[float] = None
    local_skew_curvature: float = 0.0
    term_structure_slope: float = 0.0
    hurst: float = 0.5
    hawkes_cluster: float = 0.0
    dealer_flow_state: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Omega2ScanResult:
    signal: str = "HOLD"
    action: str = "HOLD / NO EDGE"
    conviction_score: int = 0
    expected_edge_pct: float = 0.0
    expected_edge_abs: float = 0.0
    fair_value: float = 0.0
    market_price: float = 0.0
    mispricing_pct: float = 0.0
    option_type: str = ""
    strike: float = 0.0
    confidence_interval: Tuple[float, float] = (0.0, 0.0)
    why: str = "No structural edge."
    actionability_score: float = 0.0
    actionability_reasons: List[str] = field(default_factory=list)
    dealer_gamma_regime: str = "UNKNOWN"
    dealer_total_gex: float = 0.0
    dealer_zero_gamma_strike: float = 0.0
    dealer_cascade_score: float = 0.0
    stackelberg_score: float = 0.0
    structural_break_score: float = 0.0
    boring_regime_score: float = 1.0
    abstain: bool = True
    abstention_reason: str = "NO_EDGE"
    observed_iv: Optional[float] = None
    expected_iv: Optional[float] = None
    local_skew_curvature: float = 0.0
    term_structure_slope: float = 0.0
    hurst: float = 0.5
    hawkes_cluster: float = 0.0
    dealer_flow_state: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Omega2ActionMatrixRow:
    contract: str
    action: str
    conviction_score: int
    expected_edge: float
    why: str
    fair_value: float
    market: float
    signal: str
    strike: int
    option_type: str
    dealer_regime: str
    zero_gamma: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Contract": self.contract,
            "Action": self.action,
            "Conviction Score": int(self.conviction_score),
            "Expected Edge": float(self.expected_edge),
            "Why": self.why,
            "Fair Value": float(self.fair_value),
            "Market": float(self.market),
            "Signal": self.signal,
            "Strike": int(self.strike),
            "Type": self.option_type,
            "Dealer Regime": self.dealer_regime,
            "Zero Gamma": float(self.zero_gamma),
        }


@dataclass
class Omega2TabState:
    auto_data: Dict[str, Any] = field(default_factory=dict)
    auto_report: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Omega2ScanResult] = None
    scan_results: List[Tuple[str, float, Omega2ScanResult]] = field(default_factory=list)
    action_matrix: List[Omega2ActionMatrixRow] = field(default_factory=list)
    scan_reason: str = ""
    scan_ran: bool = False

    @classmethod
    def from_session(cls, session_state: Any) -> "Omega2TabState":
        action_matrix = session_state.get("omega2_action_matrix") or []
        matrix_rows: List[Omega2ActionMatrixRow] = []
        for row in action_matrix:
            if isinstance(row, Omega2ActionMatrixRow):
                matrix_rows.append(row)
            elif isinstance(row, dict):
                matrix_rows.append(
                    Omega2ActionMatrixRow(
                        contract=str(row.get("Contract", "")),
                        action=str(row.get("Action", "HOLD / NO EDGE")),
                        conviction_score=int(row.get("Conviction Score", 0) or 0),
                        expected_edge=float(row.get("Expected Edge", 0.0) or 0.0),
                        why=str(row.get("Why", "")),
                        fair_value=float(row.get("Fair Value", 0.0) or 0.0),
                        market=float(row.get("Market", 0.0) or 0.0),
                        signal=str(row.get("Signal", "HOLD")),
                        strike=int(row.get("Strike", 0) or 0),
                        option_type=str(row.get("Type", "")),
                        dealer_regime=str(row.get("Dealer Regime", "UNKNOWN")),
                        zero_gamma=float(row.get("Zero Gamma", 0.0) or 0.0),
                    )
                )

        result = session_state.get("omega2_result")
        if isinstance(result, dict):
            result = Omega2ScanResult(**result)

        return cls(
            auto_data=dict(session_state.get("omega2_auto_data") or {}),
            auto_report=dict(session_state.get("omega2_auto_report") or {}),
            result=result if isinstance(result, Omega2ScanResult) else None,
            scan_results=list(session_state.get("omega2_scan_results") or []),
            action_matrix=matrix_rows,
            scan_reason=str(session_state.get("omega2_scan_reason") or ""),
            scan_ran=bool(session_state.get("omega2_scan_ran", False)),
        )
