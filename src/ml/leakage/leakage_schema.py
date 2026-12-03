from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class LeakageFinding(BaseModel):
    id: str
    vector: str
    title: str
    classification: str  # "CONFIRMED", "SUSPICIOUS", "POTENTIAL"
    feature_name: Optional[str] = None
    measured_value: str
    evidence_description: str
    remediation_recommendation: str

class LeakageReport(BaseModel):
    risk_score: float  # 0.0 to 100.0
    severity: str      # "LOW", "MODERATE", "HIGH", "CRITICAL"
    policy: str        # "inform", "warn", "block_high_risk"
    experiment_allowed: bool
    confirmed_count: int
    suspicious_count: int
    potential_count: int
    findings: List[LeakageFinding]
    recommendations: List[str]
