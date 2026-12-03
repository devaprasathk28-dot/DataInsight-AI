"""Phase 39: Immutable Crisis Snapshot Generator with Deterministic Hashing."""

import hashlib
import json
import uuid
from datetime import datetime, timezone
from src.ml.model_crisis.crisis_schemas import CrisisSnapshotRecord, CrisisRecord


class CrisisSnapshotEngine:
    """Generates immutable, reproducible SHA-256 snapshots of crisis state."""

    @staticmethod
    def create_snapshot(
        crisis_record: CrisisRecord,
        signals=None,
        assessments=None,
        context=None,
        scopes=None,
        affected_assets=None,
        affected_parties=None,
        impacts=None,
        scenarios=None,
        options=None,
        option_evaluations=None,
        tradeoffs=None,
        dependencies=None,
        constraints=None,
        assumptions=None,
        decisions=None,
        decision_authorities=None,
        decision_evidences=None,
        recommendations=None,
        executions=None,
        timeline=None,
        reviews=None,
        closure=None,
        conflicts=None,
        provenance=None,
    ) -> CrisisSnapshotRecord:
        """Constructs an immutable content-hashed crisis snapshot."""
        sig = signals or []
        asm = assessments or []
        scp = scopes or []
        ast = affected_assets or []
        pty = affected_parties or []
        imp = impacts or []
        scn = scenarios or []
        opt = options or []
        evl = option_evaluations or []
        trd = tradeoffs or []
        dep = dependencies or []
        cst = constraints or []
        asmp = assumptions or []
        dec = decisions or []
        ath = decision_authorities or []
        dev = decision_evidences or []
        rec = recommendations or []
        exe = executions or []
        tml = timeline or []
        rev = reviews or []
        cnf = conflicts or []

        payload = {
            "crisis_id": crisis_record.crisis_id,
            "crisis_record": crisis_record.model_dump(),
            "signal_count": len(sig),
            "assessment_count": len(asm),
            "option_count": len(opt),
            "decision_count": len(dec),
            "execution_count": len(exe),
            "timeline_count": len(tml),
            "review_count": len(rev),
            "conflict_count": len(cnf),
            "has_closure": closure is not None,
        }
        serialized = json.dumps(payload, sort_keys=True, default=str)
        content_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        snapshot_id = f"snp-cr-{crisis_record.crisis_id}-{content_hash[:8]}"

        return CrisisSnapshotRecord(
            snapshot_id=snapshot_id,
            crisis_id=crisis_record.crisis_id,
            fleet_id=crisis_record.fleet_id,
            crisis_record=crisis_record,
            signals=sig,
            assessments=asm,
            context=context,
            scopes=scp,
            affected_assets=ast,
            affected_parties=pty,
            impacts=imp,
            scenarios=scn,
            options=opt,
            option_evaluations=evl,
            tradeoffs=trd,
            dependencies=dep,
            constraints=cst,
            assumptions=asmp,
            decisions=dec,
            decision_authorities=ath,
            decision_evidences=dev,
            recommendations=rec,
            executions=exe,
            timeline=tml,
            reviews=rev,
            closure=closure,
            conflicts=cnf,
            provenance=provenance,
            content_hash=content_hash,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
