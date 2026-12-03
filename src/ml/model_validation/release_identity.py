"""Phase 33: Release Identity Verification Engine.

Verifies that the deployed / candidate release artifact, dataset version, feature schema,
and environment exactly match the approved P30 selection and P32 change contract.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_validation.validation_enums import IdentityMatchStatus
from src.ml.model_validation.validation_schemas import ReleaseIdentityCheck, ReleaseContract


class ReleaseIdentityEngine:
    """Verifies component identity dimensions between approved specification and release."""

    @staticmethod
    def verify_identity(
        approved_contract: ReleaseContract,
        actual_model_version: str,
        actual_dataset_version: str,
        actual_feature_schema: List[str],
        actual_environment: Optional[Dict[str, str]] = None,
        actual_model_hash: Optional[str] = None,
        approved_model_hash: Optional[str] = None,
    ) -> List[ReleaseIdentityCheck]:
        """Runs component-by-component identity verification."""
        checks: List[ReleaseIdentityCheck] = []

        # 1. Model Version Check
        checks.append(ReleaseIdentityCheck(
            component="MODEL_VERSION",
            approved_value=approved_contract.approved_model_version,
            actual_value=actual_model_version,
            match_status=(
                IdentityMatchStatus.MATCH
                if actual_model_version == approved_contract.approved_model_version
                else IdentityMatchStatus.MISMATCH
            ),
            notes="Evaluated model semantic version tag.",
        ))

        # 2. Model Hash Integrity Check
        if approved_model_hash and actual_model_hash:
            checks.append(ReleaseIdentityCheck(
                component="MODEL_ARTIFACT_HASH",
                approved_value=approved_model_hash,
                actual_value=actual_model_hash,
                match_status=(
                    IdentityMatchStatus.MATCH
                    if actual_model_hash == approved_model_hash
                    else IdentityMatchStatus.MISMATCH
                ),
                notes="Cryptographic artifact SHA-256 integrity.",
            ))
        elif approved_model_hash or actual_model_hash:
            checks.append(ReleaseIdentityCheck(
                component="MODEL_ARTIFACT_HASH",
                approved_value=approved_model_hash or "UNKNOWN",
                actual_value=actual_model_hash or "UNKNOWN",
                match_status=IdentityMatchStatus.UNKNOWN,
                notes="One of the artifact hashes was unrecorded in metadata.",
            ))

        # 3. Dataset Version Check
        checks.append(ReleaseIdentityCheck(
            component="DATASET_VERSION",
            approved_value=approved_contract.approved_dataset_version,
            actual_value=actual_dataset_version,
            match_status=(
                IdentityMatchStatus.MATCH
                if actual_dataset_version == approved_contract.approved_dataset_version
                else IdentityMatchStatus.MISMATCH
            ),
            notes="Evaluated training/validation partition reference.",
        ))

        # 4. Feature Schema Check
        approved_set = set(approved_contract.approved_feature_schema)
        actual_set = set(actual_feature_schema)
        if approved_set == actual_set:
            schema_status = IdentityMatchStatus.MATCH
            schema_notes = "Feature columns and ordering match approved schema."
        elif actual_set.issubset(approved_set) or approved_set.issubset(actual_set):
            schema_status = IdentityMatchStatus.MISMATCH
            schema_notes = f"Schema mismatch: missing {approved_set - actual_set}, extra {actual_set - approved_set}"
        else:
            schema_status = IdentityMatchStatus.MISMATCH
            schema_notes = "Feature schemas are entirely disjoint."

        checks.append(ReleaseIdentityCheck(
            component="FEATURE_SCHEMA",
            approved_value=f"Count: {len(approved_contract.approved_feature_schema)}",
            actual_value=f"Count: {len(actual_feature_schema)}",
            match_status=schema_status,
            notes=schema_notes,
        ))

        # 5. Environment Requirements Check
        if approved_contract.environment_requirements and actual_environment:
            env_mismatches = []
            for k, v in approved_contract.environment_requirements.items():
                if actual_environment.get(k) != v:
                    env_mismatches.append(f"{k}: expected {v}, got {actual_environment.get(k)}")
            checks.append(ReleaseIdentityCheck(
                component="ENVIRONMENT",
                approved_value=str(approved_contract.environment_requirements),
                actual_value=str(actual_environment),
                match_status=IdentityMatchStatus.MATCH if not env_mismatches else IdentityMatchStatus.MISMATCH,
                notes="; ".join(env_mismatches) if env_mismatches else "All runtime environment parameters matched.",
            ))
        else:
            checks.append(ReleaseIdentityCheck(
                component="ENVIRONMENT",
                approved_value="NOT_SPECIFIED",
                actual_value="NOT_SPECIFIED",
                match_status=IdentityMatchStatus.NOT_APPLICABLE,
                notes="No environment constraints declared in contract.",
            ))

        return checks
