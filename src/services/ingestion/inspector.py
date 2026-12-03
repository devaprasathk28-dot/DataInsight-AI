"""
Unified Schema Inspector for DataInsight AI (Phase C).
Extracts column-level data types, missingness, cardinality, sample values,
and ambiguity metrics across all dataset formats in a consistent representation.
"""

import math
from typing import List, Any, Dict, Optional, Tuple
import pandas as pd
import numpy as np

from src.services.ingestion.schemas import (
    InferredDataType,
    ColumnSchemaAssessment
)


class SchemaInspector:
    """Performs unified type inference and missingness evaluation on dataset columns."""

    @staticmethod
    def _sanitize_value(val: Any) -> Any:
        """Converts numpy / pandas specific scalar types into standard JSON-serializable python types."""
        if val is None or pd.isna(val):
            return None
        if isinstance(val, (np.integer, int)):
            return int(val)
        if isinstance(val, (np.floating, float)):
            if math.isnan(val) or math.isinf(val):
                return None
            return round(float(val), 6)
        if isinstance(val, (np.bool_, bool)):
            return bool(val)
        if isinstance(val, (pd.Timestamp, np.datetime64)):
            return str(val)
        if isinstance(val, (list, tuple)):
            return [SchemaInspector._sanitize_value(v) for v in val]
        if isinstance(val, dict):
            return {k: SchemaInspector._sanitize_value(v) for k, v in val.items()}
        return str(val)

    @classmethod
    def infer_column_type(cls, values: List[Any]) -> Tuple[InferredDataType, float, bool]:
        """
        Analyzes non-null values in a column to infer semantic data type with confidence and ambiguity flag.
        Returns:
            (inferred_type, confidence, is_ambiguous)
        """
        clean_values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v)) and not (isinstance(v, str) and v.strip() in ("", "nan", "null", "none", "NA", "N/A"))]
        
        if not clean_values:
            return InferredDataType.NULL, 1.0, False

        total_clean = len(clean_values)
        
        # 1. Check array / object
        if all(isinstance(v, (list, tuple)) for v in clean_values):
            return InferredDataType.ARRAY, 1.0, False
        if all(isinstance(v, dict) for v in clean_values):
            return InferredDataType.OBJECT, 1.0, False

        # 2. Check boolean
        bool_matches = 0
        for v in clean_values:
            if isinstance(v, bool):
                bool_matches += 1
            elif isinstance(v, str) and v.strip().lower() in ("true", "false", "1", "0", "yes", "no", "t", "f"):
                bool_matches += 1
        if bool_matches == total_clean:
            return InferredDataType.BOOLEAN, 0.95, False

        # 3. Check integer
        int_matches = 0
        for v in clean_values:
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                int_matches += 1
            elif isinstance(v, str):
                s = v.strip()
                if (s.startswith("-") and s[1:].isdigit()) or s.isdigit():
                    int_matches += 1
        if int_matches == total_clean:
            return InferredDataType.INTEGER, 0.98, False

        # 4. Check float
        float_matches = 0
        for v in clean_values:
            if isinstance(v, (float, np.floating)):
                float_matches += 1
            elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                float_matches += 1
            elif isinstance(v, str):
                try:
                    float(v.strip())
                    float_matches += 1
                except ValueError:
                    pass
        if float_matches == total_clean:
            return InferredDataType.FLOAT, 0.95, False

        # 5. Check datetime
        dt_matches = 0
        if all(isinstance(v, str) for v in clean_values):
            for v in clean_values:
                s = v.strip()
                if len(s) >= 8 and any(sep in s for sep in ("-", "/", ":", "T")):
                    try:
                        pd.to_datetime(s, errors="raise")
                        dt_matches += 1
                    except Exception:
                        pass
            if dt_matches >= max(1, int(total_clean * 0.9)):
                conf = round(dt_matches / total_clean, 2)
                return InferredDataType.DATETIME, conf, conf < 1.0

        # 6. Check categorical vs text based on cardinality
        unique_count = len(set(str(v) for v in clean_values))
        if total_clean >= 10 and unique_count <= max(5, total_clean * 0.2):
            return InferredDataType.CATEGORICAL, 0.85, False

        # Mixed types or generic text
        if (int_matches > 0 or float_matches > 0) and float_matches < total_clean:
            return InferredDataType.TEXT, 0.70, True

        return InferredDataType.TEXT, 0.90, False

    @classmethod
    def inspect_dataframe(
        cls,
        df: pd.DataFrame,
        sample_limit: int = 1000
    ) -> List[ColumnSchemaAssessment]:
        """
        Builds unified schema assessment for a pandas DataFrame.
        Works safely without copying excessively large dataframes.
        """
        sampled_df = df.head(sample_limit) if len(df) > sample_limit else df
        assessments: List[ColumnSchemaAssessment] = []

        for col_name in df.columns:
            series = sampled_df[col_name]
            raw_values = series.tolist()
            
            inferred_type, confidence, is_ambiguous = cls.infer_column_type(raw_values)
            
            null_count = int(series.isnull().sum())
            n_rows = len(series)
            null_pct = round(float(null_count / n_rows * 100), 2) if n_rows > 0 else 0.0
            
            # Extract up to 5 non-null sample values
            clean_samples = [cls._sanitize_value(v) for v in raw_values if v is not None and not pd.isna(v)][:5]

            # Calculate distinct count estimate safely (handling unhashable types like dict/list)
            try:
                distinct_est = int(series.nunique(dropna=True))
            except TypeError:
                distinct_est = len(set(str(v) for v in raw_values if v is not None and not (isinstance(v, float) and math.isnan(v))))
            
            assessments.append(ColumnSchemaAssessment(
                name=str(col_name),
                inferred_type=inferred_type,
                python_type=str(series.dtype),
                null_count=null_count,
                null_percentage=null_pct,
                sample_values=clean_samples,
                distinct_count_estimate=distinct_est,
                confidence=confidence,
                is_ambiguous=is_ambiguous,
                format_specific_metadata={"dtype": str(series.dtype)}
            ))

        return assessments
