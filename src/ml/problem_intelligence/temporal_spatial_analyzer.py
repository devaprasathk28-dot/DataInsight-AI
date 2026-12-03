"""
Phase 19: Temporal and Spatial Intelligence Analyzer.
Parses temporal horizons, windows, ordering constraints, and geographic/spatial levels
from natural-language user descriptions.
"""

import re
from typing import Tuple
from src.ml.problem_intelligence.problem_schema import (
    TemporalRequirement, SpatialRequirement, TemporalType, SpatialLevel
)


class TemporalSpatialAnalyzer:
    """Extracts temporal and spatial requirements."""

    @classmethod
    def analyze_temporal(cls, text: str) -> TemporalRequirement:
        low_text = text.lower()
        req = TemporalRequirement()

        # Check for temporal presence
        has_temporal = False
        t_type = TemporalType.STATIC.value
        hist_window = None
        fc_horizon = None
        freq = None

        # 1. Historical Window Patterns
        hist_match = re.search(
            r"\b(last|past|previous)\s+(\d+|several|few)?\s*(days?|weeks?|months?|years?|hours?)\b",
            low_text
        )
        if hist_match:
            hist_window = hist_match.group(0)
            has_temporal = True

        # Check general historical mention
        if not hist_window and re.search(r"\bhistorical\b", low_text):
            hist_window = "Historical data"
            has_temporal = True

        # 2. Forecast Horizon Patterns
        fc_match = re.search(
            r"\b(tomorrow('s)?|next\s+(\d+|few|several)?\s*(days?|hours?|weeks?|months?|quarters?|years?)|within\s+(\d+)\s*(days?|hours?|weeks?))\b",
            low_text
        )
        if fc_match:
            fc_horizon = fc_match.group(0)
            has_temporal = True

        # 3. Sampling frequency
        freq_match = re.search(r"\b(hourly|daily|weekly|monthly|quarterly|yearly|minute-by-minute|per second)\b", low_text)
        if freq_match:
            freq = freq_match.group(0)
            has_temporal = True

        # 4. Temporal Type Classification
        if fc_horizon or re.search(r"\bforecast(ing)?\b", low_text):
            t_type = TemporalType.FORECASTING.value
            has_temporal = True
        elif re.search(r"\breal-?time\b", low_text):
            t_type = TemporalType.REAL_TIME.value
            has_temporal = True
        elif re.search(r"\b(time-series|time series|over time)\b", low_text):
            t_type = TemporalType.TIME_SERIES.value
            has_temporal = True
        elif re.search(r"\b(sequence|sequential|trajector(y|ies))\b", low_text):
            t_type = TemporalType.SEQUENTIAL.value
            has_temporal = True
        elif re.search(r"\b(time to event|survival)\b", low_text):
            t_type = TemporalType.EVENT_TIME.value
            has_temporal = True
        elif hist_window:
            t_type = TemporalType.HISTORICAL.value

        req.has_temporal_component = has_temporal
        req.temporal_type = t_type if has_temporal else TemporalType.STATIC.value
        req.historical_window = hist_window
        req.forecast_horizon = fc_horizon
        req.sampling_frequency = freq
        req.timestamp_requirement = has_temporal
        req.time_order_required = t_type in [
            TemporalType.FORECASTING.value,
            TemporalType.TIME_SERIES.value,
            TemporalType.SEQUENTIAL.value
        ]

        return req

    @classmethod
    def analyze_spatial(cls, text: str) -> SpatialRequirement:
        low_text = text.lower()
        req = SpatialRequirement()

        # Check spatial indicators
        spatial_match = False
        level = SpatialLevel.UNKNOWN.value
        entity = None

        if re.search(r"\b(gps|coordinates|latitude|longitude|lat/long)\b", low_text):
            spatial_match = True
            level = SpatialLevel.GPS.value
            entity = "GPS Coordinates"
        elif re.search(r"\b(intersection(s)?|junction(s)?|traffic light(s)?|interchanges?)\b", low_text):
            spatial_match = True
            level = SpatialLevel.LOCATION.value
            m = re.search(r"\b(intersection(s)?|junction(s)?|traffic light(s)?)\b", low_text)
            entity = m.group(0).title()
        elif re.search(r"\b(city|cities|municipal|urban)\b", low_text):
            spatial_match = True
            level = SpatialLevel.CITY.value
            entity = "City Level"
        elif re.search(r"\b(district(s)?|count(y|ies))\b", low_text):
            spatial_match = True
            level = SpatialLevel.DISTRICT.value
            entity = "District / County"
        elif re.search(r"\b(state(s)?|province(s)?)\b", low_text):
            spatial_match = True
            level = SpatialLevel.STATE.value
            entity = "State / Province"
        elif re.search(r"\b(country|countries|nation(wide)?|national)\b", low_text):
            spatial_match = True
            level = SpatialLevel.COUNTRY.value
            entity = "Country / National"
        elif re.search(r"\b(region(s)?|regional|zone(s)?)\b", low_text):
            spatial_match = True
            level = SpatialLevel.REGION.value
            entity = "Region / Geographic Zone"
        elif re.search(r"\b(grid|cells?|spatial grid)\b", low_text):
            spatial_match = True
            level = SpatialLevel.GRID.value
            entity = "Spatial Grid"

        # Check for proper noun location mention (e.g. "in Tamil Nadu", "in California", "in New York")
        geo_name_match = re.search(r"\bin\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b", text)
        if geo_name_match:
            candidate_place = geo_name_match.group(1)
            # Filter out non-place capital phrases
            if candidate_place not in ["Supervised Learning", "Machine Learning", "Real Time", "Reinforcement Learning"]:
                spatial_match = True
                entity = candidate_place
                if level == SpatialLevel.UNKNOWN.value:
                    level = SpatialLevel.REGION.value

        req.requires_spatial_data = spatial_match
        req.spatial_level = level
        req.spatial_entity = entity

        return req
