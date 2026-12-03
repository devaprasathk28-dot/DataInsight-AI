"""Rule-based dataset-quality risk service used by the original readiness API.

This is separate from the Phase 36 model-risk registry: it reports observed
dataset-quality signals for the existing analysis workflow.
"""
class RiskService:
    @staticmethod
    def _level(value, moderate, high):
        return "High" if value >= high else "Moderate" if value >= moderate else "Low"

    @classmethod
    def evaluate_risks(cls, features):
        """Return the six legacy risk cards in their stable ordering."""
        specs = [
            ("Missing Values", "missing_percentage", 5, 15, "% missing values"),
            ("Duplicate Rows", "duplicate_percentage", 2, 10, "% duplicate rows"),
            ("Outliers", "outlier_percentage", 5, 15, "% detected outliers"),
            ("Class Imbalance", "class_imbalance", 20, 50, "imbalance percentage"),
            ("High Correlation", "max_correlation", .75, .9, "maximum correlation"),
            ("Low Variance", "zero_variance_columns", 1, 3, "zero-variance columns"),
        ]
        cards=[]
        for name,key,moderate,high,label in specs:
            value=float(features.get(key, 0) or 0)
            level=cls._level(value,moderate,high)
            cards.append({"name":name,"risk":name,"level":level,"value":value,
                          "description":f"{label}: {value:g}",
                          "recommendation":"Review and remediate before production" if level != "Low" else "Continue monitoring"})
        return cards
