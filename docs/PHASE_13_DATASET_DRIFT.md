# Phase 13 Specification: Dataset Drift & Continuous Monitoring Engine

**Project**: DataInsight AI  
**Status**: Implemented & Verified  
**Date**: September 2026  
**Canonical Schema Compliance**: V1 (28 features) & V2 (60 features)  
**Database**: SQLite (`data/registry.db`) — Table: `drift_reports`  

---

## 1. Motivation & Core Statistical Principle

In enterprise machine learning systems, data distributions inevitably change over time. However, conventional monitoring tools suffer from a critical flaw: **they conflate statistical distribution change with model degradation.**

### The DataInsight AI Principle
> **Statistical Drift $\neq$ Machine Learning Degradation.**
> A statistically significant distribution shift does not mean data is corrupted, nor does it imply model failure.
> Our engine provides evidence-backed, non-causal monitoring signals ("distribution changed", "potential monitoring concern", "requires investigation") and mandates clear statistical caveats rather than false alarms.

---

## 2. Multi-Vector Drift Architecture

The engine compares a **Reference** dataset version (`DS-XXXX`) against a **Current** dataset version (`DS-YYYY`) across 8 orthogonal dimensions:

```mermaid
flowchart TD
    Ref["Reference Version (DS-XXXX)"] --> Engine["Drift Engine (src/ml/drift/)"]
    Cur["Current Version (DS-YYYY)"] --> Engine

    Engine --> Schema["1. Schema Drift (Added/Removed/Dtypes)"]
    Engine --> Numeric["2. Numerical Drift (KS Test + PSI)"]
    Engine --> Categorical["3. Categorical Drift (Chi2 / JS Div)"]
    Engine --> Missing["4. Missingness Drift (Rate Delta %)"]
    Engine --> Cardinality["5. Cardinality Drift (Unique Ratio / Explosions)"]
    Engine --> Correlation["6. Correlation Drift (abs Delta r)"]
    Engine --> Target["7. Target Drift (Class Dist / Continuous KS)"]
    Engine --> QualityRisk["8. Quality & Risk Delta (Phase 12 Snapshots)"]

    Numeric --> FDR["Benjamini-Hochberg FDR Correction"]
    Categorical --> FDR

    Schema --> Aggregator["Drift Aggregator"]
    FDR --> Aggregator
    Missing --> Aggregator
    Cardinality --> Aggregator
    Correlation --> Aggregator
    Target --> Aggregator
    QualityRisk --> Aggregator

    Aggregator --> Score["Drift Score (0–100) & Severity"]
    Aggregator --> Recs["Evidence-Based Recommendations"]
    Aggregator --> Caveats["Statistical Limitations"]
    Score --> DB[("data/registry.db<br>drift_reports")]
```

---

## 3. Statistical Testing & Metric Methodology

### 3.1 Numerical Drift
- **Primary Metric**: Kolmogorov-Smirnov 2-sample test (`scipy.stats.ks_2samp`). Tests the null hypothesis that reference and current samples are drawn from the same continuous distribution.
- **Population Stability Index (PSI)**: Evaluates shift across reference quantile bins with $10^{-4}$ epsilon smoothing.
  - $\text{PSI} < 0.10$: Minimal shift
  - $0.10 \le \text{PSI} < 0.25$: Moderate shift
  - $\text{PSI} \ge 0.25$: High distribution shift
- **Summary Deltas**: Mean delta, median delta, standard deviation delta, and interquartile range (IQR) shifts.

### 3.2 Categorical Drift
- **Primary Metric**: Chi-Square Test of Independence (`scipy.stats.chi2_contingency`) on category contingency tables when expected cell counts $\ge 5.0$.
- **Fallback Metric**: Jensen-Shannon Divergence (`scipy.spatial.distance.jensenshannon`). Bounded in $[0.0, 1.0]$.
- **Category Inventory**: Identifies `new_categories` and `disappeared_categories`.

### 3.3 Multiple Hypothesis Testing Protection (Benjamini-Hochberg FDR)
When testing dozens of features simultaneously, standard p-values produce high false discovery rates. The engine applies the Benjamini-Hochberg procedure across all feature p-values:
$$p_{(i)}^{\text{adj}} = \min\left(1.0, \frac{m}{i} \cdot p_{(i)}\right)$$
Monotonicity is strictly enforced backward. If an adjusted p-value exceeds $\alpha = 0.05$ and effect sizes (PSI/JS) are minimal, the feature status is gracefully recalibrated to `NO_DRIFT`.

### 3.4 Small Sample Protection
Features with fewer than 30 usable observations in either the reference or current dataset ($N < 30$) are assigned status **`INSUFFICIENT_DATA`** rather than assuming stability.

---

## 4. Feature Statuses & Drift Score Formulation

### Feature-Level Statuses
1. `NO_DRIFT`: No statistically significant or practical shift.
2. `LOW`: Minor shift detected ($p < 0.05$, minimal PSI/JS).
3. `MODERATE`: Statistically significant shift ($0.10 \le \text{PSI} < 0.25$ or $0.10 \le \text{JS} < 0.25$).
4. `HIGH`: Large population shift ($\text{PSI} \ge 0.25$ or $\text{JS} \ge 0.25$ or multiple new categories).
5. `CRITICAL`: Extreme divergence or schema incompatibility.
6. `INSUFFICIENT_DATA`: Usable observations below minimum threshold ($N < 30$).
7. `NOT_TESTABLE`: Uninformative or incompatible column.

### Overall 0–100 Drift Score Formulation
The composite score uses a transparent, documented weighted sum:
$$\text{Drift Score} = \sum w_i \cdot S_i$$
- **Numerical Distribution**: 25%
- **Categorical Distribution**: 20%
- **Schema Topology**: 20%
- **Correlation Structure**: 10%
- **Missingness**: 10%
- **Target Distribution**: 10% (re-normalized if target is unavailable)
- **Cardinality**: 5%

### Severity & Alert Levels
| Drift Score Range | Severity | Alert Level | Action Guidance |
| :--- | :--- | :--- | :--- |
| **0.0 – 20.0** | `LOW` | `NO_ALERT` | Distributions stable; routine monitoring. |
| **20.1 – 40.0** | `MODERATE` | `INFO` | Moderate variation; inspect top shifted features. |
| **40.1 – 70.0** | `HIGH` | `WARNING` | Significant shift; review pipeline and population source. |
| **70.1 – 100.0** | `CRITICAL` | `CRITICAL` | Major divergence; investigate data feeds before model inference. |

---

## 5. Storage & Provenance Lineage

Stored in `data/registry.db` (`drift_reports` table):
- `report_id`: Sequential identifier (`DRIFT-0001`, `DRIFT-0002`, ...).
- `reference_version_id` & `current_version_id`.
- `drift_score`, `severity`, `alert_level`, `summary`.
- JSON payloads for schema drift, feature results, correlation drift, target drift, quality change, risk change, and recommendations.
- **Lineage Links**: Bidirectional entries in `lineage_links` connecting `DS-XXXX` and `DS-YYYY` via relationship `ANALYZED_DRIFT`.

---

## 6. REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/drift/analyze` | Executes drift analysis between two version IDs or direct CSV file uploads. |
| `GET` | `/api/drift` | Lists historical drift reports with pagination (`limit`, `offset`). |
| `GET` | `/api/drift/{report_id}` | Retrieves complete deserialized drift report by ID. |

---

## 7. CLI Commands

```bash
# 1. Run drift analysis between two registered versions
python main.py analyze-drift --reference DS-0001 --current DS-0002 [--target <column>]

# 2. List historical drift reports
python main.py list-drift

# 3. View full details of a specific drift report
python main.py show-drift DRIFT-0001
```

---

## 8. React UI: "Drift Monitor" Tab

Accessible in the web dashboard navigation:
1. **Version Selector Bar**: Select Reference (`DS-XXXX`) and Current (`DS-YYYY`) versions with optional target column.
2. **Top Metric Cards**: Overall Drift Score gauge, Tested Features breakdown, Missingness/Schema delta, Correlation/Target shifts.
3. **Evidence-Based Recommendations**: Prioritized actionable guidance.
4. **Interactive Feature-Level Table**: Search, filter by status, sort by severity or p-values.
5. **Expandable Feature Evidence Drawers**: Reference vs Current descriptive stats (mean, median, std, min, max, IQR), sample counts, and specific test metrics.
6. **Mandatory Statistical Caveats Alert**: Prominently communicates statistical limitations.
7. **Historical Registry Table**: Browse and review previous drift assessments with 1-click report loading.
