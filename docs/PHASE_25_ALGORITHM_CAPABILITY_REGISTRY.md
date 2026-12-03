# Phase 25 — Algorithm Capability Registry Documentation

## 1. Purpose & Mission
Phase 25 establishes a canonical, evidence-aware **Algorithm Capability Registry** for the DataInsight AI platform. It provides a structured knowledge layer describing machine-learning algorithms, their family classifications, supported paradigms, task capabilities, data modality requirements, preprocessing behavior, computational profiles, interpretability methods, and documented limitations.

### Strict Phase Boundary
- **Phase 25 is purely descriptive and evidence-based.**
- Phase 25 answers: *"What capabilities, constraints, and requirements does each algorithm have?"*
- Phase 25 **DOES NOT** answer: *"Which algorithm should be used for this problem?"*
- Prohibited operations:
  - ❌ No algorithm ranking or selection
  - ❌ No recommendation or scoring (`compatibility_score`, `suitability_score`, `recommendation_score`)
  - ❌ No model training or empirical benchmark execution
  - ❌ No hyperparameter optimization or performance prediction

---

## 2. Architecture & Hierarchy

```
AlgorithmFamily (Controlled Vocabulary of 22 Families)
       ↓
AlgorithmCapabilityRecord (Canonical Identity, v1.0.0)
       ├── Paradigms & Task Capabilities
       ├── Data Modalities & Feature Support
       ├── Missing Value & Scaling Behaviors
       ├── Probabilistic & Output Characteristics
       ├── Interpretability & Explainability Compatibility
       ├── Computational & Deployment Profiles
       ├── Limitations & Contraindications
       └── Implementations (Library-Specific Overrides)
              ↓
AlgorithmEvidence & AlgorithmProvenance (Auditable Citations)
       ↓
AlgorithmConflict (Preserved Discrepancies)
       ↓
AlgorithmRegistrySnapshot (Immutable Reproducibility)
```

---

## 3. Canonical Schemas & Controlled Vocabularies

### 3.1 Base Enums (`src/ml/algorithm_registry/base_enums.py`)
- **`AlgorithmFamily`**: Exact 22 canonical families specified in Section 6 (`LINEAR_MODELS`, `TREE_BASED`, `ENSEMBLE`, `DISTANCE_BASED`, `KERNEL_METHODS`, `PROBABILISTIC`, `NAIVE_BAYES`, `NEURAL_NETWORK`, `DEEP_LEARNING`, `NEAREST_NEIGHBOR`, `CLUSTERING`, `DIMENSIONALITY_REDUCTION`, `ANOMALY_DETECTION`, `ASSOCIATION_RULES`, `TIME_SERIES`, `SEQUENCE_MODELS`, `REINFORCEMENT_LEARNING`, `GRAPH_MODELS`, `GENERATIVE_MODELS`, `SEMI_SUPERVISED`, `SELF_SUPERVISED`, `REPRESENTATION_LEARNING`).
- **`MLParadigm`**: `SUPERVISED`, `UNSUPERVISED`, `SEMI_SUPERVISED`, `SELF_SUPERVISED`, `REINFORCEMENT`, `HYBRID`, `UNKNOWN`.
- **`CapabilityState`**: `SUPPORTED`, `PARTIALLY_SUPPORTED`, `NOT_SUPPORTED`, `CONDITIONAL`, `UNKNOWN`.
- **`EvidenceStrength`**: `DIRECT`, `CORROBORATED`, `INDIRECT`, `UNVERIFIED`, `CONFLICTING`.
- **`SourceType`**: `OFFICIAL_DOCUMENTATION`, `OFFICIAL_API_DOCUMENTATION`, `OFFICIAL_LIBRARY_DOCUMENTATION`, `OFFICIAL_PAPER`, `PEER_REVIEWED_PAPER`, `IMPLEMENTATION_SOURCE`, `CURATED_REGISTRY`, `OFFLINE_FIXTURE`, etc.

### 3.2 Granular Dimensions
- **`capability_schema.py`**:
  - `ModalityCapabilities`: Native vs derived modalities (Tabular, Vector, Text, Time Series, Spatial, Image, Audio, Video).
  - `FeatureTypeCapabilities`: Numerical, categorical, ordinal, boolean, datetime, text, embedding, sparse, high-dimensional, temporal native support.
  - `PreprocessingCharacteristics`: Missing values (`NATIVE_SUPPORT`, `REQUIRES_IMPUTATION`, etc.) and scaling/normalization requirements.
  - `OutputCharacteristics`: Probabilities, calibrated probability separation, decision functions, uncertainty estimation.
  - `MultiTargetCapabilities`: Binary, multiclass, multilabel, multioutput classification, and multioutput regression.
  - `InterpretabilityCharacteristics`: Inherent interpretability, feature importance vs coefficients, causality disclaimer.
  - `ExplainabilityMethodsCompatibility`: SHAP, LIME, Permutation Importance, Partial Dependence, ICE, TreeExplainer, LinearExplainer, KernelExplainer, DeepExplainer.
  - `ComputationalCharacteristics`: Complexity Big-O bounds, parallelization, CPU/GPU metadata, incremental/online learning.
  - `DeploymentCharacteristics`: Serialization formats, deterministic inference, batch/real-time inference.
  - `RobustnessCharacteristics`: Documented outlier, noise, missing value, and scaling sensitivities.
- **`requirement_schema.py`**: Formal data, target, temporal, hardware, and hyperparameter requirements.
- **`constraint_schema.py`**: Explicit constraints and contraindications with categories and severities.
- **`limitation_schema.py`**: Known limitations and caveats.
- **`implementation_schema.py`**: `AlgorithmImplementationRecord` decoupling library-specific details (`scikit-learn`, `statsmodels`) from abstract concepts.
- **`evidence_schema.py`** & **`provenance_schema.py`**: Auditable evidence claims, source citations, and preserved conflict records.
- **`registry_schema.py`**: `AlgorithmCapabilityRecord` (version `1.0.0`), version tracking, and immutable snapshots.

---

## 4. Deterministic Seed Registry Coverage (27 Curated Algorithms)

The offline seed registry in `src/ml/algorithm_registry/seed_registry.py` comprehensively implements representative algorithms across 11 families:

1. **Linear Models**:
   - `Logistic Regression` (`ALG-SKLEARN-LOGISTIC-REGRESSION`)
   - `Linear Regression` (`ALG-SKLEARN-LINEAR-REGRESSION`)
   - `Ridge Regression` (`ALG-SKLEARN-RIDGE`)
   - `Lasso Regression` (`ALG-SKLEARN-LASSO`)
   - `Elastic Net` (`ALG-SKLEARN-ELASTICNET`)
2. **Tree-Based Models**:
   - `Decision Tree Classifier` (`ALG-SKLEARN-DECISION-TREE-CLASSIFIER`)
   - `Decision Tree Regressor` (`ALG-SKLEARN-DECISION-TREE-REGRESSOR`)
3. **Ensemble Models**:
   - `Random Forest Classifier` (`ALG-SKLEARN-RANDOM-FOREST-CLASSIFIER`)
   - `Random Forest Regressor` (`ALG-SKLEARN-RANDOM-FOREST-REGRESSOR`)
   - `Gradient Boosting Classifier` (`ALG-SKLEARN-GRADIENT-BOOSTING`)
   - `Extra Trees Classifier` (`ALG-SKLEARN-EXTRA-TREES`)
   - `Histogram Gradient Boosting Classifier` (`ALG-SKLEARN-HIST-GRADIENT-BOOSTING`)
4. **Kernel Methods**:
   - `Support Vector Classifier` (`ALG-SKLEARN-SVC`)
   - `Support Vector Regressor` (`ALG-SKLEARN-SVR`)
5. **Distance-Based / Nearest Neighbor**:
   - `K-Nearest Neighbors Classifier` (`ALG-SKLEARN-KNN`)
6. **Naive Bayes**:
   - `Gaussian Naive Bayes` (`ALG-SKLEARN-GAUSSIAN-NB`)
   - `Multinomial Naive Bayes` (`ALG-SKLEARN-MULTINOMIAL-NB`)
7. **Clustering**:
   - `K-Means Clustering` (`ALG-SKLEARN-KMEANS`)
   - `DBSCAN` (`ALG-SKLEARN-DBSCAN`)
   - `Agglomerative Clustering` (`ALG-SKLEARN-AGGLOMERATIVE`)
8. **Dimensionality Reduction**:
   - `Principal Component Analysis` (`ALG-SKLEARN-PCA`)
   - `Truncated SVD` (`ALG-SKLEARN-TRUNCATED-SVD`)
9. **Anomaly Detection**:
   - `Isolation Forest` (`ALG-SKLEARN-ISOLATION-FOREST`)
   - `Local Outlier Factor` (`ALG-SKLEARN-LOF`)
10. **Neural Networks**:
    - `Multi-layer Perceptron Classifier` (`ALG-SKLEARN-MLP-CLASSIFIER`)
    - `Multi-layer Perceptron Regressor` (`ALG-SKLEARN-MLP-REGRESSOR`)
11. **Time Series / Sequence Models**:
    - `ARIMA` (`ALG-STATS-ARIMA`)

---

## 5. Complete 15 Canonical REST API Contract

All 15 canonical endpoints (+ optional unranked search endpoint) are mounted under `/api/algorithm-registry`:

1. `GET /api/algorithm-registry`: Lists registered algorithms with presentation-only alphabetical order.
2. `GET /api/algorithm-registry/{algorithm_id}`: Retrieves complete `AlgorithmCapabilityRecord`.
3. `GET /api/algorithm-registry/{algorithm_id}/capabilities`: Retrieves capability dimensions.
4. `GET /api/algorithm-registry/{algorithm_id}/requirements`: Retrieves input and target requirements.
5. `GET /api/algorithm-registry/{algorithm_id}/constraints`: Retrieves constraints and contraindications.
6. `GET /api/algorithm-registry/{algorithm_id}/limitations`: Retrieves limitations and severities.
7. `GET /api/algorithm-registry/{algorithm_id}/implementations`: Retrieves provider implementations.
8. `GET /api/algorithm-registry/{algorithm_id}/evidence`: Retrieves empirical and literature citations.
9. `GET /api/algorithm-registry/{algorithm_id}/provenance`: Retrieves publisher and source provenance.
10. `GET /api/algorithm-registry/{algorithm_id}/versions`: Retrieves version history and metadata.
11. `GET /api/algorithm-registry/families`: Lists the 22 controlled algorithm families.
12. `GET /api/algorithm-registry/tasks`: Lists supported ML task capabilities.
13. `GET /api/algorithm-registry/modalities`: Lists supported data modalities.
14. `GET /api/algorithm-registry/snapshots`: Lists immutable registry snapshots.
15. `POST /api/algorithm-registry/refresh`: Re-seeds or updates registry and creates an immutable snapshot.
- *Optional:* `GET /api/algorithm-registry/search`: Keyword search over registry records.

---

## 6. Command Line Interface (CLI)

Implemented commands in `main.py`:
- `list-algorithms`: List algorithms with family, paradigm, and status.
- `show-algorithm`: Full details for an algorithm ID.
- `show-algorithm-capabilities`: Granular capability view.
- `show-algorithm-requirements`: Data and target requirements.
- `show-algorithm-limitations`: Known limitations and constraints.
- `show-algorithm-implementations`: Library implementations.
- `show-algorithm-evidence`: Citation traces and observed values.
- `show-algorithm-provenance`: Source and provider provenance.
- `list-algorithm-families`: Controlled family vocabulary.
- `list-algorithm-tasks`: Controlled task vocabulary.
- `list-algorithm-snapshots`: Registry snapshots.
- `refresh-algorithm-registry`: Re-seed and snapshot the registry.

---

## 7. Frontend User Interface

Added a dedicated **Algorithm Registry** module to the DataInsight AI web interface:
- **Registry Table**: Displays algorithm name, family, paradigm, tasks, modalities, registry status, and version.
- **Filter Controls**: Filter by Family, Paradigm, Task, Modality, and Registry Status.
- **Algorithm Inspector Modal**: In-depth inspection tabs covering Overview, Capabilities, Input/Target Requirements, Output Characteristics, Interpretability & Explainability, Limitations, Implementations, Evidence, and Conflict viewer.
- **Evidence & Conflict Viewer**: Transparently exposes citations, evidence strength, URLs, and unresolved conflicting claims.
- **Prohibitions Maintained**: No "Best Algorithm" badges, no recommendation scores, no rankings.

---

## 8. Epistemic Integrity & Phase Boundary Rules

- **`UNKNOWN ≠ NOT_SUPPORTED` and `UNKNOWN ≠ SUPPORTED`**: Preserved without speculative filling.
- **`CONFLICTING` Preservation**: Retains conflicting evidence claims with explicit `AlgorithmConflict` records.
- **Zero Ranking / Recommendation**: Presentation order is strictly alphabetical; zero recommendation logic exists.
- **Lineage Event**: Emits `ALGORITHM_CAPABILITIES_REGISTERED`. Never emits `ALGORITHM_SELECTED` or `ALGORITHM_RECOMMENDED`.
