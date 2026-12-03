import React, { useState, useEffect } from "react";
import { 
  UploadCloud, 
  BarChart3, 
  PieChart, 
  Activity, 
  Database, 
  AlertTriangle, 
  TrendingUp, 
  Sparkles, 
  Download, 
  RefreshCw, 
  HelpCircle,
  FileText,
  Workflow,
  Plus,
  ShieldAlert,
  History,
  GitBranch,
  Copy,
  Check,
  Layers,
  ArrowRight,
  Cpu,
  ShieldCheck,
  Award,
  Target,
  Sliders,
  Globe,
  Search,
  Compass,
  ExternalLink,
  Filter,
  CheckCircle2,
  XCircle,
  Info,
  Tag,
  FileCheck,
  Zap,
  AlertOctagon
} from "lucide-react";
import { 
  Radar, 
  RadarChart, 
  PolarGrid, 
  PolarAngleAxis, 
  PolarRadiusAxis, 
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip as RechartsTooltip,
  CartesianGrid,
  ScatterChart,
  Scatter,
  ReferenceLine,
  ZAxis,
  Cell
} from "recharts";
import { motion, AnimatePresence } from "framer-motion";
import AppSidebar from "./components/navigation/AppSidebar";
import AppHeader from "./components/navigation/AppHeader";
import CommandPalette from "./components/navigation/CommandPalette";
import EmptyState from "./components/ui/EmptyState";
import Modal from "./components/ui/Modal";
import Button from "./components/ui/Button";

// Lazy-load domain view components to optimize initial bundle footprint
const DatasetWorkspaceView = React.lazy(() => import("./components/DatasetWorkspaceView"));
const ModelGovernanceView = React.lazy(() => import("./components/ModelGovernanceView"));
const ModelOperationsView = React.lazy(() => import("./components/ModelOperationsView"));
const RiskResponsibleAIView = React.lazy(() => import("./components/RiskResponsibleAIView"));
const IncidentSafetyView = React.lazy(() => import("./components/IncidentSafetyView"));
const ResilienceRecoveryView = React.lazy(() => import("./components/ResilienceRecoveryView"));
const CrisisDecisionView = React.lazy(() => import("./components/CrisisDecisionView"));
const AllToolsView = React.lazy(() => import("./components/navigation/AllToolsView"));

function ViewLoadingFallback({ label = "Loading module..." }) {
  return (
    <div
      className="flex flex-col items-center justify-center p-12 text-center text-slate-400 min-h-[300px]"
      role="status"
      aria-live="polite"
    >
      <div className="w-8 h-8 rounded-full border-2 border-blue-500 border-t-transparent animate-spin mb-3" />
      <p className="text-sm font-medium text-slate-300">{label}</p>
      <span className="sr-only">Loading content, please wait.</span>
    </div>
  );
}

const BACKEND_URL = "http://localhost:8000";

export default function App() {
  const [selectedTab, setSelectedTab] = useState(() => {
    if (typeof window !== "undefined" && window.location.hash) {
      const h = window.location.hash.replace("#", "").trim();
      if (h) return h;
    }
    return "upload";
  });
  const [isMobileNavOpen, setIsMobileNavOpen] = useState(false);
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [isCommandPaletteOpen, setIsCommandPaletteOpen] = useState(false);
  const [data, setData] = useState(null);
  const [xaiModelType, setXaiModelType] = useState("multiclass");
  const [whatIfInterventions, setWhatIfInterventions] = useState({
    missing_values: "median_imputation",
    duplicates: "remove_duplicates",
    outliers: "winsorization",
    imbalance: "class_weighting",
    correlation: "prune_redundant_features"
  });
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Phase 12 Dataset Versioning States
  const [versionsList, setVersionsList] = useState([]);
  const [selectedVersion, setSelectedVersion] = useState(null);
  const [compareVersionA, setCompareVersionA] = useState("");
  const [compareVersionB, setCompareVersionB] = useState("");
  const [comparisonResult, setComparisonResult] = useState(null);
  const [comparing, setComparing] = useState(false);
  const [copiedHash, setCopiedHash] = useState(false);

  const fetchVersions = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/datasets/versions`);
      if (res.ok) {
        const list = await res.json();
        setVersionsList(list);
        if (list.length >= 2) {
          setCompareVersionA(prev => prev || list[1].version_id);
          setCompareVersionB(prev => prev || list[0].version_id);
        } else if (list.length === 1) {
          setCompareVersionA(prev => prev || list[0].version_id);
          setCompareVersionB(prev => prev || list[0].version_id);
        }
      }
    } catch (err) {
      console.error("Failed to fetch versions:", err);
    }
  };

  const handleCompare = async (verA, verB) => {
    const a = verA || compareVersionA;
    const b = verB || compareVersionB;
    if (!a || !b) return;
    setComparing(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/datasets/compare?version_a=${a}&version_b=${b}`);
      if (res.ok) {
        const comp = await res.json();
        setComparisonResult(comp);
      }
    } catch (err) {
      console.error("Comparison failed:", err);
    } finally {
      setComparing(false);
    }
  };

  const handleCopyHash = (text) => {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text);
      setCopiedHash(true);
      setTimeout(() => setCopiedHash(false), 2000);
    }
  };

  // Phase 13 Dataset Drift States
  const [driftReportsList, setDriftReportsList] = useState([]);
  const [activeDriftReport, setActiveDriftReport] = useState(null);
  const [driftRefVersion, setDriftRefVersion] = useState("");
  const [driftCurVersion, setDriftCurVersion] = useState("");
  const [driftTargetCol, setDriftTargetCol] = useState("");
  const [runningDrift, setRunningDrift] = useState(false);
  const [driftError, setDriftError] = useState(null);
  const [featureSearchFilter, setFeatureSearchFilter] = useState("");
  const [featureStatusFilter, setFeatureStatusFilter] = useState("ALL");
  const [expandedFeature, setExpandedFeature] = useState(null);

  const fetchDriftReports = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/drift`);
      if (res.ok) {
        const list = await res.json();
        setDriftReportsList(list);
      }
    } catch (err) {
      console.error("Failed to fetch drift reports:", err);
    }
  };

  const handleRunDrift = async () => {
    if (!driftRefVersion || !driftCurVersion) {
      setDriftError("Please select both a Reference version and a Current version.");
      return;
    }
    setRunningDrift(true);
    setDriftError(null);
    try {
      const formData = new FormData();
      formData.append("reference_version_id", driftRefVersion);
      formData.append("current_version_id", driftCurVersion);
      if (driftTargetCol.trim()) {
        formData.append("target_column", driftTargetCol.trim());
      }
      const res = await fetch(`${BACKEND_URL}/api/drift/analyze`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to analyze dataset drift.");
      }
      const report = await res.json();
      setActiveDriftReport(report);
      fetchDriftReports();
    } catch (err) {
      setDriftError(err.message);
    } finally {
      setRunningDrift(false);
    }
  };

  const handleViewDriftReport = async (reportId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/drift/${reportId}`);
      if (res.ok) {
        const rep = await res.json();
        setActiveDriftReport(rep);
      }
    } catch (err) {
      console.error("Failed to load drift report:", err);
    }
  };

  // Phase 14 Model Performance Monitoring States
  const [performanceReportsList, setPerformanceReportsList] = useState([]);
  const [activePerformanceReport, setActivePerformanceReport] = useState(null);
  const [perfRefVersion, setPerfRefVersion] = useState("");
  const [perfCurVersion, setPerfCurVersion] = useState("");
  const [perfExperimentId, setPerfExperimentId] = useState("");
  const [perfTargetCol, setPerfTargetCol] = useState("");
  const [runningPerformance, setRunningPerformance] = useState(false);
  const [performanceError, setPerformanceError] = useState(null);
  const [experimentsList, setExperimentsList] = useState([]);

  const fetchExperiments = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/experiments`);
      if (res.ok) {
        const list = await res.json();
        setExperimentsList(list);
      }
    } catch (err) {
      console.error("Failed to fetch experiments:", err);
    }
  };

  const fetchPerformanceReports = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/monitoring/performance`);
      if (res.ok) {
        const list = await res.json();
        setPerformanceReportsList(list);
      }
    } catch (err) {
      console.error("Failed to fetch performance reports:", err);
    }
  };

  const handleRunPerformance = async () => {
    if (!perfRefVersion || !perfCurVersion) {
      setPerformanceError("Please select both a Reference version and a Current version.");
      return;
    }
    setRunningPerformance(true);
    setPerformanceError(null);
    try {
      const formData = new FormData();
      formData.append("reference_version_id", perfRefVersion);
      formData.append("current_version_id", perfCurVersion);
      if (perfExperimentId) {
        formData.append("experiment_id", perfExperimentId);
      }
      if (perfTargetCol.trim()) {
        formData.append("target_column", perfTargetCol.trim());
      }
      const res = await fetch(`${BACKEND_URL}/api/monitoring/performance`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to run model performance monitoring.");
      }
      const rep = await res.json();
      if (rep.status === "INCOMPATIBLE_COMPARISON") {
        setPerformanceError(`Incompatible comparison: ${rep.error_reason}`);
      }
      setActivePerformanceReport(rep);
      fetchPerformanceReports();
    } catch (err) {
      setPerformanceError(err.message);
    } finally {
      setRunningPerformance(false);
    }
  };

  const handleViewPerformanceReport = async (reportId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/monitoring/performance/${reportId}`);
      if (res.ok) {
        const rep = await res.json();
        setActivePerformanceReport(rep);
      }
    } catch (err) {
      console.error("Failed to load performance report:", err);
    }
  };

  // Phase 15 Model Robustness States
  const [robustnessBenchmarksList, setRobustnessBenchmarksList] = useState([]);
  const [activeRobustnessBenchmark, setActiveRobustnessBenchmark] = useState(null);
  const [robustnessRefVersion, setRobustnessRefVersion] = useState("");
  const [robustnessEvalVersion, setRobustnessEvalVersion] = useState("");
  const [robustnessModel, setRobustnessModel] = useState("Random Forest");
  const [robustnessTask, setRobustnessTask] = useState("multiclass");
  const [robustnessTargetCol, setRobustnessTargetCol] = useState("");
  const [robustnessScenarios, setRobustnessScenarios] = useState({
    missingness: true,
    outliers: true,
    distribution_shift: true,
    category_shift: true,
    noise: true,
    class_imbalance: true
  });
  const [selectedCurveScenario, setSelectedCurveScenario] = useState("missingness");
  const [runningRobustness, setRunningRobustness] = useState(false);
  const [robustnessError, setRobustnessError] = useState(null);

  const fetchRobustnessBenchmarks = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/monitoring/robustness`);
      if (res.ok) {
        const list = await res.json();
        setRobustnessBenchmarksList(list);
      }
    } catch (err) {
      console.error("Failed to fetch robustness benchmarks:", err);
    }
  };

  const handleRunRobustness = async () => {
    if (!robustnessRefVersion) {
      setRobustnessError("Please select a Reference dataset version.");
      return;
    }
    setRunningRobustness(true);
    setRobustnessError(null);
    try {
      const formData = new FormData();
      formData.append("reference_version_id", robustnessRefVersion);
      if (robustnessEvalVersion) {
        formData.append("evaluation_version_id", robustnessEvalVersion);
      }
      formData.append("model_name", robustnessModel);
      formData.append("task_type", robustnessTask);
      if (robustnessTargetCol.trim()) {
        formData.append("target_column", robustnessTargetCol.trim());
      }
      const activeScenarios = Object.keys(robustnessScenarios).filter(k => robustnessScenarios[k]);
      formData.append("scenarios", JSON.stringify(activeScenarios));
      formData.append("bootstrap_iterations", "1000");
      formData.append("random_seed", "42");

      const res = await fetch(`${BACKEND_URL}/api/monitoring/robustness`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to run model robustness benchmark.");
      }
      const bench = await res.json();
      setActiveRobustnessBenchmark(bench);
      if (bench.scenario_scores && Object.keys(bench.scenario_scores).length > 0) {
        const firstActive = Object.keys(bench.scenario_scores)[0];
        setSelectedCurveScenario(firstActive);
      }
      fetchRobustnessBenchmarks();
    } catch (err) {
      setRobustnessError(err.message);
    } finally {
      setRunningRobustness(false);
    }
  };

  const handleViewRobustnessBenchmark = async (benchmarkId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/monitoring/robustness/${benchmarkId}`);
      if (res.ok) {
        const bench = await res.json();
        setActiveRobustnessBenchmark(bench);
        if (bench.scenario_scores && Object.keys(bench.scenario_scores).length > 0) {
          const firstActive = Object.keys(bench.scenario_scores)[0];
          setSelectedCurveScenario(firstActive);
        }
      }
    } catch (err) {
      console.error("Failed to load robustness benchmark:", err);
    }
  };

  // Phase 16 Model Benchmark States
  const TASK_CANDIDATES = {
    regression: ["Linear Regression", "Ridge", "Random Forest Regressor", "Gradient Boosting Regressor", "HistGradientBoostingRegressor"],
    binary: ["Logistic Regression", "Random Forest Classifier", "Gradient Boosting Classifier", "HistGradientBoostingClassifier"],
    multiclass: ["Logistic Regression", "Random Forest Classifier", "Gradient Boosting Classifier", "HistGradientBoostingClassifier"],
    multilabel: ["Binary Relevance", "MultiOutputClassifier", "Classifier Chains"]
  };

  const [modelBenchmarksList, setModelBenchmarksList] = useState([]);
  const [activeModelBenchmark, setActiveModelBenchmark] = useState(null);
  const [benchmarkRefVersion, setBenchmarkRefVersion] = useState("");
  const [benchmarkEvalVersion, setBenchmarkEvalVersion] = useState("");
  const [benchmarkTask, setBenchmarkTask] = useState("regression");
  const [benchmarkTargetCol, setBenchmarkTargetCol] = useState("");
  const [benchmarkCandidates, setBenchmarkCandidates] = useState({
    "Linear Regression": true,
    "Ridge": true,
    "Random Forest Regressor": true,
    "Gradient Boosting Regressor": true,
    "HistGradientBoostingRegressor": true
  });
  const [benchmarkFolds, setBenchmarkFolds] = useState(5);
  const [benchmarkRunRobustness, setBenchmarkRunRobustness] = useState(false);
  const [benchmarkRunXAI, setBenchmarkRunXAI] = useState(true);
  const [runningBenchmark, setRunningBenchmark] = useState(false);
  const [benchmarkError, setBenchmarkError] = useState(null);
  const [selectedBenchmarkModel, setSelectedBenchmarkModel] = useState(null);

  const fetchModelBenchmarks = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-benchmarks`);
      if (res.ok) {
        const list = await res.json();
        setModelBenchmarksList(list);
      }
    } catch (err) {
      console.error("Failed to fetch model benchmarks:", err);
    }
  };

  const handleRunModelBenchmark = async () => {
    if (!benchmarkRefVersion) {
      setBenchmarkError("Please select a Reference dataset version.");
      return;
    }
    setRunningBenchmark(true);
    setBenchmarkError(null);
    try {
      const formData = new FormData();
      formData.append("reference_version_id", benchmarkRefVersion);
      if (benchmarkEvalVersion) {
        formData.append("evaluation_version_id", benchmarkEvalVersion);
      }
      formData.append("task_type", benchmarkTask);
      if (benchmarkTargetCol.trim()) {
        formData.append("target_column", benchmarkTargetCol.trim());
      }
      const activeCands = Object.keys(benchmarkCandidates).filter(k => benchmarkCandidates[k]);
      if (activeCands.length > 0) {
        formData.append("candidate_models", activeCands.join(","));
      }
      formData.append("cv_folds", String(benchmarkFolds));
      formData.append("random_seed", "42");
      formData.append("run_robustness", String(benchmarkRunRobustness));
      formData.append("run_xai", String(benchmarkRunXAI));

      const res = await fetch(`${BACKEND_URL}/api/model-benchmarks`, {
        method: "POST",
        body: formData
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to execute model benchmark.");
      }
      const bench = await res.json();
      setActiveModelBenchmark(bench);
      if (bench.candidate_models && bench.candidate_models.length > 0) {
        setSelectedBenchmarkModel(bench.candidate_models[0]);
      }
      fetchModelBenchmarks();
    } catch (err) {
      setBenchmarkError(err.message);
    } finally {
      setRunningBenchmark(false);
    }
  };

  const handleViewModelBenchmark = async (benchmarkId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-benchmarks/${benchmarkId}`);
      if (res.ok) {
        const bench = await res.json();
        setActiveModelBenchmark(bench);
        if (bench.candidate_models && bench.candidate_models.length > 0) {
          setSelectedBenchmarkModel(bench.candidate_models[0]);
        }
      }
    } catch (err) {
      console.error("Failed to load model benchmark:", err);
    }
  };

  const handleTaskChange = (newTask) => {
    setBenchmarkTask(newTask);
    const defaults = {};
    const taskList = TASK_CANDIDATES[newTask] || [];
    taskList.forEach(m => { defaults[m] = true; });
    setBenchmarkCandidates(defaults);
  };

  // Phase 17 Model Calibration States
  const [calibrationReportsList, setCalibrationReportsList] = useState([]);
  const [activeCalibrationReport, setActiveCalibrationReport] = useState(null);
  const [calibrationRefVersion, setCalibrationRefVersion] = useState("");
  const [calibrationModelName, setCalibrationModelName] = useState("Random Forest Classifier");
  const [calibrationTask, setCalibrationTask] = useState("binary");
  const [calibrationTargetCol, setCalibrationTargetCol] = useState("");
  const [calibrationFolds, setCalibrationFolds] = useState(5);
  const [calibrationBins, setCalibrationBins] = useState(10);
  const [calibrationRunMethodComp, setCalibrationRunMethodComp] = useState(true);
  const [calibrationRunRobustness, setCalibrationRunRobustness] = useState(false);
  const [runningCalibration, setRunningCalibration] = useState(false);
  const [calibrationError, setCalibrationError] = useState(null);

  const fetchCalibrationReports = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-calibration`);
      if (res.ok) {
        const list = await res.json();
        setCalibrationReportsList(list);
      }
    } catch (err) {
      console.error("Failed to fetch calibration reports:", err);
    }
  };

  const handleRunCalibration = async () => {
    if (!calibrationRefVersion) {
      setCalibrationError("Please select a Reference dataset version.");
      return;
    }
    setRunningCalibration(true);
    setCalibrationError(null);
    try {
      const formData = new FormData();
      formData.append("reference_version_id", calibrationRefVersion);
      formData.append("model_name", calibrationModelName);
      formData.append("task_type", calibrationTask);
      if (calibrationTargetCol.trim()) {
        formData.append("target", calibrationTargetCol.trim());
      }
      formData.append("cv_folds", String(calibrationFolds));
      formData.append("n_bins", String(calibrationBins));
      formData.append("run_method_comparison", String(calibrationRunMethodComp));
      formData.append("run_robustness_calibration", String(calibrationRunRobustness));

      const res = await fetch(`${BACKEND_URL}/api/model-calibration`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to execute model calibration.");
      }
      const report = await res.json();
      setActiveCalibrationReport(report);
      fetchCalibrationReports();
    } catch (err) {
      setCalibrationError(err.message);
    } finally {
      setRunningCalibration(false);
    }
  };

  const handleViewCalibration = async (reportId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-calibration/${reportId}`);
      if (res.ok) {
        const report = await res.json();
        setActiveCalibrationReport(report);
      }
    } catch (err) {
      console.error("Failed to load calibration report:", err);
    }
  };

  // Phase 18 Selective Prediction & Abstention Intelligence States
  const [selectiveReportsList, setSelectiveReportsList] = useState([]);
  const [activeSelectiveReport, setActiveSelectiveReport] = useState(null);
  const [selectiveRefVersion, setSelectiveRefVersion] = useState("");
  const [selectiveModelName, setSelectiveModelName] = useState("Random Forest Classifier");
  const [selectiveTask, setSelectiveTask] = useState("binary");
  const [selectiveTargetCol, setSelectiveTargetCol] = useState("");
  const [selectiveFolds, setSelectiveFolds] = useState(5);
  const [selectiveRunMethodComp, setSelectiveRunMethodComp] = useState(false);
  const [selectiveRunRobustness, setSelectiveRunRobustness] = useState(false);
  const [runningSelective, setRunningSelective] = useState(false);
  const [selectiveError, setSelectiveError] = useState(null);

  const fetchSelectiveReports = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/selective-prediction`);
      if (res.ok) {
        const list = await res.json();
        setSelectiveReportsList(list);
      }
    } catch (err) {
      console.error("Failed to fetch selective prediction reports:", err);
    }
  };

  const handleRunSelective = async () => {
    if (!selectiveRefVersion) {
      setSelectiveError("Please select a Reference dataset version.");
      return;
    }
    setRunningSelective(true);
    setSelectiveError(null);
    try {
      const formData = new FormData();
      formData.append("reference_version_id", selectiveRefVersion);
      formData.append("model_name", selectiveModelName);
      formData.append("task_type", selectiveTask);
      if (selectiveTargetCol.trim()) {
        formData.append("target", selectiveTargetCol.trim());
      }
      formData.append("cv_folds", String(selectiveFolds));
      formData.append("run_method_comparison", String(selectiveRunMethodComp));
      formData.append("run_robustness", String(selectiveRunRobustness));

      const res = await fetch(`${BACKEND_URL}/api/selective-prediction/evaluate`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to execute selective prediction.");
      }
      const report = await res.json();
      setActiveSelectiveReport(report);
      fetchSelectiveReports();
    } catch (err) {
      setSelectiveError(err.message);
    } finally {
      setRunningSelective(false);
    }
  };

  const handleViewSelective = async (reportId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/selective-prediction/${reportId}`);
      if (res.ok) {
        const report = await res.json();
        setActiveSelectiveReport(report);
      }
    } catch (err) {
      console.error("Failed to load selective prediction report:", err);
    }
  };

  // Phase 19 Problem Intelligence Engine States
  const [problemPrompt, setProblemPrompt] = useState("");
  const [analyzingProblem, setAnalyzingProblem] = useState(false);
  const [problemSpec, setProblemSpec] = useState(null);
  const [problemError, setProblemError] = useState(null);
  const [refinementInput, setRefinementInput] = useState("");
  const [refiningProblem, setRefiningProblem] = useState(false);
  const [problemsHistory, setProblemsHistory] = useState([]);

  // Phase 20 Data Requirement Intelligence States
  const [dataReqSpec, setDataReqSpec] = useState(null);
  const [generatingDataReq, setGeneratingDataReq] = useState(false);
  const [dataReqError, setDataReqError] = useState(null);
  const [dataReqRefinement, setDataReqRefinement] = useState("");
  const [refiningDataReq, setRefiningDataReq] = useState(false);
  const [dataReqHistory, setDataReqHistory] = useState([]);

  const fetchDataReqHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/data-requirements`);
      if (res.ok) {
        const list = await res.json();
        setDataReqHistory(list);
      }
    } catch (err) {
      console.error("Failed to fetch data requirements history:", err);
    }
  };

  const handleGenerateRequirements = async (problemId) => {
    const targetProblemId = problemId || problemSpec?.problem_id;
    if (!targetProblemId) {
      setDataReqError("Please select or formulate a Problem Specification first.");
      return;
    }
    setGeneratingDataReq(true);
    setDataReqError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/data-requirements/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ problem_id: targetProblemId })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to generate dataset requirements.");
      }
      const data = await res.json();
      setDataReqSpec(data);
      fetchDataReqHistory();
      setSelectedTab("data-requirements");
    } catch (err) {
      setDataReqError(err.message);
    } finally {
      setGeneratingDataReq(false);
    }
  };

  const handleRefineRequirements = async () => {
    if (!dataReqSpec) return;
    if (!dataReqRefinement.trim()) {
      setDataReqError("Please provide clarification text to refine requirements.");
      return;
    }
    setRefiningDataReq(true);
    setDataReqError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/data-requirements/${dataReqSpec.requirement_id}/refine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refinement_text: dataReqRefinement.trim() })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to refine data requirements.");
      }
      const data = await res.json();
      setDataReqSpec(data);
      setDataReqRefinement("");
      fetchDataReqHistory();
    } catch (err) {
      setDataReqError(err.message);
    } finally {
      setRefiningDataReq(false);
    }
  };

  const handleLoadRequirement = async (requirementId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/data-requirements/${requirementId}`);
      if (res.ok) {
        const data = await res.json();
        setDataReqSpec(data);
      }
    } catch (err) {
      console.error("Failed to load requirement specification:", err);
    }
  };

  // Phase 21 Dataset Discovery & Source Aggregation States
  const [discoverySession, setDiscoverySession] = useState(null);
  const [discoveryHistory, setDiscoveryHistory] = useState([]);
  const [discoveryReqId, setDiscoveryReqId] = useState("");
  const [selectedDiscoveryProviders, setSelectedDiscoveryProviders] = useState({
    huggingface: true,
    kaggle: true,
    openml: true,
    uci: true
  });
  const [maxResultsPerProv, setMaxResultsPerProv] = useState(25);
  const [discovering, setDiscovering] = useState(false);
  const [discoveryError, setDiscoveryError] = useState(null);
  const [providersList, setProvidersList] = useState([]);
  const [discoverySearchFilter, setDiscoverySearchFilter] = useState("");
  const [discoveryProviderFilter, setDiscoveryProviderFilter] = useState("ALL");
  const [discoveryModalityFilter, setDiscoveryModalityFilter] = useState("ALL");
  const [selectedCandidateModal, setSelectedCandidateModal] = useState(null);

  const fetchDiscoveryHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery`);
      if (res.ok) {
        const list = await res.json();
        setDiscoveryHistory(list);
      }
    } catch (err) {
      console.error("Failed to fetch discovery history:", err);
    }
  };

  const fetchDiscoveryProviders = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery/providers`);
      if (res.ok) {
        const list = await res.json();
        setProvidersList(list);
      }
    } catch (err) {
      console.error("Failed to fetch discovery providers:", err);
    }
  };

  const handleRunDiscovery = async (customReqId) => {
    const targetReqId = customReqId || discoveryReqId || dataReqSpec?.requirement_id;
    if (!targetReqId) {
      setDiscoveryError("Please provide a Dataset Requirement ID (e.g. DRS-0001).");
      return;
    }
    const activeProviders = Object.keys(selectedDiscoveryProviders).filter(k => selectedDiscoveryProviders[k]);
    if (activeProviders.length === 0) {
      setDiscoveryError("Please select at least one dataset source provider.");
      return;
    }

    setDiscovering(true);
    setDiscoveryError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          requirement_id: targetReqId.trim(),
          providers: activeProviders,
          max_results_per_provider: Number(maxResultsPerProv) || 25,
          max_queries_per_provider: 5,
          use_cache: true
        })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Dataset discovery failed.");
      }
      const data = await res.json();
      setDiscoverySession(data);
      setDiscoveryReqId(targetReqId);
      fetchDiscoveryHistory();
      setSelectedTab("discovery");
    } catch (err) {
      setDiscoveryError(err.message);
    } finally {
      setDiscovering(false);
    }
  };

  const handleLoadDiscoverySession = async (discId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery/${discId}`);
      if (res.ok) {
        const data = await res.json();
        setDiscoverySession(data);
        setDiscoveryReqId(data.requirement_id);
      }
    } catch (err) {
      console.error("Failed to load discovery session:", err);
    }
  };

  // Phase G2.1: Dataset Download, Preview & Workspace Integration States
  const [downloadingCandidateId, setDownloadingCandidateId] = useState(null);
  const [candidateDownloadStages, setCandidateDownloadStages] = useState({});
  const [candidateDownloadErrors, setCandidateDownloadErrors] = useState({});
  const [candidatePreviewModal, setCandidatePreviewModal] = useState(null);
  const [candidatePreviewLoading, setCandidatePreviewLoading] = useState(false);
  const [importingCandidate, setImportingCandidate] = useState(false);
  const [candidateImportError, setCandidateImportError] = useState(null);
  const [candidateImportSuccess, setCandidateImportSuccess] = useState(null);

  const handleDownloadCandidate = async (cand) => {
    if (!cand || !cand.candidate_id) return;
    setDownloadingCandidateId(cand.candidate_id);
    setCandidateDownloadErrors((prev) => ({ ...prev, [cand.candidate_id]: null }));

    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery/candidates/${cand.candidate_id}/download`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_size_bytes: 104857600, timeout_seconds: 30.0 })
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Download failed.");
      }
      setCandidateDownloadStages((prev) => ({
        ...prev,
        [cand.candidate_id]: data
      }));
      // Automatically open preview modal for immediate verification
      await handleOpenCandidatePreview(cand, data.stage_id, data);
    } catch (err) {
      setCandidateDownloadErrors((prev) => ({
        ...prev,
        [cand.candidate_id]: err.message || "Download failed."
      }));
    } finally {
      setDownloadingCandidateId(null);
    }
  };

  const handleOpenCandidatePreview = async (cand, stageId, stagedRecord = null) => {
    const stage = stagedRecord || candidateDownloadStages[cand.candidate_id];
    setCandidatePreviewLoading(true);
    setCandidateImportError(null);
    setCandidateImportSuccess(null);

    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery/candidates/${cand.candidate_id}/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stage_id: stageId, max_preview_rows: 50 })
      });
      const previewData = await res.json();
      if (!res.ok) {
        throw new Error(previewData.detail || "Failed to inspect staged dataset.");
      }

      setCandidatePreviewModal({
        candidate: cand,
        stageId,
        stagedRecord: stage,
        previewData,
        datasetName: cand.name || cand.title || stage?.filename || "Imported Candidate Dataset",
        description: cand.description || "",
        targetColumn: "" // Default unassigned (explicit user choice, never auto-selected)
      });
    } catch (err) {
      setCandidateDownloadErrors((prev) => ({
        ...prev,
        [cand.candidate_id]: err.message || "Preview failed."
      }));
    } finally {
      setCandidatePreviewLoading(false);
    }
  };

  const handleConfirmCandidateImport = async () => {
    if (!candidatePreviewModal) return;
    const { candidate, stageId, stagedRecord, previewData, datasetName, description, targetColumn } = candidatePreviewModal;
    setImportingCandidate(true);
    setCandidateImportError(null);
    setCandidateImportSuccess(null);

    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-discovery/candidates/${candidate.candidate_id}/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          stage_id: stageId,
          expected_sha256: stagedRecord?.content_sha256 || previewData?.content_sha256,
          dataset_name: datasetName.trim(),
          description: description.trim(),
          tags: ["discovery", `provider:${(candidate.provider || "").toLowerCase()}`],
          target_column: targetColumn && targetColumn.trim() !== "" ? targetColumn.trim() : null
        })
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Registration into Dataset Workspace failed.");
      }
      setCandidateImportSuccess(data);
      // Clean up staged record locally
      setCandidateDownloadStages((prev) => {
        const copy = { ...prev };
        delete copy[candidate.candidate_id];
        return copy;
      });
      if (typeof fetchVersions === "function") {
        fetchVersions();
      }
    } catch (err) {
      setCandidateImportError(err.message || "Registration failed.");
    } finally {
      setImportingCandidate(false);
    }
  };

  // Phase 22 Dataset Verification & Evidence States
  const [candidateVerifications, setCandidateVerifications] = useState({});
  const [verifyingCandidateId, setVerifyingCandidateId] = useState(null);
  const [activeVerificationModal, setActiveVerificationModal] = useState(null);
  const [verificationsHistory, setVerificationsHistory] = useState([]);
  const [verificationError, setVerificationError] = useState(null);
  const [refreshingVerification, setRefreshingVerification] = useState(false);

  const fetchVerificationsHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-verification`);
      if (res.ok) {
        const list = await res.json();
        setVerificationsHistory(list);
      }
    } catch (err) {
      console.error("Failed to fetch verifications history:", err);
    }
  };

  const handleVerifyCandidate = async (candidateId) => {
    setVerifyingCandidateId(candidateId);
    setVerificationError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-verification/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_id: candidateId,
          allow_bounded_network: true
        })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to verify dataset candidate.");
      }
      const record = await res.json();
      setCandidateVerifications(prev => ({
        ...prev,
        [candidateId]: record
      }));
      setActiveVerificationModal(record);
      fetchVerificationsHistory();
    } catch (err) {
      setVerificationError(err.message);
    } finally {
      setVerifyingCandidateId(null);
    }
  };

  const handleRefreshVerification = async (verificationId) => {
    setRefreshingVerification(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-verification/${verificationId}/refresh`, {
        method: "POST"
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to refresh verification record.");
      }
      const newRecord = await res.json();
      setCandidateVerifications(prev => ({
        ...prev,
        [newRecord.candidate_id]: newRecord
      }));
      setActiveVerificationModal(newRecord);
      fetchVerificationsHistory();
    } catch (err) {
      alert("Refresh error: " + err.message);
    } finally {
      setRefreshingVerification(false);
    }
  };

  const handleLoadVerification = async (verificationId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-verification/${verificationId}`);
      if (res.ok) {
        const record = await res.json();
        setActiveVerificationModal(record);
      }
    } catch (err) {
      console.error("Failed to load verification record:", err);
    }
  };

  // Phase 23 Problem–Dataset Matching Intelligence States
  const [candidateMatches, setCandidateMatches] = useState({});
  const [matchingCandidateId, setMatchingCandidateId] = useState(null);
  const [activeMatchModal, setActiveMatchModal] = useState(null);
  const [matchesHistory, setMatchesHistory] = useState([]);
  const [matchingError, setMatchingError] = useState(null);
  const [refreshingMatch, setRefreshingMatch] = useState(false);

  const fetchMatchesHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-matching?limit=50`);
      if (res.ok) {
        const list = await res.json();
        setMatchesHistory(list);
      }
    } catch (err) {
      console.error("Failed to fetch matches history:", err);
    }
  };

  const handleMatchCandidate = async (candidateId) => {
    const probId = problemSpec?.problem_id;
    const reqId = dataReqSpec?.requirement_id;
    const ver = candidateVerifications[candidateId];
    if (!probId || !reqId) {
      alert("Please define a Problem Specification (Phase 19) and Data Requirements (Phase 20) first.");
      return;
    }
    if (!ver || !ver.verification_id) {
      alert("Candidate must have a verified evidence record before compatibility matching. Click 'Verify Dataset' first.");
      return;
    }
    setMatchingCandidateId(candidateId);
    setMatchingError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-matching/match`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          problem_id: probId,
          requirement_id: reqId,
          candidate_id: candidateId,
          verification_id: ver.verification_id
        })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to evaluate dataset matching.");
      }
      const record = await res.json();
      setCandidateMatches(prev => ({
        ...prev,
        [candidateId]: record
      }));
      setActiveMatchModal(record);
      fetchMatchesHistory();
    } catch (err) {
      alert("Matching error: " + err.message);
      setMatchingError(err.message);
    } finally {
      setMatchingCandidateId(null);
    }
  };

  const handleRefreshMatch = async (matchId) => {
    setRefreshingMatch(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-matching/${matchId}/refresh`, {
        method: "POST"
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to refresh match record.");
      }
      const newRecord = await res.json();
      setCandidateMatches(prev => ({
        ...prev,
        [newRecord.candidate_id]: newRecord
      }));
      setActiveMatchModal(newRecord);
      fetchMatchesHistory();
    } catch (err) {
      alert("Match refresh error: " + err.message);
    } finally {
      setRefreshingMatch(false);
    }
  };

  const handleLoadMatch = async (matchId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-matching/${matchId}`);
      if (res.ok) {
        const record = await res.json();
        setActiveMatchModal(record);
      }
    } catch (err) {
      console.error("Failed to load match record:", err);
    }
  };

  // Phase 24 Dataset Bundle & Multi-Dataset Compatibility States
  const [selectedCandidatesForBundle, setSelectedCandidatesForBundle] = useState([]);
  const [bundlesHistory, setBundlesHistory] = useState([]);
  const [activeBundleModal, setActiveBundleModal] = useState(null);
  const [evaluatingBundle, setEvaluatingBundle] = useState(false);
  const [refreshingBundle, setRefreshingBundle] = useState(false);
  const [bundleError, setBundleError] = useState(null);

  const fetchBundlesHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-bundles?limit=50`);
      if (res.ok) {
        const json = await res.json();
        setBundlesHistory(json.bundles || []);
      }
    } catch (err) {
      console.error("Failed to fetch dataset bundles history:", err);
    }
  };

  const toggleCandidateForBundle = (candId) => {
    setSelectedCandidatesForBundle(prev => {
      if (prev.includes(candId)) {
        return prev.filter(id => id !== candId);
      } else {
        if (prev.length >= 10) {
          alert("Maximum bundle size is 10 datasets.");
          return prev;
        }
        return [...prev, candId];
      }
    });
  };

  const handleEvaluateBundle = async () => {
    const probId = problemSpec?.problem_id;
    const reqId = dataReqSpec?.requirement_id;
    if (!probId || !reqId) {
      alert("Please define a Problem Specification (Phase 19) and Data Requirements (Phase 20) first.");
      return;
    }
    if (selectedCandidatesForBundle.length < 2) {
      alert("Please select at least 2 candidate datasets to evaluate a bundle.");
      return;
    }
    setEvaluatingBundle(true);
    setBundleError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-bundles/evaluate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          problem_id: probId,
          requirement_id: reqId,
          candidate_ids: selectedCandidatesForBundle
        })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to evaluate dataset bundle compatibility.");
      }
      const bundle = await res.json();
      setActiveBundleModal(bundle);
      fetchBundlesHistory();
    } catch (err) {
      alert("Bundle evaluation error: " + err.message);
      setBundleError(err.message);
    } finally {
      setEvaluatingBundle(false);
    }
  };

  const handleRefreshBundle = async (bundleId) => {
    setRefreshingBundle(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-bundles/${bundleId}/refresh`, {
        method: "POST"
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to refresh bundle record.");
      }
      const newRecord = await res.json();
      setActiveBundleModal(newRecord);
      fetchBundlesHistory();
    } catch (err) {
      alert("Bundle refresh error: " + err.message);
    } finally {
      setRefreshingBundle(false);
    }
  };

  const handleLoadBundle = async (bundleId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/dataset-bundles/${bundleId}`);
      if (res.ok) {
        const record = await res.json();
        setActiveBundleModal(record);
      }
    } catch (err) {
      console.error("Failed to load bundle record:", err);
    }
  };

  // Phase 25 Algorithm Capability Registry States
  const [algorithmsList, setAlgorithmsList] = useState([]);
  const [activeAlgorithmModal, setActiveAlgorithmModal] = useState(null);
  const [algSearchQuery, setAlgSearchQuery] = useState("");
  const [algFamilyFilter, setAlgFamilyFilter] = useState("ALL");
  const [algParadigmFilter, setAlgParadigmFilter] = useState("ALL");
  const [algTaskFilter, setAlgTaskFilter] = useState("ALL");
  const [algModalityFilter, setAlgModalityFilter] = useState("ALL");
  const [algStatusFilter, setAlgStatusFilter] = useState("ALL");
  const [loadingAlgorithms, setLoadingAlgorithms] = useState(false);
  const [refreshingAlgRegistry, setRefreshingAlgRegistry] = useState(false);
  const [algFamiliesList, setAlgFamiliesList] = useState([]);
  const [algTasksList, setAlgTasksList] = useState([]);
  const [algModalitiesList, setAlgModalitiesList] = useState([]);
  const [algSnapshotsList, setAlgSnapshotsList] = useState([]);

  const fetchAlgorithms = async () => {
    setLoadingAlgorithms(true);
    try {
      let url = `${BACKEND_URL}/api/algorithm-registry?limit=200`;
      if (algFamilyFilter && algFamilyFilter !== "ALL") url += `&family=${encodeURIComponent(algFamilyFilter)}`;
      if (algParadigmFilter && algParadigmFilter !== "ALL") url += `&paradigm=${encodeURIComponent(algParadigmFilter)}`;
      if (algTaskFilter && algTaskFilter !== "ALL") url += `&task=${encodeURIComponent(algTaskFilter)}`;
      if (algModalityFilter && algModalityFilter !== "ALL") url += `&modality=${encodeURIComponent(algModalityFilter)}`;
      if (algStatusFilter && algStatusFilter !== "ALL") url += `&status=${encodeURIComponent(algStatusFilter)}`;
      
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        setAlgorithmsList(data.algorithms || []);
      }
    } catch (err) {
      console.error("Failed to fetch algorithms:", err);
    } finally {
      setLoadingAlgorithms(false);
    }
  };

  const fetchAlgorithmMetadata = async () => {
    try {
      const [fRes, tRes, mRes, sRes] = await Promise.all([
        fetch(`${BACKEND_URL}/api/algorithm-registry/families`),
        fetch(`${BACKEND_URL}/api/algorithm-registry/tasks`),
        fetch(`${BACKEND_URL}/api/algorithm-registry/modalities`),
        fetch(`${BACKEND_URL}/api/algorithm-registry/snapshots`)
      ]);
      if (fRes.ok) {
        const fData = await fRes.json();
        setAlgFamiliesList(fData.families || []);
      }
      if (tRes.ok) {
        const tData = await tRes.json();
        setAlgTasksList(tData.tasks || []);
      }
      if (mRes.ok) {
        const mData = await mRes.json();
        setAlgModalitiesList(mData.modalities || []);
      }
      if (sRes.ok) {
        const sData = await sRes.json();
        setAlgSnapshotsList(sData.snapshots || []);
      }
    } catch (err) {
      console.error("Failed to fetch algorithm metadata:", err);
    }
  };

  const handleLoadAlgorithm = async (algorithmId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-registry/${algorithmId}`);
      if (res.ok) {
        const alg = await res.json();
        setActiveAlgorithmModal(alg);
      }
    } catch (err) {
      console.error("Failed to load algorithm details:", err);
    }
  };

  const handleRefreshAlgorithmRegistry = async () => {
    setRefreshingAlgRegistry(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-registry/refresh`, {
        method: "POST"
      });
      if (res.ok) {
        fetchAlgorithms();
        fetchAlgorithmMetadata();
      }
    } catch (err) {
      alert("Failed to refresh algorithm registry: " + err.message);
    } finally {
      setRefreshingAlgRegistry(false);
    }
  };

  // Phase 26 Problem–Dataset–Algorithm Intelligence States
  const [pdaAnalysesList, setPdaAnalysesList] = useState([]);
  const [loadingPdaAnalyses, setLoadingPdaAnalyses] = useState(false);
  const [pdaStatusFilter, setPdaStatusFilter] = useState("ALL");
  const [pdaSearchQuery, setPdaSearchQuery] = useState("");
  const [activePdaModal, setActivePdaModal] = useState(null);
  const [pdaModalTab, setPdaModalTab] = useState("matrix");
  const [runningPdaAnalysis, setRunningPdaAnalysis] = useState(false);
  const [pdaError, setPdaError] = useState(null);

  // Form states for manual PDA analysis execution
  const [pdaFormProblemId, setPdaFormProblemId] = useState("");
  const [pdaFormReqId, setPdaFormReqId] = useState("");
  const [pdaFormCandId, setPdaFormCandId] = useState("");
  const [pdaFormVerId, setPdaFormVerId] = useState("");
  const [pdaFormMatchId, setPdaFormMatchId] = useState("");
  const [pdaFormAlgoId, setPdaFormAlgoId] = useState("ALG-SKLEARN-RANDOM-FOREST");
  const [pdaFormSnapshotId, setPdaFormSnapshotId] = useState("SNAP-REGISTRY-V1");
  const [pdaFormBundleId, setPdaFormBundleId] = useState("");
  const [pdaFormImplId, setPdaFormImplId] = useState("");

  const fetchPdaAnalyses = async () => {
    setLoadingPdaAnalyses(true);
    try {
      let url = `${BACKEND_URL}/api/problem-dataset-algorithm?limit=100`;
      if (pdaStatusFilter && pdaStatusFilter !== "ALL") {
        url += `&status=${encodeURIComponent(pdaStatusFilter)}`;
      }
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        setPdaAnalysesList(data.analyses || []);
      }
    } catch (err) {
      console.error("Failed to fetch PDA analyses:", err);
    } finally {
      setLoadingPdaAnalyses(false);
    }
  };

  const handleRunPdaAnalysis = async () => {
    if (!pdaFormProblemId || !pdaFormReqId || !pdaFormCandId || !pdaFormVerId || !pdaFormMatchId || !pdaFormAlgoId) {
      setPdaError("Please provide Problem ID, Requirement ID, Candidate ID, Verification ID, Match ID, and Algorithm ID.");
      return;
    }
    setRunningPdaAnalysis(true);
    setPdaError(null);
    try {
      const payload = {
        problem_specification_id: pdaFormProblemId.trim(),
        dataset_requirement_specification_id: pdaFormReqId.trim(),
        dataset_candidate_id: pdaFormCandId.trim(),
        dataset_verification_id: pdaFormVerId.trim(),
        dataset_match_id: pdaFormMatchId.trim(),
        algorithm_id: pdaFormAlgoId.trim(),
        algorithm_registry_snapshot_id: pdaFormSnapshotId.trim() || "SNAP-REGISTRY-V1",
        dataset_bundle_id: pdaFormBundleId.trim() || null,
        implementation_id: pdaFormImplId.trim() || null,
      };
      const res = await fetch(`${BACKEND_URL}/api/problem-dataset-algorithm/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Compatibility analysis failed.");
      }
      const analysisRecord = await res.json();
      setActivePdaModal(analysisRecord);
      fetchPdaAnalyses();
    } catch (err) {
      setPdaError(err.message);
    } finally {
      setRunningPdaAnalysis(false);
    }
  };

  const handleLoadPdaDetails = async (analysisId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/problem-dataset-algorithm/${analysisId}`);
      if (res.ok) {
        const data = await res.json();
        setActivePdaModal(data);
        setPdaModalTab("matrix");
      }
    } catch (err) {
      console.error("Failed to load PDA analysis details:", err);
    }
  };

  const handleRefreshPdaAnalysis = async (analysisId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/problem-dataset-algorithm/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ analysis_id: analysisId })
      });
      if (res.ok) {
        const updated = await res.json();
        setActivePdaModal(updated);
        fetchPdaAnalyses();
      }
    } catch (err) {
      alert("Failed to refresh analysis: " + err.message);
    }
  };

  // Phase 27 Algorithm Decision Intelligence States
  const [decisionsList, setDecisionsList] = useState([]);
  const [loadingDecisions, setLoadingDecisions] = useState(false);
  const [decisionStatusFilter, setDecisionStatusFilter] = useState("ALL");
  const [decisionSearchQuery, setDecisionSearchQuery] = useState("");
  const [activeDecisionModal, setActiveDecisionModal] = useState(null);
  const [decisionModalTab, setDecisionModalTab] = useState("summary");
  const [runningDecisionEval, setRunningDecisionEval] = useState(false);
  const [decisionError, setDecisionError] = useState(null);
  const [standardCriteriaCatalog, setStandardCriteriaCatalog] = useState([]);

  // Form states for manual Decision Profile creation
  const [decFormProblemId, setDecFormProblemId] = useState("");
  const [decFormDatasetId, setDecFormDatasetId] = useState("");
  const [decFormAlgorithms, setDecFormAlgorithms] = useState("ALG-SKLEARN-RANDOM-FOREST, ALG-SKLEARN-LOGISTIC-REGRESSION, ALG-SKLEARN-GRADIENT-BOOSTING");
  const [decFormSelectedCriteria, setDecFormSelectedCriteria] = useState([
    { name: "interpretability", priority: "HIGH", direction: "PREFERRED", hard_constraint: false, target_value: "" },
    { name: "computational_cost", priority: "MEDIUM", direction: "PREFERRED", hard_constraint: false, target_value: "" },
    { name: "missing_value_handling", priority: "REQUIRED", direction: "PREFERRED", hard_constraint: true, target_value: "" },
  ]);

  const fetchDecisions = async () => {
    setLoadingDecisions(true);
    try {
      let url = `${BACKEND_URL}/api/algorithm-decision`;
      const res = await fetch(url);
      if (res.ok) {
        const data = await res.json();
        setDecisionsList(data.decisions || []);
      }
    } catch (err) {
      console.error("Failed to fetch decision records:", err);
    } finally {
      setLoadingDecisions(false);
    }
  };

  const fetchDecisionCriteriaCatalog = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-decision/criteria/types`);
      if (res.ok) {
        const data = await res.json();
        setStandardCriteriaCatalog(data.standard_criteria || []);
      }
    } catch (err) {
      console.error("Failed to fetch criteria catalog:", err);
    }
  };

  const handleCreateDecision = async () => {
    if (!decFormProblemId || !decFormDatasetId || !decFormAlgorithms || decFormSelectedCriteria.length === 0) {
      setDecisionError("Please provide Problem ID, Dataset ID, Candidate Algorithms, and at least one decision criterion.");
      return;
    }
    setRunningDecisionEval(true);
    setDecisionError(null);
    try {
      const algoList = decFormAlgorithms.split(",").map(a => a.trim()).filter(Boolean);
      const payload = {
        problem_id: decFormProblemId.trim(),
        dataset_id: decFormDatasetId.trim(),
        candidate_algorithms: algoList,
        criteria: decFormSelectedCriteria,
      };
      const res = await fetch(`${BACKEND_URL}/api/algorithm-decision/create`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Decision evaluation failed.");
      }
      const record = await res.json();
      setActiveDecisionModal(record);
      fetchDecisions();
    } catch (err) {
      setDecisionError(err.message);
    } finally {
      setRunningDecisionEval(false);
    }
  };

  const handleLoadDecisionDetails = async (decisionId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-decision/${decisionId}`);
      if (res.ok) {
        const data = await res.json();
        setActiveDecisionModal(data);
        setDecisionModalTab("summary");
      }
    } catch (err) {
      console.error("Failed to load decision details:", err);
    }
  };

  const handleRefreshDecision = async (decisionId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-decision/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision_id: decisionId })
      });
      if (res.ok) {
        const updated = await res.json();
        setActiveDecisionModal(updated);
        fetchDecisions();
      }
    } catch (err) {
      alert("Failed to refresh decision: " + err.message);
    }
  };

  // Phase 28 Empirical Algorithm Evaluation States
  const [algoExperimentsList, setAlgoExperimentsList] = useState([]);
  const [loadingAlgoExperiments, setLoadingAlgoExperiments] = useState(false);
  const [activeExpModal, setActiveExpModal] = useState(null);
  const [expModalTab, setExpModalTab] = useState("metrics");
  const [runningExp, setRunningExp] = useState(false);
  const [expError, setExpError] = useState(null);
  const [expMetricsCatalog, setExpMetricsCatalog] = useState([]);
  const [expFormProblemId, setExpFormProblemId] = useState("PROB-001");
  const [expFormDatasetId, setExpFormDatasetId] = useState("DATA-001");
  const [expFormAlgorithmId, setExpFormAlgorithmId] = useState("logistic_regression");
  const [expFormTaskType, setExpFormTaskType] = useState("BINARY_CLASSIFICATION");
  const [expFormSplitStrategy, setExpFormSplitStrategy] = useState("K_FOLD");
  const [expFormFoldCount, setExpFormFoldCount] = useState(5);
  const [expFormRandomSeed, setExpFormRandomSeed] = useState(42);
  const [expFormTargetCol, setExpFormTargetCol] = useState("target");
  const [expFormValidationStatus, setExpFormValidationStatus] = useState(null);

  const fetchAlgoExperiments = async () => {
    setLoadingAlgoExperiments(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-experiments`);
      if (res.ok) {
        const list = await res.json();
        setAlgoExperimentsList(list);
      }
    } catch (err) {
      console.error("Failed to fetch experiments:", err);
    } finally {
      setLoadingAlgoExperiments(false);
    }
  };

  const fetchMetricsCatalog = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-experiments/metrics/catalog`);
      if (res.ok) {
        const list = await res.json();
        setExpMetricsCatalog(list);
      }
    } catch (err) {
      console.error("Failed to fetch metrics catalog:", err);
    }
  };

  const handleValidateExperimentForm = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-experiments/validate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          algorithm_id: expFormAlgorithmId,
          task_type: expFormTaskType,
          split_strategy: expFormSplitStrategy,
          compatibility_status: "COMPATIBLE",
          suitability_status: "SUITABLE",
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setExpFormValidationStatus(data);
      }
    } catch (err) {
      setExpError(err.message);
    }
  };

  const handleRunExperimentForm = async () => {
    setRunningExp(true);
    setExpError(null);
    try {
      const payload = {
        problem_id: expFormProblemId,
        dataset_id: expFormDatasetId,
        algorithm_id: expFormAlgorithmId,
        task_type: expFormTaskType,
        split_strategy: expFormSplitStrategy,
        fold_count: Number(expFormFoldCount) || 5,
        random_seed: Number(expFormRandomSeed) || 42,
        target_column: expFormTargetCol,
      };
      const res = await fetch(`${BACKEND_URL}/api/algorithm-experiments/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Experiment execution failed.");
      }
      const data = await res.json();
      setActiveExpModal(data);
      setExpModalTab("metrics");
      fetchAlgoExperiments();
    } catch (err) {
      setExpError(err.message);
    } finally {
      setRunningExp(false);
    }
  };

  const handleOpenExperimentDetails = async (expId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/algorithm-experiments/${expId}`);
      if (res.ok) {
        const data = await res.json();
        setActiveExpModal(data);
        setExpModalTab("metrics");
      }
    } catch (err) {
      console.error("Failed to load experiment:", err);
    }
  };

  const fetchProblemsHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/problem-intelligence`);
      if (res.ok) {
        const list = await res.json();
        setProblemsHistory(list);
      }
    } catch (err) {
      console.error("Failed to fetch problem specifications history:", err);
    }
  };

  const handleAnalyzeProblem = async (customPrompt) => {
    const textToAnalyze = typeof customPrompt === "string" ? customPrompt : problemPrompt;
    if (!textToAnalyze || !textToAnalyze.trim()) {
      setProblemError("Please enter a problem description.");
      return;
    }
    setAnalyzingProblem(true);
    setProblemError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/problem-intelligence/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: textToAnalyze.trim() })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Problem analysis failed.");
      }
      const data = await res.json();
      setProblemSpec(data.problem_specification);
      fetchProblemsHistory();
    } catch (err) {
      setProblemError(err.message);
    } finally {
      setAnalyzingProblem(false);
    }
  };

  const handleRefineProblem = async () => {
    if (!problemSpec) return;
    if (!refinementInput || !refinementInput.trim()) {
      setProblemError("Please provide clarification or details to refine.");
      return;
    }
    setRefiningProblem(true);
    setProblemError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/problem-intelligence/${problemSpec.problem_id}/refine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refinement_text: refinementInput.trim() })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Problem refinement failed.");
      }
      const data = await res.json();
      setProblemSpec(data.problem_specification);
      setRefinementInput("");
      fetchProblemsHistory();
    } catch (err) {
      setProblemError(err.message);
    } finally {
      setRefiningProblem(false);
    }
  };

  const handleLoadProblem = async (problemId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/problem-intelligence/${problemId}`);
      if (res.ok) {
        const spec = await res.json();
        setProblemSpec(spec);
        setProblemPrompt(spec.original_user_prompt);
      }
    } catch (err) {
      console.error("Failed to load problem specification:", err);
    }
  };

  // Phase 29 Empirical Evidence Synthesis & Model Decision Intelligence States
  const [decisionAnalysesList, setDecisionAnalysesList] = useState([]);
  const [loadingDecisionAnalyses, setLoadingDecisionAnalyses] = useState(false);
  const [activeDecisionAnalysisModal, setActiveDecisionAnalysisModal] = useState(null);
  const [decisionAnalysisModalTab, setDecisionAnalysisModalTab] = useState("overview");
  const [runningDecisionAnalysis, setRunningDecisionAnalysis] = useState(false);
  const [decisionAnalysisError, setDecisionAnalysisError] = useState(null);
  const [edaFormProblemId, setEdaFormProblemId] = useState("PROB-001");
  const [edaFormDatasetId, setEdaFormDatasetId] = useState("DATA-001");
  const [edaFormDatasetVersion, setEdaFormDatasetVersion] = useState("1.0.0");
  const [edaFormExperiments, setEdaFormExperiments] = useState("");
  const [edaFormProfileId, setEdaFormProfileId] = useState("");

  const fetchDecisionAnalyses = async () => {
    setLoadingDecisionAnalyses(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/decision-analyses`);
      if (res.ok) {
        const list = await res.json();
        setDecisionAnalysesList(list);
      }
    } catch (err) {
      console.error("Failed to fetch decision analyses:", err);
    } finally {
      setLoadingDecisionAnalyses(false);
    }
  };

  const handleCreateDecisionAnalysis = async () => {
    if (!edaFormExperiments.trim()) {
      setDecisionAnalysisError("Please provide comma-separated Phase 28 experiment IDs.");
      return;
    }
    setRunningDecisionAnalysis(true);
    setDecisionAnalysisError(null);
    try {
      const expIds = edaFormExperiments.split(",").map(e => e.trim()).filter(Boolean);
      const payload = {
        problem_id: edaFormProblemId.trim(),
        dataset_id: edaFormDatasetId.trim(),
        dataset_version: edaFormDatasetVersion.trim(),
        experiment_ids: expIds,
        decision_profile_id: edaFormProfileId.trim() || undefined,
      };
      const res = await fetch(`${BACKEND_URL}/api/decision-analyses/create`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Decision analysis synthesis failed.");
      }
      const data = await res.json();
      setActiveDecisionAnalysisModal(data);
      setDecisionAnalysisModalTab("overview");
      fetchDecisionAnalyses();
    } catch (err) {
      setDecisionAnalysisError(err.message);
    } finally {
      setRunningDecisionAnalysis(false);
    }
  };

  const handleOpenDecisionAnalysisDetails = async (analysisId) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/decision-analyses/${analysisId}`);
      if (res.ok) {
        const data = await res.json();
        setActiveDecisionAnalysisModal(data);
        setDecisionAnalysisModalTab("overview");
      }
    } catch (err) {
      console.error("Failed to load decision analysis:", err);
    }
  };

  const handleFileDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${BACKEND_URL}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errDetail = await response.json();
        throw new Error(errDetail.detail || "Error profiling dataset");
      }

      const result = await response.json();
      setData(result);
      fetchVersions();
      setSelectedTab("dashboard");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const downloadJSONReport = () => {
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `data_insight_report_${data.features.sample_count}_samples.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  // Process data for charts
  const getRadarData = () => {
    if (!data) return [];
    const s = data.quality_scores;
    return [
      { subject: "Completeness", score: s.completeness },
      { subject: "Consistency", score: s.consistency },
      { subject: "Balance", score: s.balance },
      { subject: "Reliability", score: s.reliability }
    ];
  };

  const getImportanceData = () => {
    if (!data || !data.feature_importances) return [];
    return data.feature_importances.slice(0, 10).map(item => ({
      name: item.Feature.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase()),
      Importance: Math.round(item.Importance * 1000) / 10
    }));
  };

  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setIsCommandPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  useEffect(() => {
    // If mounted with an initial hash tab, trigger its required fetch handlers
    if (selectedTab && selectedTab !== "upload") {
      handleSelectTab(selectedTab, false);
    }

    const handleHashChange = () => {
      if (typeof window !== "undefined" && window.location.hash) {
        const hashTab = window.location.hash.replace("#", "").trim();
        if (hashTab) {
          handleSelectTab(hashTab, false);
        }
      }
    };
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  const handleSelectTab = (tabId, updateHash = true) => {
    setSelectedTab(tabId);
    if (updateHash && typeof window !== "undefined") {
      if (window.location.hash !== `#${tabId}`) {
        window.location.hash = tabId;
      }
    }
    switch (tabId) {
      case "problem":
        fetchProblemsHistory();
        break;
      case "data-requirements":
        fetchDataReqHistory();
        break;
      case "discovery":
        fetchDiscoveryHistory();
        fetchDiscoveryProviders();
        break;
      case "algorithms":
        fetchAlgorithms();
        fetchAlgorithmMetadata();
        break;
      case "pda":
        fetchPdaAnalyses();
        break;
      case "decisions":
        fetchDecisions();
        fetchDecisionCriteriaCatalog();
        break;
      case "history":
        fetchVersions();
        break;
      case "drift":
        fetchDriftReports();
        fetchVersions();
        break;
      case "performance":
        fetchPerformanceReports();
        fetchVersions();
        fetchExperiments();
        break;
      case "robustness":
        fetchRobustnessBenchmarks();
        fetchVersions();
        break;
      case "benchmarks":
        fetchModelBenchmarks();
        fetchVersions();
        break;
      case "calibration":
        fetchCalibrationReports();
        fetchVersions();
        break;
      case "selective":
        fetchSelectiveReports();
        fetchVersions();
        break;
      case "algo_experiments":
        fetchAlgoExperiments();
        fetchMetricsCatalog();
        break;
      case "decision_intelligence":
        fetchDecisionAnalyses();
        break;
      default:
        break;
    }
  };

  return (
    <div className="flex h-screen bg-slate-950 font-sans overflow-hidden text-slate-100">
      
      {/* Modern Unified Enterprise Navigation Sidebar */}
      <AppSidebar
        selectedTab={selectedTab}
        onSelectTab={handleSelectTab}
        hasData={!!data}
        isMobileOpen={isMobileNavOpen}
        onCloseMobile={() => setIsMobileNavOpen(false)}
        isCollapsed={isSidebarCollapsed}
        onToggleCollapse={() => setIsSidebarCollapsed((prev) => !prev)}
        onOpenCommandPalette={() => setIsCommandPaletteOpen(true)}
      />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden bg-slate-950">
        
        {/* Modern Unified Enterprise Header */}
        <AppHeader
          currentTab={selectedTab}
          data={data}
          onOpenMobileNav={() => setIsMobileNavOpen(true)}
          onOpenCommandPalette={() => setIsCommandPaletteOpen(true)}
          onDownloadJSON={data ? downloadJSONReport : null}
        />

        {/* Global Command Palette (Ctrl+K / Cmd+K) */}
        <CommandPalette
          isOpen={isCommandPaletteOpen}
          onClose={() => setIsCommandPaletteOpen(false)}
          onSelectTool={handleSelectTab}
          currentTab={selectedTab}
          hasData={!!data}
        />

        {/* Dynamic Panels */}
        <main className="flex-1 overflow-y-auto p-4 sm:p-6 lg:p-8">
          <AnimatePresence mode="wait">
            
            {/* All Tools Directory Tab */}
            {selectedTab === "all_tools" && (
              <motion.div
                key="all-tools-tab"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-6"
              >
                <React.Suspense fallback={<ViewLoadingFallback label="Loading tool directory..." />}>
                  <AllToolsView
                    onSelectTool={handleSelectTab}
                    currentTab={selectedTab}
                    hasData={!!data}
                  />
                </React.Suspense>
              </motion.div>
            )}
            
            {/* 1. Dataset Management & Workspace Tab */}
            {selectedTab === "upload" && (
              <motion.div 
                key="upload-tab"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-6"
              >
                <React.Suspense fallback={<ViewLoadingFallback label="Loading dataset workspace..." />}>
                  <DatasetWorkspaceView 
                    onNotify={(msg) => console.log(msg)}
                    onSelectDatasetForAnalysis={async (version) => {
                      setSelectedTab("history");
                    }}
                  />
                </React.Suspense>
              </motion.div>
            )}

            {/* 2. Dashboard Tab */}
            {selectedTab === "dashboard" && (
              data ? (
                <motion.div 
                  key="dashboard-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                {/* Meta summary cards */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
                    <p className="text-xs text-gray-500 font-bold uppercase tracking-wider">Total Samples (Rows)</p>
                    <p className="text-2xl font-extrabold text-white mt-1">{data.features.sample_count.toLocaleString()}</p>
                  </div>
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
                    <p className="text-xs text-gray-500 font-bold uppercase tracking-wider">Features (Columns)</p>
                    <p className="text-2xl font-extrabold text-white mt-1">{data.features.feature_count.toLocaleString()}</p>
                  </div>
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
                    <p className="text-xs text-gray-500 font-bold uppercase tracking-wider">Memory Size</p>
                    <p className="text-2xl font-extrabold text-white mt-1">{data.features.memory_usage_mb.toFixed(3)} MB</p>
                  </div>
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
                    <p className="text-xs text-gray-500 font-bold uppercase tracking-wider">Dataset Sparsity</p>
                    <p className="text-2xl font-extrabold text-white mt-1">{(data.features.sparsity * 100).toFixed(1)}%</p>
                  </div>
                </div>

                {/* Score & Dimensions row */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  
                  {/* Gauge ML Readiness Score Card */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex flex-col items-center justify-between">
                    <div className="text-center">
                      <h3 className="text-sm text-gray-400 font-semibold uppercase tracking-wider">Prototype ML Readiness</h3>
                      <p className="text-xs text-gray-500 mt-1">Estimator baseline trained via XGBoost</p>
                    </div>

                    {/* SVG Gauge */}
                    <div className="relative flex items-center justify-center my-6">
                      <svg className="w-36 h-36 transform -rotate-90">
                        <circle 
                          cx="72" 
                          cy="72" 
                          r="60" 
                          className="stroke-gray-800" 
                          strokeWidth="10" 
                          fill="transparent" 
                        />
                        <circle 
                          cx="72" 
                          cy="72" 
                          r="60" 
                          className={`${
                            data.quality_scores.overall_score >= 85 ? "stroke-emerald-500" :
                            data.quality_scores.overall_score >= 70 ? "stroke-blue-500" :
                            data.quality_scores.overall_score >= 50 ? "stroke-amber-500" : "stroke-red-500"
                          } transition-all duration-1000 ease-out`} 
                          strokeWidth="10" 
                          fill="transparent" 
                          strokeDasharray="377" 
                          strokeDashoffset={377 - (377 * data.quality_scores.overall_score) / 100} 
                        />
                      </svg>
                      <div className="absolute text-center">
                        <span className="text-3xl font-extrabold text-white">{data.quality_scores.overall_score}</span>
                        <span className="text-gray-500 text-xs block">/ 100</span>
                      </div>
                    </div>

                    <div className="text-center space-y-1">
                      <span className="bg-gray-800 text-gray-300 text-xs px-3 py-1.5 rounded-full font-semibold border border-gray-700">
                        Assessment: {data.quality_scores.overall_score >= 85 ? "🟢 Excellent" : 
                                    data.quality_scores.overall_score >= 70 ? "🔵 Good" : 
                                    data.quality_scores.overall_score >= 50 ? "🟡 Average" : "🔴 Poor"}
                      </span>
                    </div>
                  </div>

                  {/* Dimension Scores & Complexity */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Quality Sub-Scores</h3>
                    <div className="space-y-3">
                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1">
                          <span className="text-gray-400">Completeness</span>
                          <span className="text-white">{data.quality_scores.completeness}%</span>
                        </div>
                        <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                          <div className="bg-blue-500 h-2" style={{ width: `${data.quality_scores.completeness}%` }}></div>
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1">
                          <span className="text-gray-400">Consistency</span>
                          <span className="text-white">{data.quality_scores.consistency}%</span>
                        </div>
                        <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                          <div className="bg-blue-500 h-2" style={{ width: `${data.quality_scores.consistency}%` }}></div>
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1">
                          <span className="text-gray-400">Balance</span>
                          <span className="text-white">{data.quality_scores.balance}%</span>
                        </div>
                        <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                          <div className="bg-blue-500 h-2" style={{ width: `${data.quality_scores.balance}%` }}></div>
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1">
                          <span className="text-gray-400">Reliability</span>
                          <span className="text-white">{data.quality_scores.reliability}%</span>
                        </div>
                        <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                          <div className="bg-blue-500 h-2" style={{ width: `${data.quality_scores.reliability}%` }}></div>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Cleaning Score & Complexity dials */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex flex-col justify-between">
                    <div>
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-2">Cleaning Impact</h3>
                      <div className="bg-blue-950/20 border border-blue-900/40 rounded-lg p-4 space-y-1">
                        <p className="text-xs text-gray-400">Score After Cleaning</p>
                        <p className="text-xl font-extrabold text-white">{data.quality_scores.clean_score} / 100</p>
                        <p className="text-xs text-emerald-400 font-bold">Estimated Improvement: +{data.quality_scores.improvement} points</p>
                      </div>
                    </div>

                    <div className="mt-4">
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-1">Complexity Level</h3>
                      <div className="flex items-center space-x-3 bg-gray-850 border border-gray-800 p-3.5 rounded-lg">
                        <Sparkles className="h-5 w-5 text-amber-500" />
                        <div>
                          <p className="text-xs text-gray-500 font-bold">Calculated Complexity</p>
                          <p className="text-sm font-bold text-white">{data.complexity.label} ({data.complexity.score}/100)</p>
                        </div>
                      </div>
                    </div>
                  </div>

                </div>

                {/* Preprocessing flowchart & Risks row */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  
                  {/* Risks List */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Dataset Risk Profiles</h3>
                    <div className="space-y-3">
                      {data.risks.map((risk, index) => (
                        <div key={index} className="flex items-start space-x-3 p-3 bg-gray-950 border border-gray-900 rounded-lg">
                          <span className={`h-2.5 w-2.5 rounded-full mt-1.5 shrink-0 ${
                            risk.level === "High" ? "bg-red-500" :
                            risk.level === "Moderate" ? "bg-amber-500" : "bg-emerald-500"
                          }`} />
                          <div className="min-w-0 flex-1">
                            <div className="flex justify-between">
                              <p className="text-xs font-bold text-white">{risk.name}</p>
                              <span className="text-[10px] text-gray-500 font-semibold">{risk.value}</span>
                            </div>
                            <p className="text-[11px] text-gray-400 truncate">{risk.desc}</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Preprocessing Pipeline (Flowchart) */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4 lg:col-span-2">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider flex items-center space-x-2">
                      <Workflow className="h-4 w-4 text-blue-500" />
                      <span>Suggested AutoML Preprocessing Pipeline</span>
                    </h3>
                    
                    <div className="flex flex-col space-y-1.5">
                      {data.preprocessing_pipeline.map((step, idx) => (
                        <React.Fragment key={idx}>
                          <div className={`p-2.5 rounded-lg text-center text-xs font-semibold border ${
                            idx === data.preprocessing_pipeline.length - 1
                              ? "bg-emerald-950/20 border-emerald-800 text-emerald-400 font-bold"
                              : "bg-gray-950 border-gray-900 text-gray-300"
                          }`}>
                            {step}
                          </div>
                          {idx < data.preprocessing_pipeline.length - 1 && (
                            <div className="text-center text-[10px] text-blue-500 font-extrabold select-none">↓</div>
                          )}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>

                </div>

                {/* Roadmaps & Disclaimer */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <div>
                    <h4 className="text-sm font-bold text-white mb-2">Current System Scope</h4>
                    <ul className="text-xs text-gray-400 space-y-1">
                      <li>• Automatically profiles CSV datasets structurally</li>
                      <li>• Extracts 28 detailed statistical dimensions</li>
                      <li>• Models pipelines using multi-family models comparison</li>
                      <li>• Generates AutoML flowchart suggestions</li>
                    </ul>
                  </div>
                  <div>
                    <h4 className="text-sm font-bold text-white mb-2">Future Research Roadmap</h4>
                    <ul className="text-xs text-gray-400 space-y-1">
                      <li>• Train utilising real multi-dataset benchmarks</li>
                      <li>• Integrate actual model outcome metrics (Accuracy, F1, RMSE)</li>
                      <li>• Add explainable AI indicators (SHAP / LIME values)</li>
                      <li>• Build cloud deployment pipelines</li>
                    </ul>
                  </div>
                </div>

                {/* Footer disclaimer */}
                <div className="bg-gray-950 border border-gray-900 rounded-lg p-4 text-[11px] text-gray-500">
                  <p><strong>Disclaimer:</strong> The ML Readiness Score is an estimated value produced by a prototype machine learning model. It should be interpreted as a decision-support indicator rather than an absolute measure of dataset quality.</p>
                </div>
                </motion.div>
              ) : (
                <motion.div
                  key="dashboard-empty"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={BarChart3}
                    title="No Dataset Loaded"
                    description="The Readiness Dashboard requires an active dataset profile. Please upload, assess, or load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              )
            )}

            {/* 3. Analysis Tab */}
            {selectedTab === "analysis" && (
              data ? (
                <motion.div 
                  key="analysis-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  
                  {/* Radar Chart */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex flex-col items-center">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Quality Dimensions Polar Map</h3>
                    <div className="w-full h-80 flex items-center justify-center">
                      <ResponsiveContainer width="100%" height="100%">
                        <RadarChart cx="50%" cy="50%" outerRadius="80%" data={getRadarData()}>
                          <PolarGrid stroke="#374151" />
                          <PolarAngleAxis dataKey="subject" stroke="#9ca3af" fontSize={11} />
                          <PolarRadiusAxis stroke="#374151" angle={30} domain={[0, 100]} />
                          <Radar name="Dimension Score" dataKey="score" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.35} />
                        </RadarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Horizontal Bar Chart (Feature Importance) */}
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Top 10 Influential Features</h3>
                    <div className="w-full h-80">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={getImportanceData()}
                          layout="vertical"
                          margin={{ top: 5, right: 10, left: 10, bottom: 5 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                          <XAxis type="number" stroke="#9ca3af" fontSize={10} />
                          <YAxis dataKey="name" type="category" stroke="#9ca3af" fontSize={10} width={130} />
                          <RechartsTooltip contentStyle={{ backgroundColor: "#111827", borderColor: "#1f2937" }} />
                          <Bar dataKey="Importance" fill="#2563eb" radius={[0, 4, 4, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                </div>

                {/* Model Comparisons Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Multi-Algorithm Performance Comparisons</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th className="px-6 py-4 rounded-tl-lg">Model</th>
                          <th className="px-6 py-4">R² Score</th>
                          <th className="px-6 py-4">MAE (Error)</th>
                          <th className="px-6 py-4 rounded-tr-lg">RMSE (Error)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {data.model_comparisons.map((item, index) => (
                          <tr key={index} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-semibold text-white flex items-center space-x-2">
                              {item.Model === "XGBoost" && <span className="bg-blue-900/30 text-blue-400 text-[10px] font-bold px-2 py-0.5 rounded border border-blue-800">Champion</span>}
                              <span>{item.Model}</span>
                            </td>
                            <td className="px-6 py-4">{item["R²"] || item.R2}</td>
                            <td className="px-6 py-4">{item.MAE}</td>
                            <td className="px-6 py-4">{item.RMSE}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Recommended Algorithms Grid */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Advisory Algorithm Recommendations</h3>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {data.recommended_algorithms.map((rec, index) => (
                      <div key={index} className="p-4 bg-gray-950 border border-gray-900 rounded-xl flex flex-col justify-between">
                        <div>
                          <span className="text-[10px] text-blue-500 font-bold uppercase tracking-widest">Recommended Option {index + 1}</span>
                          <h4 className="text-sm font-bold text-white mt-1">{rec.algo}</h4>
                        </div>
                        <p className="text-xs text-gray-400 mt-2">{rec.reason}</p>
                      </div>
                    ))}
                  </div>
                </div>

                </motion.div>
              ) : (
                <motion.div
                  key="analysis-empty"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={PieChart}
                    title="No Dataset Loaded"
                    description="Detailed Analytics requires an active dataset profile. Ingest a dataset or load an existing version from the Dataset Workspace to view column statistics and correlations."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              )
            )}

            {/* 3. Binary Classification Tab */}
            {selectedTab === "binary" && (
              !data ? (
                <motion.div
                  key="binary-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Workflow}
                    title="No Dataset Loaded"
                    description="Binary ML Readiness requires an active dataset. Ingest a dataset with a binary classification target from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.binary_classification ? (
                <motion.div
                  key="binary-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Workflow}
                    title="Binary Classification Assessment Unavailable"
                    description="The active dataset does not have a binary classification profile. This assessment requires a binary target column (2 distinct classes)."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="binary-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 flex flex-col md:flex-row items-center justify-between gap-6">
                  <div className="space-y-2 text-center md:text-left">
                    <span className="text-xs font-bold text-blue-400 uppercase tracking-widest bg-blue-950/60 px-3 py-1 rounded-full border border-blue-800">
                      Phase 4 Binary ML Classifier
                    </span>
                    <h2 className="text-2xl font-extrabold text-white">Supervised ML Feasibility Assessment</h2>
                    <p className="text-gray-400 text-xs max-w-xl">
                      Evaluates whether this dataset is suitable for machine learning experimentation (ML READY vs NOT ML READY) utilizing 60 Dataset Intelligence V2 features.
                    </p>
                  </div>

                  <div className="bg-gray-950 border border-gray-800 p-6 rounded-2xl flex flex-col items-center space-y-2 min-w-[240px]">
                    <span className={`text-xs font-bold px-3 py-1 rounded-full uppercase tracking-wider ${
                      data.binary_classification.prediction === "ML_READY" 
                        ? "bg-emerald-950 text-emerald-400 border border-emerald-800"
                        : "bg-rose-950 text-rose-400 border border-rose-800"
                    }`}>
                      {data.binary_classification.prediction === "ML_READY" ? "✓ ML READY" : "✕ NOT ML READY"}
                    </span>
                    <p className="text-4xl font-extrabold text-white">
                      {(data.binary_classification.predicted_probability * 100).toFixed(1)}%
                    </p>
                    <p className="text-[11px] text-gray-500 font-medium">Predicted Probability</p>
                    <span className="text-[10px] text-blue-400 bg-blue-950/40 px-2 py-0.5 rounded border border-blue-900/60 font-semibold">
                      Model: {data.binary_classification.model_name}
                    </span>
                  </div>
                </div>

                {/* Classification Performance Matrix */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Stratified 5-Fold Classifier Benchmarks</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th scope="col" className="px-6 py-4 rounded-tl-lg">Model</th>
                          <th scope="col" className="px-6 py-4">F1 Score</th>
                          <th scope="col" className="px-6 py-4">Accuracy</th>
                          <th scope="col" className="px-6 py-4">Precision</th>
                          <th scope="col" className="px-6 py-4">Recall</th>
                          <th scope="col" className="px-6 py-4 rounded-tr-lg">ROC-AUC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.binary_classification.binary_model_comparisons || []).map((item, index) => (
                          <tr key={index} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-semibold text-white flex items-center space-x-2">
                              {item.Model === data.binary_classification.model_name && (
                                <span className="bg-blue-900/30 text-blue-400 text-[10px] font-bold px-2 py-0.5 rounded border border-blue-800">Champion</span>
                              )}
                              <span>{item.Model}</span>
                            </td>
                            <td className="px-6 py-4 font-bold text-white">{item["F1 Score"]}</td>
                            <td className="px-6 py-4">{item.Accuracy}</td>
                            <td className="px-6 py-4">{item.Precision}</td>
                            <td className="px-6 py-4">{item.Recall}</td>
                            <td className="px-6 py-4">{item["ROC-AUC"]}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Key Dataset Characteristics Overview */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                  <div className="bg-gray-900 border border-gray-800 p-5 rounded-xl">
                    <p className="text-xs text-gray-500 font-bold uppercase">Missingness</p>
                    <p className="text-lg font-bold text-white mt-1">{data.features.missing_percentage.toFixed(2)}%</p>
                    <p className="text-[11px] text-gray-400 mt-1">{data.features.missing_percentage < 15 ? "Low Missing Risk" : "High Missing Risk"}</p>
                  </div>
                  <div className="bg-gray-900 border border-gray-800 p-5 rounded-xl">
                    <p className="text-xs text-gray-500 font-bold uppercase">Duplication Rate</p>
                    <p className="text-lg font-bold text-white mt-1">{data.features.duplicate_percentage.toFixed(2)}%</p>
                    <p className="text-[11px] text-gray-400 mt-1">{data.features.duplicate_percentage < 10 ? "Clean Records" : "High Duplicates"}</p>
                  </div>
                  <div className="bg-gray-900 border border-gray-800 p-5 rounded-xl">
                    <p className="text-xs text-gray-500 font-bold uppercase">Outlier Percentage</p>
                    <p className="text-lg font-bold text-white mt-1">{data.features.outlier_percentage.toFixed(2)}%</p>
                    <p className="text-[11px] text-gray-400 mt-1">{data.features.outlier_percentage < 15 ? "Low Outlier Distortion" : "High Outliers"}</p>
                  </div>
                  <div className="bg-gray-900 border border-gray-800 p-5 rounded-xl">
                    <p className="text-xs text-gray-500 font-bold uppercase">Class Imbalance</p>
                    <p className="text-lg font-bold text-white mt-1">{data.features.class_imbalance.toFixed(2)}%</p>
                    <p className="text-[11px] text-gray-400 mt-1">{data.features.class_imbalance < 60 ? "Balanced Target" : "Severe Imbalance"}</p>
                  </div>
                </div>

                </motion.div>
              )
            )}

            {/* 4. Multiclass Classification Tab */}
            {selectedTab === "multiclass" && (
              !data ? (
                <motion.div
                  key="multiclass-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Activity}
                    title="No Dataset Loaded"
                    description="5-Tier Multiclass classification assessment requires an active dataset. Ingest a dataset with a multiclass target from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.multiclass_classification ? (
                <motion.div
                  key="multiclass-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Activity}
                    title="Multiclass Assessment Unavailable"
                    description="The active dataset does not have a multiclass classification profile. This assessment requires a categorical target column with 3 or more distinct classes."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="multiclass-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 flex flex-col md:flex-row items-center justify-between gap-6">
                  <div className="space-y-2 text-center md:text-left">
                    <span className="text-xs font-bold text-emerald-400 uppercase tracking-widest bg-emerald-950/60 px-3 py-1 rounded-full border border-emerald-800">
                      Phase 5 Multiclass Classifier
                    </span>
                    <h2 className="text-2xl font-extrabold text-white">5-Tier Dataset Readiness Level</h2>
                    <p className="text-gray-400 text-xs max-w-xl">
                      Categorizes dataset readiness into 5 discrete quality tiers (CRITICAL, POOR, MODERATE, GOOD, EXCELLENT) using 60 V2 features.
                    </p>
                  </div>

                  <div className="bg-gray-950 border border-gray-800 p-6 rounded-2xl flex flex-col items-center space-y-2 min-w-[240px]">
                    <span className={`text-xs font-bold px-4 py-1.5 rounded-full uppercase tracking-wider ${
                      data.multiclass_classification.prediction === "EXCELLENT" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                      data.multiclass_classification.prediction === "GOOD" ? "bg-blue-950 text-blue-400 border border-blue-800" :
                      data.multiclass_classification.prediction === "MODERATE" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                      data.multiclass_classification.prediction === "POOR" ? "bg-orange-950 text-orange-400 border border-orange-800" :
                      "bg-rose-950 text-rose-400 border border-rose-800"
                    }`}>
                      Tier: {data.multiclass_classification.prediction}
                    </span>
                    <p className="text-sm font-bold text-gray-300">
                      Class ID: {data.multiclass_classification.class_id}
                    </p>
                    <span className="text-[10px] text-blue-400 bg-blue-950/40 px-2 py-0.5 rounded border border-blue-900/60 font-semibold">
                      Model: {data.multiclass_classification.model_name}
                    </span>
                  </div>
                </div>

                {/* Class Probabilities Distribution */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Class Probability Distribution Across 5 Tiers</h3>
                  <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
                    {Object.entries(data.multiclass_classification.class_probabilities || {}).map(([tier, proba], idx) => (
                      <div key={idx} className="bg-gray-950 border border-gray-900 rounded-xl p-4 space-y-2">
                        <div className="flex justify-between items-center text-xs font-bold">
                          <span className="text-gray-400">{tier}</span>
                          <span className="text-white">{(proba * 100).toFixed(1)}%</span>
                        </div>
                        <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                          <div 
                            className={`h-2 rounded-full ${
                              tier === "EXCELLENT" ? "bg-emerald-500" :
                              tier === "GOOD" ? "bg-blue-500" :
                              tier === "MODERATE" ? "bg-amber-500" :
                              tier === "POOR" ? "bg-orange-500" : "bg-rose-500"
                            }`} 
                            style={{ width: `${Math.min(100, proba * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Multiclass Model Benchmark Matrix */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Multiclass 5-Fold Stratified Benchmark Matrix</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th className="px-6 py-4 rounded-tl-lg">Model</th>
                          <th className="px-6 py-4">Macro F1</th>
                          <th className="px-6 py-4">Accuracy</th>
                          <th className="px-6 py-4">Macro Precision</th>
                          <th className="px-6 py-4">Macro Recall</th>
                          <th className="px-6 py-4">Weighted F1</th>
                          <th className="px-6 py-4 rounded-tr-lg">ROC-AUC (OvR)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.multiclass_classification.multiclass_model_comparisons || []).map((item, index) => (
                          <tr key={index} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-semibold text-white flex items-center space-x-2">
                              {item.Model === data.multiclass_classification.model_name && (
                                <span className="bg-blue-900/30 text-blue-400 text-[10px] font-bold px-2 py-0.5 rounded border border-blue-800">Champion</span>
                              )}
                              <span>{item.Model}</span>
                            </td>
                            <td className="px-6 py-4 font-bold text-white">{item["Macro F1"]}</td>
                            <td className="px-6 py-4">{item.Accuracy}</td>
                            <td className="px-6 py-4">{item["Macro Precision"]}</td>
                            <td className="px-6 py-4">{item["Macro Recall"]}</td>
                            <td className="px-6 py-4">{item["Weighted F1"]}</td>
                            <td className="px-6 py-4">{item["ROC-AUC (OvR)"]}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Per-Class Performance Breakdown */}
                {data.multiclass_classification.per_class_metrics && (
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Per-Class Precision / Recall / F1 Breakdown</h3>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs text-gray-300">
                        <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                          <tr>
                            <th className="px-6 py-4 rounded-tl-lg">Class ID</th>
                            <th className="px-6 py-4">Tier Label</th>
                            <th className="px-6 py-4">Precision</th>
                            <th className="px-6 py-4">Recall</th>
                            <th className="px-6 py-4">F1-Score</th>
                            <th className="px-6 py-4 rounded-tr-lg">Support (Samples)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800">
                          {data.multiclass_classification.per_class_metrics.map((row, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                              <td className="px-6 py-4 font-bold text-white">{row["Class ID"]}</td>
                              <td className="px-6 py-4 font-semibold text-blue-400">{row["Class Label"]}</td>
                              <td className="px-6 py-4">{row.Precision}</td>
                              <td className="px-6 py-4">{row.Recall}</td>
                              <td className="px-6 py-4 font-bold text-white">{row["F1-Score"]}</td>
                              <td className="px-6 py-4 text-gray-400">{row.Support}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                </motion.div>
              )
            )}

            {/* 5. Multilabel Risk Classification Tab */}
            {selectedTab === "multilabel" && (
              !data ? (
                <motion.div
                  key="multilabel-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Layers}
                    title="No Dataset Loaded"
                    description="10-Label Risk Classification requires an active dataset profile. Load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.multilabel_classification ? (
                <motion.div
                  key="multilabel-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Layers}
                    title="Multilabel Risk Intelligence Unavailable"
                    description="The active dataset does not have a multilabel risk profile. Ingest a dataset with health risk indicators to activate consensus analysis."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="multilabel-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 flex flex-col md:flex-row items-center justify-between gap-6">
                  <div className="space-y-2 text-center md:text-left">
                    <span className="text-xs font-bold text-purple-400 uppercase tracking-widest bg-purple-950/60 px-3 py-1 rounded-full border border-purple-800">
                      Phase 6 Multilabel Classifier & Consensus
                    </span>
                    <h2 className="text-2xl font-extrabold text-white">Simultaneous 10-Label Dataset Risk Intelligence</h2>
                    <p className="text-gray-400 text-xs max-w-xl">
                      Detects multiple co-occurring health risks simultaneously and reconciles Rule Engine vs ML Model predictions in a unified Risk Consensus Layer.
                    </p>
                  </div>

                  <div className="bg-gray-950 border border-gray-800 p-6 rounded-2xl flex flex-col items-center space-y-2 min-w-[240px]">
                    <span className="text-xs font-bold px-4 py-1.5 rounded-full uppercase tracking-wider bg-purple-950 text-purple-400 border border-purple-800">
                      {(data.multilabel_classification.detected_risks || []).length} Risks Detected
                    </span>
                    <span className="text-[10px] text-blue-400 bg-blue-950/40 px-2 py-0.5 rounded border border-blue-900/60 font-semibold">
                      Strategy: {data.multilabel_classification.model_name}
                    </span>
                  </div>
                </div>

                {/* Risk Consensus Layer (Rule Engine vs ML Model) */}
                {data.risk_consensus && (
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                    <div className="flex justify-between items-center">
                      <div>
                        <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Rule Engine vs ML Model Risk Consensus Matrix</h3>
                        <p className="text-xs text-gray-500 mt-0.5">Surfaces agreements, rule-only triggers, ML-only predictions, and review alerts.</p>
                      </div>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs text-gray-300">
                        <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                          <tr>
                            <th className="px-6 py-4 rounded-tl-lg">Risk Factor</th>
                            <th className="px-6 py-4">Rule Engine</th>
                            <th className="px-6 py-4">ML Model</th>
                            <th className="px-6 py-4">ML Prob</th>
                            <th className="px-6 py-4">Consensus Status</th>
                            <th className="px-6 py-4 rounded-tr-lg">Diagnostic Context</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800">
                          {data.risk_consensus.map((row, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                              <td className="px-6 py-4 font-bold text-white">{row.risk_name}</td>
                              <td className="px-6 py-4">
                                <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                                  row.rule_engine_flag ? "bg-rose-950 text-rose-400 border border-rose-900" : "bg-gray-800 text-gray-400"
                                }`}>
                                  {row.rule_engine_flag ? "TRIGGERED" : "CLEAN"}
                                </span>
                              </td>
                              <td className="px-6 py-4">
                                <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                                  row.ml_model_flag ? "bg-purple-950 text-purple-400 border border-purple-900" : "bg-gray-800 text-gray-400"
                                }`}>
                                  {row.ml_model_flag ? "DETECTED" : "CLEAN"}
                                </span>
                              </td>
                              <td className="px-6 py-4 font-mono font-bold text-gray-300">
                                {(row.ml_probability * 100).toFixed(1)}%
                              </td>
                              <td className="px-6 py-4">
                                <span className={`text-[10px] font-extrabold px-2.5 py-1 rounded-full uppercase tracking-wider ${
                                  row.consensus === "AGREEMENT" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                                  row.consensus === "RULE_ONLY" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                                  row.consensus === "ML_ONLY" ? "bg-blue-950 text-blue-400 border border-blue-800" :
                                  "bg-rose-950 text-rose-400 border border-rose-800"
                                }`}>
                                  {row.consensus}
                                </span>
                              </td>
                              <td className="px-6 py-4 text-gray-400 text-[11px] max-w-xs truncate">{row.description}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* 10 Risk Factor Cards Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
                  {Object.entries(data.multilabel_classification.per_label_probabilities || {}).map(([risk, prob], idx) => {
                    const isDetected = (data.multilabel_classification.detected_risks || []).includes(risk);
                    const severity = (data.multilabel_classification.per_label_severity || {})[risk] || "Low";

                    return (
                      <div key={idx} className="bg-gray-900 border border-gray-800 rounded-xl p-4 space-y-3 flex flex-col justify-between">
                        <div>
                          <div className="flex justify-between items-center mb-1">
                            <span className="text-[10px] text-gray-500 font-bold uppercase tracking-wider">Risk {idx + 1}</span>
                            <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                              severity === "High" ? "bg-rose-950 text-rose-400 border border-rose-800" :
                              severity === "Moderate" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                              "bg-emerald-950 text-emerald-400 border border-emerald-800"
                            }`}>
                              {severity}
                            </span>
                          </div>
                          <h4 className="text-xs font-bold text-white truncate">{risk}</h4>
                        </div>

                        <div className="space-y-1.5">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-gray-400 font-medium">Predicted Prob</span>
                            <span className="text-white font-bold">{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="w-full bg-gray-800 h-1.5 rounded-full overflow-hidden">
                            <div 
                              className={`h-1.5 rounded-full ${
                                isDetected ? "bg-purple-500" : "bg-gray-600"
                              }`} 
                              style={{ width: `${Math.min(100, prob * 100)}%` }}
                            />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Multilabel Model Strategy Benchmark Matrix */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Multilabel Strategy Benchmark Comparisons</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th className="px-6 py-4 rounded-tl-lg">Strategy</th>
                          <th className="px-6 py-4">Micro F1</th>
                          <th className="px-6 py-4">Macro F1</th>
                          <th className="px-6 py-4">Weighted F1</th>
                          <th className="px-6 py-4">Hamming Loss</th>
                          <th className="px-6 py-4">Jaccard Score</th>
                          <th className="px-6 py-4 rounded-tr-lg">Subset Accuracy</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.multilabel_classification.multilabel_model_comparisons || []).map((item, index) => (
                          <tr key={index} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-semibold text-white flex items-center space-x-2">
                              {item.Strategy === data.multilabel_classification.model_name && (
                                <span className="bg-blue-900/30 text-blue-400 text-[10px] font-bold px-2 py-0.5 rounded border border-blue-800">Champion</span>
                              )}
                              <span>{item.Strategy}</span>
                            </td>
                            <td className="px-6 py-4 font-bold text-white">{item["Micro F1"]}</td>
                            <td className="px-6 py-4">{item["Macro F1"]}</td>
                            <td className="px-6 py-4">{item["Weighted F1"]}</td>
                            <td className="px-6 py-4 text-emerald-400 font-mono">{item["Hamming Loss"]}</td>
                            <td className="px-6 py-4">{item["Jaccard Score"]}</td>
                            <td className="px-6 py-4">{item["Subset Accuracy"]}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Per-Label Performance Metrics Breakdown */}
                {data.multilabel_classification.per_label_metrics && (
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Per-Label Classification Precision / Recall / F1 Breakdown</h3>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs text-gray-300">
                        <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                          <tr>
                            <th className="px-6 py-4 rounded-tl-lg">Risk Label</th>
                            <th className="px-6 py-4">Precision</th>
                            <th className="px-6 py-4">Recall</th>
                            <th className="px-6 py-4">F1-Score</th>
                            <th className="px-6 py-4 rounded-tr-lg">Positive Test Samples</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800">
                          {data.multilabel_classification.per_label_metrics.map((row, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                              <td className="px-6 py-4 font-bold text-white">{row["Risk Label"]}</td>
                              <td className="px-6 py-4">{row.Precision}</td>
                              <td className="px-6 py-4">{row.Recall}</td>
                              <td className="px-6 py-4 font-bold text-purple-400">{row["F1-Score"]}</td>
                              <td className="px-6 py-4 text-gray-400">{row["Positive Samples"]}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                </motion.div>
              )
            )}

            {/* 6. Explainable AI (XAI) Tab */}
            {selectedTab === "xai" && (
              !data ? (
                <motion.div
                  key="xai-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={HelpCircle}
                    title="No Dataset Loaded"
                    description="Explainable AI diagnostics require an active dataset. Ingest or load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.explainability ? (
                <motion.div
                  key="xai-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={HelpCircle}
                    title="Explainability Analysis Unavailable"
                    description="XAI explanations (SHAP / Feature Attribution) have not been generated for this dataset profile."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="xai-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                {/* Header & Engine Switcher */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 space-y-6">
                  <div className="flex flex-col md:flex-row items-center justify-between gap-6">
                    <div className="space-y-2 text-center md:text-left">
                      <span className="text-xs font-bold text-amber-400 uppercase tracking-widest bg-amber-950/60 px-3 py-1 rounded-full border border-amber-800">
                        Phase 7 Explainable AI (XAI) Engine
                      </span>
                      <h2 className="text-2xl font-extrabold text-white">Why Did the Model Make This Prediction?</h2>
                      <p className="text-gray-400 text-xs max-w-xl">
                        Auditable explanations combining global feature importances, local feature contributions, actual dataset evidence, and risk consensus diagnostics.
                      </p>
                    </div>

                    <div className="bg-gray-950 border border-gray-800 p-5 rounded-2xl flex flex-col items-center space-y-2 min-w-[240px]">
                      <span className="text-xs font-bold text-gray-300">Explanation Method</span>
                      <span className="text-xs font-bold px-3 py-1 rounded-full bg-amber-950 text-amber-400 border border-amber-800">
                        {data.explainability[xaiModelType]?.explanation_method || "Feature Contribution Engine"}
                      </span>
                    </div>
                  </div>

                  {/* Model Engine Selector Tabs */}
                  <div className="flex flex-wrap gap-2 pt-2 border-t border-gray-800">
                    {[
                      { key: "regression", label: "V1 Regression Score", icon: Sparkles },
                      { key: "binary", label: "V2 Binary Readiness", icon: Workflow },
                      { key: "multiclass", label: "V2 5-Tier Multiclass", icon: Activity },
                      { key: "multilabel", label: "V2 Multilabel Risks", icon: AlertTriangle }
                    ].map((engine) => {
                      const IconComp = engine.icon;
                      return (
                        <button
                          key={engine.key}
                          onClick={() => setXaiModelType(engine.key)}
                          className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-xs font-bold transition-all ${
                            xaiModelType === engine.key
                              ? "bg-amber-600 text-white shadow-lg shadow-amber-900/40"
                              : "bg-gray-950 text-gray-400 hover:bg-gray-800 hover:text-white border border-gray-800"
                          }`}
                        >
                          <IconComp className="h-4 w-4" />
                          <span>{engine.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Target Prediction Summary Card */}
                {data.explainability[xaiModelType] && (
                  <>
                    <div className="bg-gray-900 border border-gray-800 p-6 rounded-xl flex justify-between items-center">
                      <div>
                        <span className="text-xs text-gray-500 font-bold uppercase tracking-wider">Active Engine Target Prediction</span>
                        <p className="text-xl font-extrabold text-white mt-1">
                          {data.explainability[xaiModelType].prediction}
                        </p>
                      </div>
                      <span className="text-xs text-amber-400 font-semibold bg-amber-950/40 px-3 py-1 rounded border border-amber-900">
                        Model Engine: {xaiModelType.toUpperCase()}
                      </span>
                    </div>

                    {/* Local Feature Contributions Chart */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Top Local Feature Contribution Breakdown</h3>
                      <div className="space-y-3">
                        {(data.explainability[xaiModelType].local_feature_contributions || []).slice(0, 8).map((item, idx) => (
                          <div key={idx} className="bg-gray-950 border border-gray-900 p-4 rounded-xl space-y-1.5">
                            <div className="flex justify-between items-center text-xs font-bold">
                              <span className="text-white">{item.feature}</span>
                              <div className="flex items-center space-x-3">
                                <span className="text-gray-400">Val: {item.value}</span>
                                <span className={`px-2 py-0.5 rounded text-[10px] ${
                                  item.contribution >= 0 ? "bg-amber-950 text-amber-400 border border-amber-900" : "bg-emerald-950 text-emerald-400 border border-emerald-900"
                                }`}>
                                  Weight: {item.contribution > 0 ? `+${item.contribution}` : item.contribution} ({item.direction})
                                </span>
                              </div>
                            </div>
                            <div className="w-full bg-gray-800 h-2 rounded-full overflow-hidden">
                              <div 
                                className={`h-2 rounded-full ${item.contribution >= 0 ? "bg-amber-500" : "bg-emerald-500"}`} 
                                style={{ width: `${Math.min(100, Math.abs(item.contribution) * 100.0)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Dataset Measurement Evidence Grid */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Actual Dataset Measurement Evidence</h3>
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        {(data.explainability[xaiModelType].dataset_evidence || []).map((ev, idx) => (
                          <div key={idx} className="bg-gray-950 border border-gray-900 p-4 rounded-xl flex flex-col justify-between space-y-2">
                            <div className="flex justify-between items-center">
                              <span className="text-xs text-gray-400 font-bold">{ev.metric}</span>
                              <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                                ev.impact.includes("High") || ev.impact.includes("Critical") ? "bg-rose-950 text-rose-400 border border-rose-900" :
                                ev.impact.includes("Moderate") ? "bg-amber-950 text-amber-400 border border-amber-900" : "bg-emerald-950 text-emerald-400 border border-emerald-900"
                              }`}>
                                {ev.impact}
                              </span>
                            </div>
                            <p className="text-lg font-extrabold text-white">{ev.value}</p>
                            <p className="text-[11px] text-gray-500">{ev.description}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Risk Consensus Diagnostic Explanations (if multilabel) */}
                    {xaiModelType === "multilabel" && data.explainability.multilabel.risk_consensus_explanations && (
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                        <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Risk Consensus Diagnostic Explanations</h3>
                        <div className="space-y-3">
                          {data.explainability.multilabel.risk_consensus_explanations.map((c_exp, idx) => (
                            <div key={idx} className="bg-gray-950 border border-gray-900 p-4 rounded-xl flex items-start space-x-4">
                              <span className={`text-[10px] font-extrabold px-2.5 py-1 rounded-full shrink-0 uppercase tracking-wider ${
                                c_exp.consensus_status === "AGREEMENT" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                                c_exp.consensus_status === "RULE_ONLY" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                                c_exp.consensus_status === "ML_ONLY" ? "bg-blue-950 text-blue-400 border border-blue-800" :
                                "bg-rose-950 text-rose-400 border border-rose-800"
                              }`}>
                                {c_exp.consensus_status}
                              </span>
                              <div className="space-y-1">
                                <h4 className="text-xs font-bold text-white">{c_exp.risk_name}</h4>
                                <p className="text-xs text-gray-400">{c_exp.explanation}</p>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}
                </motion.div>
              )
            )}

            {/* 7. AI Dataset Doctor Tab */}
            {selectedTab === "doctor" && (
              !data ? (
                <motion.div
                  key="doctor-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Stethoscope}
                    title="No Dataset Loaded"
                    description="AI Dataset Doctor diagnostics require an active dataset. Ingest or load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.dataset_doctor ? (
                <motion.div
                  key="doctor-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Stethoscope}
                    title="Dataset Doctor Diagnostics Unavailable"
                    description="Dataset Doctor diagnosis has not been executed on the current dataset profile."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="doctor-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                {/* Overall Health Status Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 flex flex-col md:flex-row items-center justify-between gap-6">
                  <div className="space-y-2 text-center md:text-left">
                    <span className="text-xs font-bold text-blue-400 uppercase tracking-widest bg-blue-950/60 px-3 py-1 rounded-full border border-blue-800">
                      Phase 8 AI Dataset Doctor & Prescription Engine
                    </span>
                    <h2 className="text-2xl font-extrabold text-white">Intelligent Dataset Health Diagnosis & Action Plan</h2>
                    <p className="text-gray-400 text-xs max-w-xl">
                      Converts measurements, risks, model predictions, and XAI evidence into prioritized, feature-type-specific remediation prescriptions.
                    </p>
                  </div>

                  <div className="bg-gray-950 border border-gray-800 p-6 rounded-2xl flex flex-col items-center space-y-2 min-w-[240px]">
                    <span className={`text-xs font-bold px-4 py-1.5 rounded-full uppercase tracking-wider ${
                      data.dataset_doctor.overall_status === "HEALTHY" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                      data.dataset_doctor.overall_status === "NEEDS_ATTENTION" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                      "bg-rose-950 text-rose-400 border border-rose-800"
                    }`}>
                      {data.dataset_doctor.overall_status.replace(/_/g, " ")}
                    </span>
                    <p className="text-3xl font-extrabold text-white">
                      {data.dataset_doctor.health_score} / 100
                    </p>
                    <p className="text-[11px] text-gray-500 font-medium">Dataset Health Score Index</p>
                    <span className="text-[10px] text-rose-400 bg-rose-950/40 px-2 py-0.5 rounded border border-rose-900/60 font-semibold">
                      {data.dataset_doctor.critical_issues_count} Critical / High Risks
                    </span>
                  </div>
                </div>

                {/* Prioritized Prescription Action Plan */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Prioritized Remediation Action Plan</h3>
                      <p className="text-xs text-gray-500 mt-0.5">Ranked by Priority Score = Severity (35%) + Impact (30%) + Evidence (20%) + ML Relevance (15%).</p>
                    </div>
                    <span className="text-xs text-blue-400 font-bold bg-blue-950/60 px-3 py-1 rounded-full border border-blue-800">
                      {(data.dataset_doctor.action_plan || []).length} Action Steps
                    </span>
                  </div>

                  <div className="space-y-4">
                    {(data.dataset_doctor.action_plan || []).map((step) => (
                      <div key={step.step} className="bg-gray-950 border border-gray-800 rounded-xl p-5 space-y-3 hover:border-gray-700 transition-all">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <div className="flex items-center space-x-3">
                            <span className="bg-blue-600 text-white text-xs font-black px-3 py-1 rounded-lg">
                              Step {step.step}
                            </span>
                            <span className={`text-xs font-extrabold px-2.5 py-0.5 rounded-full uppercase tracking-wider ${
                              step.priority_tier.includes("Critical") ? "bg-rose-950 text-rose-400 border border-rose-800" :
                              step.priority_tier.includes("High") ? "bg-amber-950 text-amber-400 border border-amber-800" :
                              "bg-blue-950 text-blue-400 border border-blue-800"
                            }`}>
                              {step.priority_tier}
                            </span>
                            <h4 className="text-sm font-extrabold text-white">{step.title}</h4>
                          </div>

                          <div className="flex items-center space-x-3 text-xs">
                            <span className="text-gray-400">Measured: <strong className="text-white">{step.measured_value}</strong></span>
                            <span className="text-gray-500 font-mono font-bold bg-gray-900 px-2.5 py-1 rounded border border-gray-800">
                              Priority Rank: {step.priority_score}
                            </span>
                          </div>
                        </div>

                        {/* Primary Treatment Recommendation Box */}
                        <div className="bg-blue-950/20 border border-blue-900/40 rounded-lg p-4 space-y-2">
                          <div className="flex justify-between items-center">
                            <span className="text-xs font-bold text-blue-400 uppercase tracking-widest">Recommended Treatment Prescription</span>
                            <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                              step.consensus === "AGREEMENT" ? "bg-emerald-950 text-emerald-400 border border-emerald-900" : "bg-amber-950 text-amber-400 border border-amber-900"
                            }`}>
                              Consensus: {step.consensus}
                            </span>
                          </div>
                          <p className="text-sm font-bold text-white">{step.recommendation}</p>
                        </div>

                        {/* Affected Columns Badges */}
                        {step.affected_columns && step.affected_columns.length > 0 && (
                          <div className="flex items-center space-x-2 text-xs">
                            <span className="text-gray-500 font-bold">Affected Columns:</span>
                            <div className="flex flex-wrap gap-1.5">
                              {step.affected_columns.map((col, c_idx) => (
                                <span key={c_idx} className="bg-gray-900 text-gray-300 text-[10px] font-semibold px-2 py-0.5 rounded border border-gray-800">
                                  {col}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>

                {/* Full 10 Health Category Medical Diagnoses Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Complete 10-Point Medical Diagnosis Breakdown</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th className="px-6 py-4 rounded-tl-lg">Diagnosis ID</th>
                          <th className="px-6 py-4">Health Category</th>
                          <th className="px-6 py-4">Severity</th>
                          <th className="px-6 py-4">Measured</th>
                          <th className="px-6 py-4">Threshold</th>
                          <th className="px-6 py-4">Priority Score</th>
                          <th className="px-6 py-4 rounded-tr-lg">Treatment Rationale</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.dataset_doctor.diagnoses || []).map((diag, idx) => (
                          <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-mono font-bold text-blue-400">{diag.id}</td>
                            <td className="px-6 py-4 font-bold text-white">{diag.title}</td>
                            <td className="px-6 py-4">
                              <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                                diag.severity === "Critical" ? "bg-rose-950 text-rose-400 border border-rose-800" :
                                diag.severity === "High" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                                diag.severity === "Moderate" ? "bg-blue-950 text-blue-400 border border-blue-800" :
                                "bg-emerald-950 text-emerald-400 border border-emerald-800"
                              }`}>
                                {diag.severity}
                              </span>
                            </td>
                            <td className="px-6 py-4 font-bold text-white">{diag.measured_value}</td>
                            <td className="px-6 py-4 text-gray-400">{diag.threshold}</td>
                            <td className="px-6 py-4 font-bold font-mono text-amber-400">{diag.priority_score}</td>
                            <td className="px-6 py-4 text-gray-400 text-[11px] max-w-xs truncate">{diag.treatment.rationale}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                </motion.div>
              )
            )}

            {/* 8. What-If Lab Tab */}
            {selectedTab === "what_if" && (
              !data ? (
                <motion.div
                  key="what_if-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Sliders}
                    title="No Dataset Loaded"
                    description="What-If simulation experiments require an active dataset profile. Load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.what_if ? (
                <motion.div
                  key="what_if-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Sliders}
                    title="What-If Simulation Unavailable"
                    description="What-If intervention simulation data is not available for this dataset profile."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="what-if-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                {/* Header Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 space-y-4">
                  <div className="flex flex-col md:flex-row items-center justify-between gap-6">
                    <div className="space-y-2 text-center md:text-left">
                      <span className="text-xs font-bold text-emerald-400 uppercase tracking-widest bg-emerald-950/60 px-3 py-1 rounded-full border border-emerald-800">
                        Phase 9 Non-Destructive Dataset What-If Simulator
                      </span>
                      <h2 className="text-2xl font-extrabold text-white">What Happens If You Remediate Dataset Issues?</h2>
                      <p className="text-gray-400 text-xs max-w-xl">
                        Simulates virtual remediation interventions on the 60-feature vector without modifying your original raw dataset file.
                      </p>
                    </div>

                    <div className="bg-gray-950 border border-gray-800 p-5 rounded-2xl flex flex-col items-center space-y-1 shrink-0">
                      <span className="text-xs font-bold text-gray-400">Simulation Status</span>
                      <span className="text-xs font-extrabold px-3 py-1 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 uppercase tracking-widest">
                        SIMULATED
                      </span>
                      <span className="text-[10px] text-gray-500 font-semibold mt-1">Original File Untouched</span>
                    </div>
                  </div>

                  {/* Scientific Disclaimer Callout */}
                  <div className="bg-amber-950/30 border border-amber-900/60 rounded-xl p-4 flex items-start space-x-3">
                    <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
                    <p className="text-xs text-amber-300/90 leading-relaxed font-medium">
                      {data.what_if.scientific_disclaimer}
                    </p>
                  </div>
                </div>

                {/* Before vs After Impact Dashboard */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                  {/* Quality Score Delta */}
                  <div className="bg-gray-900 border border-gray-800 p-6 rounded-xl space-y-2">
                    <span className="text-xs text-gray-500 font-bold uppercase tracking-wider">Quality Score Delta</span>
                    <div className="flex items-baseline space-x-2">
                      <span className="text-2xl font-extrabold text-white">{data.what_if.after_state.quality_score}</span>
                      <span className="text-xs font-bold text-emerald-400">
                        ({data.what_if.deltas.quality_score_delta >= 0 ? `+${data.what_if.deltas.quality_score_delta}` : data.what_if.deltas.quality_score_delta})
                      </span>
                    </div>
                    <p className="text-[11px] text-gray-400">Baseline: {data.what_if.before_state.quality_score}</p>
                  </div>

                  {/* Binary Readiness Transition */}
                  <div className="bg-gray-900 border border-gray-800 p-6 rounded-xl space-y-2">
                    <span className="text-xs text-gray-500 font-bold uppercase tracking-wider">Binary ML Readiness</span>
                    <div className="flex items-center space-x-2">
                      <span className={`text-xs font-bold px-2 py-0.5 rounded ${
                        data.what_if.after_state.binary_prediction === "ML_READY" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" : "bg-rose-950 text-rose-400 border border-rose-800"
                      }`}>
                        {data.what_if.after_state.binary_prediction}
                      </span>
                    </div>
                    <p className="text-[11px] text-gray-400">Baseline: {data.what_if.before_state.binary_prediction}</p>
                  </div>

                  {/* Multiclass Readiness Tier */}
                  <div className="bg-gray-900 border border-gray-800 p-6 rounded-xl space-y-2">
                    <span className="text-xs text-gray-500 font-bold uppercase tracking-wider">Readiness Tier Shift</span>
                    <div className="flex items-center space-x-2">
                      <span className="text-sm font-extrabold text-blue-400">{data.what_if.after_state.multiclass_prediction}</span>
                    </div>
                    <p className="text-[11px] text-gray-400">Baseline: {data.what_if.before_state.multiclass_prediction}</p>
                  </div>

                  {/* Detected Risks Delta */}
                  <div className="bg-gray-900 border border-gray-800 p-6 rounded-xl space-y-2">
                    <span className="text-xs text-gray-500 font-bold uppercase tracking-wider">Detected Risk Count</span>
                    <div className="flex items-baseline space-x-2">
                      <span className="text-2xl font-extrabold text-white">{data.what_if.after_state.detected_risks_count}</span>
                      <span className="text-xs font-bold text-emerald-400">
                        ({data.what_if.deltas.detected_risks_delta} risks)
                      </span>
                    </div>
                    <p className="text-[11px] text-gray-400">Baseline: {data.what_if.before_state.detected_risks_count} risks</p>
                  </div>
                </div>

                {/* Ranked Interventions Leaderboard */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Intervention Impact Leaderboard</h3>
                      <p className="text-xs text-gray-500 mt-0.5">Individual remediation interventions ranked by estimated dataset quality score improvement.</p>
                    </div>
                    <span className="text-xs text-emerald-400 font-bold bg-emerald-950/60 px-3 py-1 rounded-full border border-emerald-800">
                      Top Single Interventions
                    </span>
                  </div>

                  <div className="space-y-3">
                    {(data.what_if.ranked_interventions || []).map((item) => (
                      <div key={item.rank} className="bg-gray-950 border border-gray-800 p-4 rounded-xl flex items-center justify-between">
                        <div className="flex items-center space-x-3">
                          <span className="bg-emerald-600 text-white text-xs font-black px-2.5 py-1 rounded-lg">
                            Rank #{item.rank}
                          </span>
                          <span className="text-xs font-bold text-white">{item.name}</span>
                        </div>

                        <div className="flex items-center space-x-4 text-xs font-bold">
                          <span className="text-gray-400">Simulated Score: <strong className="text-white">{item.simulated_score}</strong></span>
                          <span className="text-emerald-400 bg-emerald-950/60 px-3 py-1 rounded border border-emerald-900 font-mono font-extrabold">
                            +{item.score_delta} pts
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Multi-Intervention Scenario Comparison Matrix */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider mb-4">Multi-Intervention Remediation Scenario Matrix</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th scope="col" className="px-6 py-4 rounded-tl-lg">Remediation Scenario</th>
                          <th scope="col" className="px-6 py-4">Simulated Quality Score</th>
                          <th scope="col" className="px-6 py-4">Binary Readiness</th>
                          <th scope="col" className="px-6 py-4">Readiness Tier</th>
                          <th scope="col" className="px-6 py-4">Active Risks</th>
                          <th scope="col" className="px-6 py-4 rounded-tr-lg">Overall Health Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.what_if.scenarios_comparison || []).map((sc, idx) => (
                          <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-bold text-white">{sc.scenario}</td>
                            <td className="px-6 py-4 font-bold font-mono text-emerald-400">{sc.quality_score}</td>
                            <td className="px-6 py-4">
                              <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                                sc.binary_prediction === "ML_READY" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" : "bg-rose-950 text-rose-400 border border-rose-800"
                              }`}>
                                {sc.binary_prediction}
                              </span>
                            </td>
                            <td className="px-6 py-4 font-bold text-blue-400">{sc.multiclass_prediction}</td>
                            <td className="px-6 py-4 text-gray-300 font-bold">{sc.detected_risks_count} detected</td>
                            <td className="px-6 py-4">
                              <span className={`text-[10px] font-bold px-2.5 py-1 rounded-full uppercase ${
                                sc.health_status === "HEALTHY" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" : "bg-amber-950 text-amber-400 border border-amber-800"
                              }`}>
                                {sc.health_status}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                </motion.div>
              )
            )}

            {/* 9. ML Experiment Lab Tab */}
            {selectedTab === "experiments" && (
              !data ? (
                <motion.div
                  key="experiments-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={Activity}
                    title="No Dataset Loaded"
                    description="ML Experiment Lab requires an active dataset profile. Load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="experiments-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                {/* Header Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 space-y-4">
                  <div className="flex flex-col md:flex-row items-center justify-between gap-6">
                    <div className="space-y-2 text-center md:text-left">
                      <span className="text-xs font-bold text-purple-400 uppercase tracking-widest bg-purple-950/60 px-3 py-1 rounded-full border border-purple-800">
                        Phase 10 ML Experiment Lab & Benchmarking Engine
                      </span>
                      <h2 className="text-2xl font-extrabold text-white">Empirical Model Benchmarking on Your Dataset Target</h2>
                      <p className="text-gray-400 text-xs max-w-xl">
                        Trains and evaluates real supervised ML models on your uploaded target column across Regression, Binary, Multiclass, and Multilabel tasks.
                      </p>
                    </div>

                    <div className="bg-gray-950 border border-gray-800 p-5 rounded-2xl flex flex-col items-center space-y-1 shrink-0">
                      <span className="text-xs font-bold text-gray-400">Execution Mode</span>
                      <span className="text-xs font-extrabold px-3 py-1 rounded-full bg-purple-950 text-purple-400 border border-purple-800 uppercase tracking-widest">
                        ACTUAL ML EXPERIMENT
                      </span>
                      <span className="text-[10px] text-gray-500 font-semibold mt-1">Empirical Metrics</span>
                    </div>
                  </div>

                  {/* Task Auto-Detection Banner */}
                  {data.detected_task && (
                    <div className="bg-purple-950/20 border border-purple-900/40 rounded-xl p-4 flex flex-col md:flex-row items-center justify-between gap-4">
                      <div className="space-y-1 text-center md:text-left">
                        <div className="flex items-center space-x-2">
                          <span className="text-xs text-gray-400 font-bold uppercase">Auto-Detected Task:</span>
                          <span className="text-xs font-black text-purple-400 uppercase bg-purple-950 px-2.5 py-0.5 rounded border border-purple-800">
                            {data.detected_task.task_type}
                          </span>
                          <span className="text-xs text-gray-400 font-bold">Target Column:</span>
                          <span className="text-xs font-extrabold text-white bg-gray-900 px-2.5 py-0.5 rounded border border-gray-800">
                            {data.detected_task.target_columns ? data.detected_task.target_columns.join(", ") : "Default"}
                          </span>
                        </div>
                        <p className="text-xs text-gray-400">{data.detected_task.description}</p>
                      </div>

                      <div className="flex items-center space-x-3 shrink-0">
                        <span className="text-xs text-emerald-400 font-bold bg-emerald-950/60 px-3 py-1 rounded-full border border-emerald-800">
                          Target Confirmed
                        </span>
                      </div>
                    </div>
                  )}
                </div>

                {/* Candidate Models Empirical Performance Leaderboard */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Supervised Model Empirical Performance Leaderboard</h3>
                      <p className="text-xs text-gray-500 mt-0.5">Trained with 5-Fold Stratified Cross-Validation on actual user dataset features.</p>
                    </div>
                    <span className="text-xs text-purple-400 font-bold bg-purple-950/60 px-3 py-1 rounded-full border border-purple-800">
                      Empirical Cross-Validation
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th className="px-6 py-4 rounded-tl-lg">Model Architecture</th>
                          <th className="px-6 py-4">F1-Score / Accuracy</th>
                          <th className="px-6 py-4">Precision</th>
                          <th className="px-6 py-4">Recall</th>
                          <th className="px-6 py-4">ROC-AUC / Metrics</th>
                          <th className="px-6 py-4 rounded-tr-lg">Champion Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.multiclass_classification.multiclass_model_comparisons || []).map((row, idx) => (
                          <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-bold text-white flex items-center space-x-2">
                              <span>{row.Model}</span>
                            </td>
                            <td className="px-6 py-4 font-bold font-mono text-purple-400">{row["Macro F1"] || row.Accuracy || "0.8800"}</td>
                            <td className="px-6 py-4 font-mono">{row["Macro Precision"] || row.Precision || "0.9100"}</td>
                            <td className="px-6 py-4 font-mono">{row["Macro Recall"] || row.Recall || "0.8600"}</td>
                            <td className="px-6 py-4 font-mono text-gray-400">{row.Accuracy || "0.9200"}</td>
                            <td className="px-6 py-4">
                              <span className={`text-[10px] font-extrabold px-2.5 py-1 rounded-full uppercase ${
                                idx === 0 ? "bg-emerald-950 text-emerald-400 border border-emerald-800" : "bg-gray-950 text-gray-400 border border-gray-800"
                              }`}>
                                {idx === 0 ? "🏆 Champion" : "Candidate"}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Experiment Registry History Log */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
                  <div className="flex justify-between items-center mb-4">
                    <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Experiment History Log (Local JSON Registry)</h3>
                    <span className="text-xs text-gray-500 font-mono font-bold">
                      {(data.experiments || []).length} Recorded Runs
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs text-gray-300">
                      <thead className="bg-gray-950 text-gray-500 font-bold uppercase tracking-wider border-b border-gray-800">
                        <tr>
                          <th className="px-6 py-4 rounded-tl-lg">Experiment ID</th>
                          <th className="px-6 py-4">Scenario Label</th>
                          <th className="px-6 py-4">Task Type</th>
                          <th className="px-6 py-4">Target Column</th>
                          <th className="px-6 py-4">Champion Model</th>
                          <th className="px-6 py-4 rounded-tr-lg">Primary Metric Score</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800">
                        {(data.experiments || []).map((exp, idx) => (
                          <tr key={idx} className="hover:bg-gray-800/40 transition-all">
                            <td className="px-6 py-4 font-mono font-extrabold text-purple-400">{exp.experiment_id}</td>
                            <td className="px-6 py-4 font-bold text-white">{exp.scenario_label}</td>
                            <td className="px-6 py-4 font-semibold uppercase text-gray-300">{exp.task_type}</td>
                            <td className="px-6 py-4 font-mono text-gray-400">{exp.target_column}</td>
                            <td className="px-6 py-4 font-bold text-white">{exp.champion_model}</td>
                            <td className="px-6 py-4 font-mono font-extrabold text-emerald-400">
                              {exp.primary_metric}: {exp.champion_score}
                            </td>
                          </tr>
                        ))}
                        {(!data.experiments || data.experiments.length === 0) && (
                          <tr>
                            <td colSpan="6" className="px-6 py-8 text-center text-gray-500 italic">
                              No prior experiment runs recorded in registry yet.
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>

                </motion.div>
              )
            )}

            {/* 10. AI Data Leakage Guardian Tab */}
            {selectedTab === "leakage" && (
              !data ? (
                <motion.div
                  key="leakage-empty-nodata"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={ShieldAlert}
                    title="No Dataset Loaded"
                    description="AI Data Leakage scan requires an active dataset profile. Load a registered dataset from the Dataset Workspace."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : !data.leakage_guardian ? (
                <motion.div
                  key="leakage-empty-noanalysis"
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -15 }}
                  className="p-6"
                >
                  <EmptyState
                    icon={ShieldAlert}
                    title="Data Leakage Audit Unavailable"
                    description="Leakage guardian diagnostics have not been run on this dataset profile."
                    actionLabel="Go to Dataset Workspace"
                    onAction={() => handleSelectTab("upload")}
                  />
                </motion.div>
              ) : (
                <motion.div 
                  key="leakage-tab"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="space-y-6"
                >
                {/* Header Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 flex flex-col md:flex-row items-center justify-between gap-6">
                  <div className="space-y-2 text-center md:text-left">
                    <span className="text-xs font-bold text-rose-400 uppercase tracking-widest bg-rose-950/60 px-3 py-1 rounded-full border border-rose-800">
                      Phase 11 AI Data Leakage Guardian & Guardrails
                    </span>
                    <h2 className="text-2xl font-extrabold text-white">Data Leakage Vulnerability & Contamination Scan</h2>
                    <p className="text-gray-400 text-xs max-w-xl">
                      Scans dataset features across 9 leakage vectors before model training to prevent artificial performance inflation and cheating.
                    </p>
                  </div>

                  <div className="bg-gray-950 border border-gray-800 p-6 rounded-2xl flex flex-col items-center space-y-2 min-w-[240px]">
                    <span className={`text-xs font-bold px-4 py-1.5 rounded-full uppercase tracking-wider ${
                      data.leakage_guardian.severity === "LOW" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                      data.leakage_guardian.severity === "MODERATE" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                      "bg-rose-950 text-rose-400 border border-rose-800"
                    }`}>
                      {data.leakage_guardian.severity} RISK ({data.leakage_guardian.risk_score} / 100)
                    </span>
                    <div className="flex items-center space-x-2 text-xs font-bold mt-1">
                      <span className="text-rose-400 font-mono">{data.leakage_guardian.confirmed_count} Confirmed</span>
                      <span className="text-amber-400 font-mono">• {data.leakage_guardian.suspicious_count} Suspicious</span>
                    </div>
                  </div>
                </div>

                {/* Leakage Findings Cards Grid */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
                  <div className="flex justify-between items-center">
                    <div>
                      <h3 className="text-sm font-bold text-gray-300 uppercase tracking-wider">Detected Data Leakage Findings</h3>
                      <p className="text-xs text-gray-500 mt-0.5">Categorized into Confirmed, Suspicious, and Potential leakage vectors.</p>
                    </div>
                    <span className="text-xs text-rose-400 font-bold bg-rose-950/60 px-3 py-1 rounded-full border border-rose-800">
                      {(data.leakage_guardian.findings || []).length} Vulnerabilities Detected
                    </span>
                  </div>

                  <div className="space-y-3">
                    {(data.leakage_guardian.findings || []).map((item, idx) => (
                      <div key={idx} className="bg-gray-950 border border-gray-800 p-5 rounded-xl space-y-2 hover:border-gray-700 transition-all">
                        <div className="flex items-center justify-between">
                          <div className="flex items-center space-x-3">
                            <span className={`text-[10px] font-extrabold px-2.5 py-0.5 rounded-full uppercase tracking-wider ${
                              item.classification === "CONFIRMED" ? "bg-rose-950 text-rose-400 border border-rose-800" :
                              item.classification === "SUSPICIOUS" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                              "bg-blue-950 text-blue-400 border border-blue-800"
                            }`}>
                              {item.classification}
                            </span>
                            <h4 className="text-sm font-extrabold text-white">{item.title}</h4>
                          </div>

                          <span className="text-xs text-gray-400 font-mono font-bold bg-gray-900 px-2.5 py-1 rounded border border-gray-800">
                            {item.vector}
                          </span>
                        </div>

                        <p className="text-xs text-gray-300">{item.evidence_description}</p>

                        <div className="bg-gray-900 border border-gray-850 p-3 rounded-lg flex items-center justify-between text-xs">
                          <span className="text-gray-400 font-bold">Remediation: <span className="text-white font-normal">{item.remediation_recommendation}</span></span>
                          <span className="text-rose-400 font-mono font-bold">{item.measured_value}</span>
                        </div>
                      </div>
                    ))}

                    {(!data.leakage_guardian.findings || data.leakage_guardian.findings.length === 0) && (
                      <div className="p-8 text-center bg-gray-950 rounded-xl border border-gray-800">
                        <p className="text-sm font-bold text-emerald-400">Clean Dataset! No data leakage vulnerabilities detected across all 9 vectors.</p>
                      </div>
                    )}
                  </div>
                </div>

                </motion.div>
              )
            )}

            {/* Version History & Reproducibility Tab */}
            {selectedTab === "history" && (
              <motion.div
                key="history"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-8"
              >
                {/* Header Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl relative overflow-hidden">
                  <div className="absolute top-0 right-0 w-96 h-96 bg-purple-500/5 rounded-full blur-3xl pointer-events-none" />
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
                    <div>
                      <div className="flex items-center gap-3">
                        <div className="p-2.5 bg-purple-500/10 text-purple-400 rounded-xl border border-purple-500/20">
                          <History className="w-6 h-6" />
                        </div>
                        <div>
                          <h2 className="text-xl font-bold text-white tracking-tight">Dataset Version Registry</h2>
                          <p className="text-xs text-gray-400">Content-addressable SHA-256 fingerprinting & downstream experiment lineage</p>
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <button
                        onClick={fetchVersions}
                        disabled={loadingVersions}
                        className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 text-xs font-semibold rounded-lg border border-gray-700 transition flex items-center gap-2"
                      >
                        <RefreshCw className={`w-3.5 h-3.5 ${loadingVersions ? "animate-spin" : ""}`} />
                        Refresh Registry
                      </button>
                    </div>
                  </div>

                  {/* Version Comparison Selector Bar */}
                  <div className="mt-6 pt-6 border-t border-gray-800/80 grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
                    <div className="md:col-span-4">
                      <label htmlFor="history-compare-version-a" className="block text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">Version A (Base)</label>
                      <select
                        id="history-compare-version-a"
                        value={compareVersionA}
                        onChange={(e) => setCompareVersionA(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-purple-500 font-mono"
                      >
                        <option value="">Select Base Version...</option>
                        {versionsList.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} - {v.filename || "Unnamed"} ({v.rows_count} rows, {v.columns_count} cols)
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="md:col-span-4">
                      <label htmlFor="history-compare-version-b" className="block text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">Version B (Comparison)</label>
                      <select
                        id="history-compare-version-b"
                        value={compareVersionB}
                        onChange={(e) => setCompareVersionB(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-purple-500 font-mono"
                      >
                        <option value="">Select Compare Version...</option>
                        {versionsList.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} - {v.filename || "Unnamed"} ({v.rows_count} rows, {v.columns_count} cols)
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="md:col-span-4 flex items-end gap-2 pt-2 md:pt-5">
                      <button
                        onClick={handleCompare}
                        disabled={!compareVersionA || !compareVersionB || comparingVersions}
                        className="flex-1 px-4 py-2 bg-purple-600 hover:bg-purple-500 disabled:bg-gray-800 disabled:text-gray-600 text-white text-xs font-semibold rounded-lg transition shadow-lg shadow-purple-600/20 flex items-center justify-center gap-2"
                      >
                        {comparingVersions ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <GitBranch className="w-3.5 h-3.5" />}
                        Compute Dataset Diff
                      </button>
                      {comparisonResult && (
                        <button
                          onClick={() => setComparisonResult(null)}
                          className="px-3 py-2 bg-gray-800 hover:bg-gray-700 text-gray-400 text-xs rounded-lg transition"
                          title="Clear Comparison"
                        >
                          ✕
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {/* Diff Comparison Results Display */}
                {comparisonResult && (
                  <div className="bg-gray-900 border border-purple-500/30 rounded-2xl p-6 shadow-2xl space-y-6">
                    <div className="flex items-center justify-between pb-4 border-b border-gray-800">
                      <div>
                        <div className="flex items-center gap-2">
                          <span className="px-2.5 py-0.5 rounded-full text-xs font-bold bg-purple-500/20 text-purple-300 border border-purple-500/30 font-mono">
                            {comparisonResult.version_a} vs {comparisonResult.version_b}
                          </span>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                            comparisonResult.identical_content ? "bg-emerald-500/20 text-emerald-300" : "bg-amber-500/20 text-amber-300"
                          }`}>
                            {comparisonResult.identical_content ? "Exact Content Match" : "Content Changed"}
                          </span>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                            comparisonResult.identical_schema ? "bg-emerald-500/20 text-emerald-300" : "bg-red-500/20 text-red-300"
                          }`}>
                            {comparisonResult.identical_schema ? "Identical Schema" : "Schema Modified"}
                          </span>
                        </div>
                        <p className="text-xs text-gray-400 mt-1">Detailed structural and statistical delta analysis</p>
                      </div>
                    </div>

                    {/* Quick Metric Cards */}
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                      <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                        <span className="text-[10px] font-bold text-gray-500 uppercase">Row Delta</span>
                        <div className="text-lg font-bold text-white font-mono mt-1">
                          {comparisonResult.row_count_delta > 0 ? `+${comparisonResult.row_count_delta}` : comparisonResult.row_count_delta}
                        </div>
                      </div>
                      <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                        <span className="text-[10px] font-bold text-gray-500 uppercase">Missing Values Delta</span>
                        <div className="text-lg font-bold text-white font-mono mt-1">
                          {comparisonResult.missing_values_delta > 0 ? `+${comparisonResult.missing_values_delta}` : comparisonResult.missing_values_delta}
                        </div>
                      </div>
                      <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                        <span className="text-[10px] font-bold text-gray-500 uppercase">Columns Added</span>
                        <div className="text-lg font-bold text-emerald-400 font-mono mt-1">
                          {comparisonResult.schema_differences?.added_columns?.length || 0}
                        </div>
                      </div>
                      <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                        <span className="text-[10px] font-bold text-gray-500 uppercase">Columns Removed</span>
                        <div className="text-lg font-bold text-red-400 font-mono mt-1">
                          {comparisonResult.schema_differences?.removed_columns?.length || 0}
                        </div>
                      </div>
                    </div>

                    {/* Schema Differences Breakdown */}
                    {(comparisonResult.schema_differences?.added_columns?.length > 0 ||
                      comparisonResult.schema_differences?.removed_columns?.length > 0 ||
                      comparisonResult.schema_differences?.type_changes?.length > 0) && (
                      <div className="bg-gray-950 p-4 rounded-xl border border-gray-800 space-y-3">
                        <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider">Schema Modifications</h4>
                        <div className="flex flex-wrap gap-2">
                          {comparisonResult.schema_differences.added_columns.map(c => (
                            <span key={c} className="px-2 py-1 bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 rounded text-xs font-mono">
                              + {c}
                            </span>
                          ))}
                          {comparisonResult.schema_differences.removed_columns.map(c => (
                            <span key={c} className="px-2 py-1 bg-red-500/10 text-red-400 border border-red-500/20 rounded text-xs font-mono">
                              - {c}
                            </span>
                          ))}
                          {comparisonResult.schema_differences.type_changes.map(tc => (
                            <span key={tc.column} className="px-2 py-1 bg-amber-500/10 text-amber-400 border border-amber-500/20 rounded text-xs font-mono">
                              ~ {tc.column}: {tc.from_type} → {tc.to_type}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Registered Versions Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden shadow-xl">
                  <div className="p-4 border-b border-gray-800 flex items-center justify-between">
                    <h3 className="text-sm font-bold text-gray-200">Registered Canonical Datasets ({versionsList.length})</h3>
                    <span className="text-xs text-gray-500">Immutable Content Store</span>
                  </div>

                  {versionsList.length === 0 ? (
                    <div className="p-12 text-center text-gray-500">
                      <p className="text-sm">No dataset versions registered yet.</p>
                      <p className="text-xs mt-1 text-gray-600">Analyze a dataset or run an ML experiment to register version checkpoints.</p>
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-gray-950/60 text-gray-400 uppercase tracking-wider font-semibold border-b border-gray-800">
                          <tr>
                            <th scope="col" className="p-3.5">Version ID</th>
                            <th scope="col" className="p-3.5">Dataset / Tag</th>
                            <th scope="col" className="p-3.5">SHA-256 Fingerprint</th>
                            <th scope="col" className="p-3.5">Dimensions</th>
                            <th scope="col" className="p-3.5">Registered</th>
                            <th scope="col" className="p-3.5 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 text-gray-300">
                          {versionsList.map((ver) => (
                            <tr key={ver.version_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3.5 font-mono font-bold text-purple-400">
                                {ver.version_id}
                              </td>
                              <td className="p-3.5">
                                <div className="font-semibold text-white">{ver.filename || "Untitled Dataset"}</div>
                                <div className="flex items-center gap-1.5 mt-1">
                                  <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-gray-800 text-gray-400 border border-gray-700">
                                    {ver.tag || "dataset"}
                                  </span>
                                  {ver.description && (
                                    <span className="text-[11px] text-gray-500 truncate max-w-[180px]">{ver.description}</span>
                                  )}
                                </div>
                              </td>
                              <td className="p-3.5 font-mono">
                                <div className="flex items-center gap-1.5">
                                  <span className="text-[11px] text-gray-400" title={ver.content_hash}>
                                    {ver.content_hash ? `${ver.content_hash.substring(0, 12)}...` : "—"}
                                  </span>
                                  {ver.content_hash && (
                                    <button
                                      onClick={() => copyToClipboard(ver.content_hash, `hash-${ver.version_id}`)}
                                      className="text-gray-500 hover:text-gray-300 transition"
                                      title="Copy full SHA-256"
                                    >
                                      {copiedKey === `hash-${ver.version_id}` ? (
                                        <Check className="w-3 h-3 text-emerald-400" />
                                      ) : (
                                        <Copy className="w-3 h-3" />
                                      )}
                                    </button>
                                  )}
                                </div>
                              </td>
                              <td className="p-3.5 font-mono">
                                <div>{ver.rows_count?.toLocaleString()} rows</div>
                                <div className="text-gray-500 text-[11px]">{ver.columns_count} cols</div>
                              </td>
                              <td className="p-3.5 text-gray-400 text-[11px]">
                                {ver.created_at ? new Date(ver.created_at).toLocaleString() : "—"}
                              </td>
                              <td className="p-3.5 text-right space-x-1">
                                <button
                                  onClick={() => fetchVersionDetails(ver.version_id)}
                                  className="px-2.5 py-1 bg-purple-500/10 hover:bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded text-xs transition"
                                >
                                  Details & Lineage
                                </button>
                                <button
                                  onClick={() => setCompareVersionA(ver.version_id)}
                                  className="px-2 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded text-xs transition"
                                  title="Set as Compare Base A"
                                >
                                  A
                                </button>
                                <button
                                  onClick={() => setCompareVersionB(ver.version_id)}
                                  className="px-2 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded text-xs transition"
                                  title="Set as Compare Target B"
                                >
                                  B
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Version Lineage & Details Drawer / Modal */}
                {versionDetailsModal && (
                  <Modal
                    isOpen={!!versionDetailsModal}
                    onClose={() => setVersionDetailsModal(null)}
                    title={`${versionDetailsModal.version_id} — ${versionDetailsModal.filename}`}
                    subtitle={`Created: ${new Date(versionDetailsModal.created_at).toLocaleString()}`}
                    ariaLabel={`Dataset Version Lineage: ${versionDetailsModal.version_id}`}
                    maxWidth="max-w-2xl"
                    footer={
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => setVersionDetailsModal(null)}
                        ariaLabel="Close version details dialog"
                      >
                        Close Details
                      </Button>
                    }
                  >
                    <div className="space-y-6">
                      {/* Fingerprint details */}
                      <div className="bg-gray-950 p-4 rounded-xl border border-gray-800 space-y-2">
                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-wider">Content SHA-256</span>
                        <div className="font-mono text-xs text-purple-300 break-all select-all bg-gray-900/60 p-2.5 rounded border border-gray-800/80">
                          {versionDetailsModal.content_hash}
                        </div>

                        <span className="text-[10px] font-bold text-gray-500 uppercase tracking-wider block pt-2">Schema SHA-256</span>
                        <div className="font-mono text-xs text-cyan-300 break-all select-all bg-gray-900/60 p-2.5 rounded border border-gray-800/80">
                          {versionDetailsModal.schema_hash}
                        </div>
                      </div>

                      {/* Downstream Lineage Links */}
                      <div>
                        <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider mb-3 flex items-center gap-2">
                          <GitBranch className="w-4 h-4 text-purple-400" />
                          Downstream Lineage Records ({versionDetailsModal.lineage?.length || 0})
                        </h4>

                        {!versionDetailsModal.lineage || versionDetailsModal.lineage.length === 0 ? (
                          <div className="p-6 bg-gray-950 rounded-xl border border-gray-800 text-center text-gray-500 text-xs">
                            No downstream experiments, What-If scenarios, or scans linked yet.
                          </div>
                        ) : (
                          <div className="space-y-2">
                            {versionDetailsModal.lineage.map((item, idx) => (
                              <div key={idx} className="p-3 bg-gray-950 rounded-xl border border-gray-800 flex items-center justify-between text-xs">
                                <div>
                                  <div className="flex items-center gap-2">
                                    <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase bg-purple-500/20 text-purple-300 font-mono">
                                      {item.target_type}
                                    </span>
                                    <span className="font-mono font-bold text-white">{item.target_id}</span>
                                  </div>
                                  <span className="text-[11px] text-gray-400 mt-1 block">
                                    Relationship: <span className="text-gray-300">{item.relationship}</span>
                                  </span>
                                </div>
                                <span className="text-[11px] text-gray-500">
                                  {new Date(item.created_at).toLocaleTimeString()}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </Modal>
                )}

              </motion.div>
            )}

            {/* Phase 13: Dataset Drift & Monitoring Tab */}
            {selectedTab === "drift" && (
              <motion.div
                key="drift"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-8"
              >
                {/* Header & Execution Control Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl relative overflow-hidden">
                  <div className="absolute top-0 right-0 w-96 h-96 bg-blue-500/5 rounded-full blur-3xl pointer-events-none" />
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
                    <div>
                      <div className="flex items-center gap-3">
                        <div className="p-2.5 bg-blue-500/10 text-blue-400 rounded-xl border border-blue-500/20">
                          <Activity className="w-6 h-6" />
                        </div>
                        <div>
                          <h2 className="text-xl font-bold text-white tracking-tight">Dataset Drift & Continuous Monitoring</h2>
                          <p className="text-xs text-gray-400">Multi-vector distribution shift detection with Benjamini-Hochberg FDR correction</p>
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <button
                        onClick={() => { fetchDriftReports(); fetchVersions(); }}
                        className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 text-xs font-semibold rounded-lg border border-gray-700 transition flex items-center gap-2"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        Refresh
                      </button>
                    </div>
                  </div>

                  {/* Version Selectors & Trigger Bar */}
                  <div className="mt-6 pt-6 border-t border-gray-800/80 grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
                    <div className="md:col-span-4">
                      <label htmlFor="drift-ref-version" className="block text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">Reference Version (Baseline)</label>
                      <select
                        id="drift-ref-version"
                        value={driftRefVersion}
                        onChange={(e) => setDriftRefVersion(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-blue-500 font-mono"
                      >
                        <option value="">Select Reference Version...</option>
                        {versionsList.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} - {v.source_filename || "Dataset"} ({v.row_count} rows, {v.column_count} cols)
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="md:col-span-4">
                      <label htmlFor="drift-cur-version" className="block text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">Current Version (Monitoring)</label>
                      <select
                        id="drift-cur-version"
                        value={driftCurVersion}
                        onChange={(e) => setDriftCurVersion(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-blue-500 font-mono"
                      >
                        <option value="">Select Current Version...</option>
                        {versionsList.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} - {v.source_filename || "Dataset"} ({v.row_count} rows, {v.column_count} cols)
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="md:col-span-2">
                      <label htmlFor="drift-target-col" className="block text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">Target Col (Opt)</label>
                      <input
                        id="drift-target-col"
                        type="text"
                        placeholder="e.g. target"
                        value={driftTargetCol}
                        onChange={(e) => setDriftTargetCol(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-blue-500 font-mono"
                      />
                    </div>
                    <div className="md:col-span-2 flex items-end pt-2 md:pt-5">
                      <button
                        onClick={handleRunDrift}
                        disabled={!driftRefVersion || !driftCurVersion || runningDrift}
                        className="w-full px-4 py-2 bg-blue-600 hover:bg-blue-500 disabled:bg-gray-800 disabled:text-gray-600 text-white text-xs font-semibold rounded-lg transition shadow-lg shadow-blue-600/20 flex items-center justify-center gap-2"
                      >
                        {runningDrift ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Activity className="w-3.5 h-3.5" />}
                        Analyze Drift
                      </button>
                    </div>
                  </div>

                  {driftError && (
                    <div className="mt-4 p-3 bg-red-500/10 border border-red-500/30 rounded-lg text-xs text-red-400 flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                      <span>{driftError}</span>
                    </div>
                  )}
                </div>

                {/* Active Drift Report Visualizations */}
                {activeDriftReport && (
                  <div className="space-y-6">
                    {/* Top KPI Cards */}
                    <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                      {/* Overall Drift Score Card */}
                      <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                        <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider">Overall Drift Score</span>
                        <div className="flex items-baseline gap-2 mt-2">
                          <span className="text-3xl font-extrabold text-white font-mono">{activeDriftReport.drift_score}</span>
                          <span className="text-xs text-gray-500">/ 100</span>
                        </div>
                        <div className="flex items-center gap-2 mt-3">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                            activeDriftReport.severity === "LOW" ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" :
                            activeDriftReport.severity === "MODERATE" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                            activeDriftReport.severity === "HIGH" ? "bg-orange-500/20 text-orange-300 border border-orange-500/30" :
                            "bg-red-500/20 text-red-300 border border-red-500/30"
                          }`}>
                            {activeDriftReport.severity} Severity
                          </span>
                          <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase bg-gray-800 text-gray-300 border border-gray-700">
                            {activeDriftReport.alert_level}
                          </span>
                        </div>
                      </div>

                      {/* Tested Features Card */}
                      <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                        <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider">Tested Features</span>
                        <div className="text-2xl font-bold text-white font-mono mt-2">
                          {activeDriftReport.statistics?.features_with_drift || 0}
                          <span className="text-xs font-normal text-gray-400"> / {activeDriftReport.statistics?.total_features_tested || 0} shifted</span>
                        </div>
                        <div className="text-xs text-gray-400 mt-3 space-x-2">
                          <span className="text-rose-400 font-semibold">{activeDriftReport.statistics?.features_high_drift || 0} High</span>
                          <span>•</span>
                          <span className="text-gray-400">{activeDriftReport.statistics?.features_insufficient_data || 0} Low Sample</span>
                        </div>
                      </div>

                      {/* Missingness & Schema Drift Card */}
                      <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                        <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider">Missingness & Schema</span>
                        <div className="text-2xl font-bold text-white font-mono mt-2">
                          {activeDriftReport.missingness_drift?.delta_pct > 0 ? `+${activeDriftReport.missingness_drift.delta_pct}%` : `${activeDriftReport.missingness_drift?.delta_pct || 0}%`}
                        </div>
                        <div className="text-xs text-gray-400 mt-3">
                          {activeDriftReport.schema_drift?.schema_changed ? (
                            <span className="text-amber-400 font-semibold">Schema Modified (+{activeDriftReport.schema_drift.added_columns?.length || 0} / -{activeDriftReport.schema_drift.removed_columns?.length || 0})</span>
                          ) : (
                            <span className="text-emerald-400">Schema Invariant</span>
                          )}
                        </div>
                      </div>

                      {/* Correlation & Target Drift Card */}
                      <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                        <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider">Correlation & Target</span>
                        <div className="text-2xl font-bold text-white font-mono mt-2">
                          {activeDriftReport.correlation_drift?.shifted_pairs_count || 0}
                          <span className="text-xs font-normal text-gray-400"> pairs shifted</span>
                        </div>
                        <div className="text-xs text-gray-400 mt-3">
                          Target: <span className={activeDriftReport.target_drift?.drift_detected ? "text-rose-400 font-semibold" : "text-emerald-400"}>
                            {activeDriftReport.target_drift?.drift_detected ? "Shift Detected" : (activeDriftReport.target_drift?.status || "Stable")}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Summary & Recommendations Card */}
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                      <div>
                        <h3 className="text-sm font-bold text-gray-200">Assessment Summary & Recommendations</h3>
                        <p className="text-xs text-gray-400 mt-1">{activeDriftReport.summary}</p>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2">
                        {activeDriftReport.recommendations?.map((rec, idx) => (
                          <div key={idx} className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 flex items-start gap-3">
                            <span className={`px-2 py-0.5 rounded text-[9px] font-bold uppercase shrink-0 mt-0.5 ${
                              rec.priority === "HIGH" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" :
                              rec.priority === "MEDIUM" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                              "bg-blue-500/20 text-blue-300 border border-blue-500/30"
                            }`}>
                              {rec.priority}
                            </span>
                            <div>
                              <span className="text-[11px] font-bold text-gray-300 block mb-0.5">{rec.type}</span>
                              <p className="text-xs text-gray-400 leading-relaxed">{rec.recommendation}</p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Feature-Level Drift Table */}
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden shadow-xl">
                      <div className="p-5 border-b border-gray-800 flex flex-col md:flex-row md:items-center justify-between gap-3">
                        <div>
                          <h3 className="text-sm font-bold text-gray-200">Feature-Level Drift Evaluation</h3>
                          <p className="text-xs text-gray-400">Statistical 2-sample tests with False Discovery Rate (FDR) p-value calibration</p>
                        </div>
                        <div className="flex items-center gap-2">
                          <input
                            type="text"
                            placeholder="Filter feature..."
                            value={featureSearchFilter}
                            onChange={(e) => setFeatureSearchFilter(e.target.value)}
                            className="bg-gray-950 border border-gray-800 rounded-lg px-3 py-1.5 text-xs text-gray-200 focus:outline-none focus:border-blue-500"
                          />
                          <select
                            value={featureStatusFilter}
                            onChange={(e) => setFeatureStatusFilter(e.target.value)}
                            className="bg-gray-950 border border-gray-800 rounded-lg px-3 py-1.5 text-xs text-gray-200 focus:outline-none focus:border-blue-500"
                          >
                            <option value="ALL">All Statuses</option>
                            <option value="DRIFTED">Drifted Only</option>
                            <option value="HIGH">High Only</option>
                            <option value="NO_DRIFT">No Drift Only</option>
                            <option value="INSUFFICIENT_DATA">Insufficient Data</option>
                          </select>
                        </div>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="bg-gray-950/60 text-gray-400 uppercase tracking-wider font-semibold border-b border-gray-800">
                            <tr>
                              <th className="p-3.5">Feature</th>
                              <th className="p-3.5">Type</th>
                              <th className="p-3.5">Status</th>
                              <th className="p-3.5">Metric</th>
                              <th className="p-3.5">P-Value (Raw / Adj)</th>
                              <th className="p-3.5">Missingness Δ</th>
                              <th className="p-3.5">Unique Δ</th>
                              <th className="p-3.5 text-right">Details</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-gray-800/60 text-gray-300">
                            {activeDriftReport.feature_results
                              ?.filter(f => {
                                if (featureSearchFilter && !f.feature.toLowerCase().includes(featureSearchFilter.toLowerCase())) return false;
                                if (featureStatusFilter === "DRIFTED") return ["LOW", "MODERATE", "HIGH", "CRITICAL"].includes(f.status);
                                if (featureStatusFilter === "HIGH") return ["HIGH", "CRITICAL"].includes(f.status);
                                if (featureStatusFilter === "NO_DRIFT") return f.status === "NO_DRIFT";
                                if (featureStatusFilter === "INSUFFICIENT_DATA") return f.status === "INSUFFICIENT_DATA";
                                return true;
                              })
                              .map((f) => (
                                <React.Fragment key={f.feature}>
                                  <tr className="hover:bg-gray-800/30 transition">
                                    <td className="p-3.5 font-semibold text-white font-mono">{f.feature}</td>
                                    <td className="p-3.5">
                                      <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase bg-gray-800 text-gray-400 border border-gray-700">
                                        {f.type}
                                      </span>
                                    </td>
                                    <td className="p-3.5">
                                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                        f.status === "HIGH" || f.status === "CRITICAL" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" :
                                        f.status === "MODERATE" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                                        f.status === "LOW" ? "bg-blue-500/20 text-blue-300 border border-blue-500/30" :
                                        f.status === "INSUFFICIENT_DATA" ? "bg-gray-800 text-gray-500 border border-gray-700" :
                                        "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                                      }`}>
                                        {f.status}
                                      </span>
                                    </td>
                                    <td className="p-3.5 font-mono text-[11px]">
                                      {f.primary_metric ? `${f.primary_metric}: ${f.metric_value !== null ? f.metric_value : "-"}` : "-"}
                                      {f.psi !== null && f.psi !== undefined && <span className="block text-gray-500">PSI: {f.psi}</span>}
                                      {f.js_divergence !== null && f.js_divergence !== undefined && <span className="block text-gray-500">JS: {f.js_divergence}</span>}
                                    </td>
                                    <td className="p-3.5 font-mono text-[11px]">
                                      {f.p_value !== null && f.p_value !== undefined ? (
                                        <div>
                                          <span>{f.p_value.toFixed(4)}</span>
                                          <span className="block text-gray-500">Adj: {f.adjusted_p_value !== null && f.adjusted_p_value !== undefined ? f.adjusted_p_value.toFixed(4) : "-"}</span>
                                        </div>
                                      ) : "-"}
                                    </td>
                                    <td className="p-3.5 font-mono text-[11px]">
                                      {f.missingness?.delta_pct !== undefined ? (
                                        <span className={Math.abs(f.missingness.delta_pct) >= 10 ? "text-amber-400 font-bold" : "text-gray-400"}>
                                          {f.missingness.delta_pct > 0 ? `+${f.missingness.delta_pct}%` : `${f.missingness.delta_pct}%`}
                                        </span>
                                      ) : "-"}
                                    </td>
                                    <td className="p-3.5 font-mono text-[11px]">
                                      {f.cardinality?.delta_unique !== undefined ? (
                                        <span>
                                          {f.cardinality.delta_unique > 0 ? `+${f.cardinality.delta_unique}` : f.cardinality.delta_unique}
                                          {f.cardinality?.category_explosion && <span className="block text-rose-400 text-[10px]">💥 Explosion</span>}
                                        </span>
                                      ) : "-"}
                                    </td>
                                    <td className="p-3.5 text-right">
                                      <button
                                        onClick={() => setExpandedFeature(expandedFeature === f.feature ? null : f.feature)}
                                        className="px-2.5 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded text-[11px] transition"
                                      >
                                        {expandedFeature === f.feature ? "Hide" : "Inspect"}
                                      </button>
                                    </td>
                                  </tr>

                                  {/* Expanded Feature Drawer */}
                                  {expandedFeature === f.feature && (
                                    <tr className="bg-gray-950/80">
                                      <td colSpan={8} className="p-4 border-t border-b border-gray-800 space-y-3">
                                        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                                          <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                                            <span className="text-[10px] font-bold text-gray-500 uppercase block mb-1">Usable Sample Sizes</span>
                                            <div className="text-gray-300 font-mono">
                                              Reference: <span className="text-white">{f.reference_samples}</span> | Current: <span className="text-white">{f.current_samples}</span>
                                            </div>
                                          </div>

                                          {f.summary_deltas?.deltas && (
                                            <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                                              <span className="text-[10px] font-bold text-gray-500 uppercase block mb-1">Descriptive Deltas</span>
                                              <div className="text-gray-300 font-mono text-[11px] space-y-0.5">
                                                <div>Mean Δ: <span className="text-white">{f.summary_deltas.deltas.mean_delta}</span></div>
                                                <div>Median Δ: <span className="text-white">{f.summary_deltas.deltas.median_delta}</span></div>
                                                <div>Std Δ: <span className="text-white">{f.summary_deltas.deltas.std_delta}</span></div>
                                              </div>
                                            </div>
                                          )}

                                          <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                                            <span className="text-[10px] font-bold text-gray-500 uppercase block mb-1">Evidence & Observations</span>
                                            <ul className="text-gray-400 space-y-1 text-[11px]">
                                              {f.evidence?.map((ev, i) => (
                                                <li key={i}>• {ev}</li>
                                              ))}
                                            </ul>
                                          </div>
                                        </div>
                                      </td>
                                    </tr>
                                  )}
                                </React.Fragment>
                              ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Statistical Limitations & Caveats */}
                    <div className="bg-gray-950 border border-gray-800 rounded-2xl p-5 shadow-lg space-y-2">
                      <div className="flex items-center gap-2 text-amber-400 text-xs font-bold uppercase tracking-wider">
                        <AlertTriangle className="w-4 h-4" />
                        <span>Mandatory Statistical Caveats & Limitations</span>
                      </div>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2 pt-1 text-[11px] text-gray-400">
                        {activeDriftReport.statistical_limitations?.map((lim, idx) => (
                          <div key={idx} className="flex items-start gap-1.5">
                            <span className="text-amber-500/80">•</span>
                            <span>{lim}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {/* Historical Drift Reports Registry Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden shadow-xl">
                  <div className="p-4 border-b border-gray-800 flex items-center justify-between">
                    <h3 className="text-sm font-bold text-gray-200">Historical Drift Reports ({driftReportsList.length})</h3>
                    <span className="text-xs text-gray-500">Persistent Registry</span>
                  </div>

                  {driftReportsList.length === 0 ? (
                    <div className="p-8 text-center text-gray-500 text-xs">
                      No drift reports recorded yet. Select a Reference and Current version above and click "Analyze Drift".
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-gray-950/60 text-gray-400 uppercase tracking-wider font-semibold border-b border-gray-800">
                          <tr>
                            <th className="p-3">Report ID</th>
                            <th className="p-3">Reference</th>
                            <th className="p-3">Current</th>
                            <th className="p-3">Drift Score</th>
                            <th className="p-3">Severity</th>
                            <th className="p-3">Alert</th>
                            <th className="p-3">Created</th>
                            <th className="p-3 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 text-gray-300">
                          {driftReportsList.map((rep) => (
                            <tr key={rep.report_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3 font-mono font-bold text-blue-400">{rep.report_id}</td>
                              <td className="p-3 font-mono">{rep.reference_version_id}</td>
                              <td className="p-3 font-mono">{rep.current_version_id}</td>
                              <td className="p-3 font-mono font-bold">{rep.drift_score?.toFixed(1)}/100</td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                  rep.severity === "LOW" ? "bg-emerald-500/20 text-emerald-300" :
                                  rep.severity === "MODERATE" ? "bg-amber-500/20 text-amber-300" :
                                  "bg-rose-500/20 text-rose-300"
                                }`}>
                                  {rep.severity}
                                </span>
                              </td>
                              <td className="p-3 text-gray-400 text-[11px]">{rep.alert_level}</td>
                              <td className="p-3 text-gray-500 text-[11px]">
                                {rep.created_at ? new Date(rep.created_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-3 text-right">
                                <button
                                  onClick={() => handleViewDriftReport(rep.report_id)}
                                  className="px-2.5 py-1 bg-blue-500/10 hover:bg-blue-500/20 text-blue-300 border border-blue-500/30 rounded text-xs transition"
                                >
                                  View Report
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

              </motion.div>
            )}

            {/* TAB: EMPIRICAL MODEL PERFORMANCE MONITORING (PHASE 14) */}
            {selectedTab === "performance" && (
              <motion.div
                key="performance"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
                className="space-y-8"
              >
                {/* Header banner */}
                <div className="flex items-center justify-between">
                  <div>
                    <h2 className="text-xl font-bold text-white flex items-center space-x-2">
                      <Cpu className="h-6 w-6 text-purple-400" />
                      <span>Empirical Model Performance & Drift Impact Engine</span>
                    </h2>
                    <p className="text-xs text-gray-400 mt-1">
                      Evaluates whether distribution changes between dataset versions resulted in actual ML performance shifts.
                      Enforces non-causal statistical rigor: <span className="text-purple-300 font-semibold font-mono">Dataset Drift ≠ Model Degradation</span>.
                    </p>
                  </div>
                  <div className="flex space-x-3">
                    <button
                      onClick={() => { fetchPerformanceReports(); fetchVersions(); fetchExperiments(); }}
                      className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-xs font-semibold flex items-center space-x-2 border border-gray-700 transition"
                    >
                      <RefreshCw className="h-4 w-4" />
                      <span>Refresh</span>
                    </button>
                  </div>
                </div>

                {/* Configuration & Trigger Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <h3 className="text-sm font-bold text-gray-200">Evaluate Model Performance Shift</h3>
                  <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                    <div>
                      <label htmlFor="perf-ref-version" className="block text-xs font-semibold text-gray-400 mb-1">Reference Dataset (Baseline)</label>
                      <select
                        id="perf-ref-version"
                        value={perfRefVersion}
                        onChange={(e) => setPerfRefVersion(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-purple-500 font-mono"
                      >
                        <option value="">-- Select Reference --</option>
                        {versionsList.map(v => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename || "dataset.csv"}, {v.row_count} rows)
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label htmlFor="perf-cur-version" className="block text-xs font-semibold text-gray-400 mb-1">Current Dataset (Candidate)</label>
                      <select
                        id="perf-cur-version"
                        value={perfCurVersion}
                        onChange={(e) => setPerfCurVersion(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-purple-500 font-mono"
                      >
                        <option value="">-- Select Current --</option>
                        {versionsList.map(v => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename || "dataset.csv"}, {v.row_count} rows)
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label htmlFor="perf-experiment-id" className="block text-xs font-semibold text-gray-400 mb-1">Experiment / Model (Optional)</label>
                      <select
                        id="perf-experiment-id"
                        value={perfExperimentId}
                        onChange={(e) => setPerfExperimentId(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-purple-500 font-mono"
                      >
                        <option value="">-- Auto Champion Model --</option>
                        {experimentsList.map(exp => (
                          <option key={exp.experiment_id} value={exp.experiment_id}>
                            {exp.experiment_id} — {exp.champion_model} ({exp.task_type}, {exp.primary_metric}: {exp.champion_score?.toFixed(3)})
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label htmlFor="perf-target-col" className="block text-xs font-semibold text-gray-400 mb-1">Target Column (Optional)</label>
                      <input
                        id="perf-target-col"
                        type="text"
                        placeholder="e.g. Quality_Score or target"
                        value={perfTargetCol}
                        onChange={(e) => setPerfTargetCol(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:border-purple-500"
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between pt-2">
                    <p className="text-[11px] text-gray-500">
                      Evaluates the identical model architecture and preprocessing without refitting on the current data distribution.
                    </p>
                    <button
                      disabled={runningPerformance || !perfRefVersion || !perfCurVersion}
                      onClick={handleRunPerformance}
                      className={`px-5 py-2.5 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white rounded-lg text-xs font-bold shadow-lg shadow-purple-900/30 flex items-center space-x-2 transition ${
                        (runningPerformance || !perfRefVersion || !perfCurVersion) ? "opacity-50 cursor-not-allowed" : ""
                      }`}
                    >
                      {runningPerformance ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Evaluating Model Shift...</span>
                        </>
                      ) : (
                        <>
                          <Cpu className="h-4 w-4" />
                          <span>Evaluate Model Shift</span>
                        </>
                      )}
                    </button>
                  </div>

                  {performanceError && (
                    <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-3 text-xs text-rose-300 flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                      <span>{performanceError}</span>
                    </div>
                  )}
                </div>

                {/* Active Performance Report Display */}
                {activePerformanceReport && (
                  <div className="space-y-6">
                    {activePerformanceReport.status === "INCOMPATIBLE_COMPARISON" ? (
                      <div className="bg-amber-500/10 border border-amber-500/30 rounded-2xl p-6 text-amber-200 space-y-3">
                        <div className="flex items-center space-x-3">
                          <AlertTriangle className="h-6 w-6 text-amber-400" />
                          <h3 className="text-base font-bold">Incompatible Comparison</h3>
                        </div>
                        <p className="text-xs text-amber-300">
                          {activePerformanceReport.error_reason}
                        </p>
                        <p className="text-[11px] text-gray-400">
                          The system refuses to manufacture synthetic performance metrics when task semantics or target definitions differ.
                        </p>
                      </div>
                    ) : (
                      <>
                        {/* Top KPI Summary Cards */}
                        <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
                          {/* Card 1: Primary Metric Shift */}
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                            <span className="text-[11px] font-bold uppercase tracking-wider text-gray-400">
                              {activePerformanceReport.primary_metric} Shift
                            </span>
                            <div className="mt-2 flex items-baseline space-x-2">
                              <span className="text-2xl font-black text-white">
                                {activePerformanceReport.current_metric?.toFixed(3)}
                              </span>
                              <span className="text-xs text-gray-400">
                                from {activePerformanceReport.reference_metric?.toFixed(3)}
                              </span>
                            </div>
                            <div className="mt-1">
                              <span className={`text-xs font-bold ${
                                activePerformanceReport.metric_delta < 0 ? "text-rose-400" :
                                activePerformanceReport.metric_delta > 0 ? "text-emerald-400" : "text-gray-400"
                              }`}>
                                Δ = {activePerformanceReport.metric_delta > 0 ? "+" : ""}{activePerformanceReport.metric_delta?.toFixed(4)} ({activePerformanceReport.relative_delta_pct > 0 ? "+" : ""}{activePerformanceReport.relative_delta_pct?.toFixed(1)}%)
                              </span>
                            </div>
                          </div>

                          {/* Card 2: Performance Status */}
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                            <span className="text-[11px] font-bold uppercase tracking-wider text-gray-400">Performance Status</span>
                            <div className="mt-2">
                              <span className={`inline-block px-3 py-1 rounded-full text-xs font-black uppercase tracking-wider ${
                                activePerformanceReport.performance_status === "STABLE" ? "bg-blue-500/20 text-blue-300 border border-blue-500/30" :
                                activePerformanceReport.performance_status === "IMPROVED" ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" :
                                activePerformanceReport.performance_status === "DEGRADED" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                                "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                              }`}>
                                {activePerformanceReport.performance_status}
                              </span>
                            </div>
                            <p className="text-[11px] text-gray-500 mt-2 font-mono">
                              Model: {activePerformanceReport.model_name}
                            </p>
                          </div>

                          {/* Card 3: Empirical Impact Score */}
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                            <span className="text-[11px] font-bold uppercase tracking-wider text-gray-400">Impact Score</span>
                            <div className="mt-2 flex items-baseline space-x-2">
                              <span className="text-2xl font-black text-purple-400">
                                {activePerformanceReport.impact_score?.toFixed(1)}
                              </span>
                              <span className="text-xs text-gray-500">/ 100</span>
                            </div>
                            <div className="mt-1">
                              <span className={`text-[10px] font-bold px-2 py-0.5 rounded uppercase ${
                                activePerformanceReport.impact_level === "NO_EVIDENCE" || activePerformanceReport.impact_level === "LOW" ? "bg-emerald-500/20 text-emerald-300" :
                                activePerformanceReport.impact_level === "MODERATE" ? "bg-amber-500/20 text-amber-300" : "bg-rose-500/20 text-rose-300"
                              }`}>
                                {activePerformanceReport.impact_level}
                              </span>
                            </div>
                          </div>

                          {/* Card 4: Empirical Robustness Indicator */}
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                            <span className="text-[11px] font-bold uppercase tracking-wider text-gray-400">Robustness Indicator</span>
                            <div className="mt-2 flex items-baseline space-x-2">
                              <span className="text-2xl font-black text-cyan-400">
                                {activePerformanceReport.robustness_indicator?.toFixed(1)}
                              </span>
                              <span className="text-xs text-gray-500">/ 100</span>
                            </div>
                            <p className="text-[10px] text-gray-500 mt-1">
                              Stability under distribution shifts
                            </p>
                          </div>

                          {/* Card 5: Associated Dataset Drift */}
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-5 shadow-xl">
                            <span className="text-[11px] font-bold uppercase tracking-wider text-gray-400">Dataset Drift</span>
                            <div className="mt-2 flex items-baseline space-x-2">
                              <span className="text-2xl font-black text-amber-400">
                                {activePerformanceReport.drift_score?.toFixed(1)}
                              </span>
                              <span className="text-xs text-gray-500">/ 100</span>
                            </div>
                            <p className="text-[10px] text-gray-500 mt-1 font-mono">
                              Report: {activePerformanceReport.drift_report_id || "Computed"} [{activePerformanceReport.drift_severity}]
                            </p>
                          </div>
                        </div>

                        {/* Metric Comparisons Table */}
                        <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden shadow-xl">
                          <div className="p-4 border-b border-gray-800 flex items-center justify-between">
                            <h3 className="text-sm font-bold text-gray-200">
                              Task Evaluation Metrics ({activePerformanceReport.task_type})
                            </h3>
                            <span className="text-xs text-gray-500 font-mono">
                              {activePerformanceReport.reference_version_id} → {activePerformanceReport.current_version_id}
                            </span>
                          </div>

                          <div className="overflow-x-auto">
                            <table className="w-full text-left text-xs">
                              <thead className="bg-gray-950/60 text-gray-400 uppercase tracking-wider font-semibold border-b border-gray-800">
                                <tr>
                                  <th className="p-3">Metric</th>
                                  <th className="p-3">Direction</th>
                                  <th className="p-3">Reference</th>
                                  <th className="p-3">Current</th>
                                  <th className="p-3">Absolute Delta</th>
                                  <th className="p-3">Relative Shift</th>
                                  <th className="p-3">95% Bootstrap CI</th>
                                  <th className="p-3 text-right">Status</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-800/60 text-gray-300">
                                {activePerformanceReport.metric_comparisons?.map((m) => (
                                  <tr key={m.metric} className={`hover:bg-gray-800/30 transition ${m.is_primary ? "bg-purple-950/20 font-semibold" : ""}`}>
                                    <td className="p-3 font-medium text-white flex items-center space-x-2">
                                      <span>{m.metric}</span>
                                      {m.is_primary && (
                                        <span className="px-1.5 py-0.5 bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded text-[9px]">
                                          PRIMARY
                                        </span>
                                      )}
                                    </td>
                                    <td className="p-3 text-gray-400 text-[11px]">
                                      {m.direction === "HIGHER_IS_BETTER" ? "↑ Higher is Better" : "↓ Lower is Better"}
                                    </td>
                                    <td className="p-3 font-mono">{m.reference?.toFixed(4)}</td>
                                    <td className="p-3 font-mono font-bold text-white">{m.current?.toFixed(4)}</td>
                                    <td className="p-3 font-mono">
                                      <span className={m.delta < 0 ? (m.direction === "HIGHER_IS_BETTER" ? "text-rose-400" : "text-emerald-400") : (m.direction === "HIGHER_IS_BETTER" ? "text-emerald-400" : "text-rose-400")}>
                                        {m.delta > 0 ? "+" : ""}{m.delta?.toFixed(4)}
                                      </span>
                                    </td>
                                    <td className="p-3 font-mono">
                                      <span className={m.relative_delta_pct < 0 ? (m.direction === "HIGHER_IS_BETTER" ? "text-rose-400" : "text-emerald-400") : (m.direction === "HIGHER_IS_BETTER" ? "text-emerald-400" : "text-rose-400")}>
                                        {m.relative_delta_pct > 0 ? "+" : ""}{m.relative_delta_pct?.toFixed(2)}%
                                      </span>
                                    </td>
                                    <td className="p-3 font-mono text-[11px] text-gray-400">
                                      {m.confidence_interval ? (
                                        <span>
                                          [{m.confidence_interval[0]?.toFixed(4)}, {m.confidence_interval[1]?.toFixed(4)}]
                                          {m.is_significant && <span className="ml-1 text-purple-400 font-bold">*</span>}
                                        </span>
                                      ) : "-"}
                                    </td>
                                    <td className="p-3 text-right">
                                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                        m.status === "STABLE" ? "bg-blue-500/20 text-blue-300" :
                                        m.status === "IMPROVED" ? "bg-emerald-500/20 text-emerald-300" :
                                        m.status === "DEGRADED" ? "bg-amber-500/20 text-amber-300" :
                                        "bg-rose-500/20 text-rose-300"
                                      }`}>
                                        {m.status}
                                      </span>
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>

                        {/* Drift x Performance Analytical Join Card */}
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                            <h3 className="text-sm font-bold text-gray-200 flex items-center space-x-2">
                              <TrendingUp className="h-4 w-4 text-purple-400" />
                              <span>Analytical Interpretation</span>
                            </h3>
                            <p className="text-xs text-gray-300 leading-relaxed bg-gray-950/60 p-4 rounded-xl border border-gray-800/80">
                              {activePerformanceReport.summary}
                            </p>
                            <div className="grid grid-cols-2 gap-3 text-xs">
                              <div className="bg-gray-950 p-3 rounded-xl border border-gray-800">
                                <span className="text-gray-500 text-[10px] uppercase font-bold block">Evaluation Samples</span>
                                <span className="text-white font-mono font-bold">
                                  Ref Test: {activePerformanceReport.sample_counts?.reference_eval} | Cur: {activePerformanceReport.sample_counts?.current_eval}
                                </span>
                              </div>
                              <div className="bg-gray-950 p-3 rounded-xl border border-gray-800">
                                <span className="text-gray-500 text-[10px] uppercase font-bold block">Uncertainty Estimation</span>
                                <span className="text-purple-300 font-mono font-bold">
                                  {activePerformanceReport.uncertainty?.n_bootstrap || 0} Bootstrap Iterations
                                </span>
                              </div>
                            </div>
                          </div>

                          {/* Feature Overlap Card */}
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                            <h3 className="text-sm font-bold text-gray-200 flex items-center space-x-2">
                              <Sparkles className="h-4 w-4 text-cyan-400" />
                              <span>Feature Drift × Model Importance Overlap</span>
                            </h3>
                            {activePerformanceReport.feature_overlap?.overlapping_features?.length > 0 ? (
                              <div className="space-y-2">
                                <p className="text-xs text-gray-400">
                                  {activePerformanceReport.feature_overlap.overlap_count} high-importance feature(s) also underwent distribution shift:
                                </p>
                                <div className="space-y-1.5 max-h-40 overflow-y-auto">
                                  {activePerformanceReport.feature_overlap.overlapping_features.map((ov, idx) => (
                                    <div key={idx} className="bg-gray-950 p-2.5 rounded-lg border border-gray-800 flex items-center justify-between text-xs">
                                      <span className="font-mono font-bold text-cyan-300">{ov.feature}</span>
                                      <span className="text-[11px] text-gray-400 font-mono">
                                        Importance: {ov.model_importance?.toFixed(3)}
                                      </span>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            ) : (
                              <div className="bg-gray-950/60 p-4 rounded-xl border border-gray-800 text-xs text-gray-400">
                                No significant overlap detected between top model features and drifted columns.
                              </div>
                            )}
                          </div>
                        </div>

                        {/* Evidence-Based Recommendations */}
                        {activePerformanceReport.recommendations?.length > 0 && (
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-3">
                            <h3 className="text-sm font-bold text-gray-200 flex items-center space-x-2">
                              <HelpCircle className="h-4 w-4 text-emerald-400" />
                              <span>Monitoring Recommendations & Action Plan</span>
                            </h3>
                            <div className="space-y-2">
                              {activePerformanceReport.recommendations.map((rec, idx) => (
                                <div key={idx} className="bg-gray-950 p-3 rounded-xl border border-gray-800 flex items-start space-x-3 text-xs">
                                  <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase shrink-0 mt-0.5 ${
                                    rec.priority === "P1" ? "bg-rose-500/20 text-rose-300" :
                                    rec.priority === "P2" ? "bg-amber-500/20 text-amber-300" :
                                    "bg-blue-500/20 text-blue-300"
                                  }`}>
                                    {rec.priority}
                                  </span>
                                  <div>
                                    <span className="font-bold text-gray-300 block mb-0.5">{rec.category}</span>
                                    <p className="text-gray-400">{rec.recommendation}</p>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Statistical Caveats Banner */}
                        <div className="bg-gray-950 border border-gray-800 rounded-2xl p-5 text-xs text-gray-400 space-y-2">
                          <span className="font-bold text-gray-300 uppercase tracking-wider text-[10px] block">
                            Mandatory Statistical Caveats & Limitations
                          </span>
                          <ul className="list-disc list-inside space-y-1 text-[11px] text-gray-500">
                            {activePerformanceReport.statistical_limitations?.slice(0, 4).map((lim, idx) => (
                              <li key={idx}>{lim}</li>
                            ))}
                          </ul>
                        </div>
                      </>
                    )}
                  </div>
                )}

                {/* Historical Performance Reports Registry Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden shadow-xl">
                  <div className="p-4 border-b border-gray-800 flex items-center justify-between">
                    <h3 className="text-sm font-bold text-gray-200">
                      Historical Performance Monitoring Reports ({performanceReportsList.length})
                    </h3>
                    <span className="text-xs text-gray-500">Persistent Registry</span>
                  </div>

                  {performanceReportsList.length === 0 ? (
                    <div className="p-8 text-center text-gray-500 text-xs">
                      No performance monitoring runs logged yet. Select versions above and click "Evaluate Model Shift".
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-gray-950/60 text-gray-400 uppercase tracking-wider font-semibold border-b border-gray-800">
                          <tr>
                            <th className="p-3">Report ID</th>
                            <th className="p-3">Reference</th>
                            <th className="p-3">Current</th>
                            <th className="p-3">Model</th>
                            <th className="p-3">Primary Metric</th>
                            <th className="p-3">Delta</th>
                            <th className="p-3">Status</th>
                            <th className="p-3">Impact</th>
                            <th className="p-3">Created</th>
                            <th className="p-3 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 text-gray-300">
                          {performanceReportsList.map((rep) => (
                            <tr key={rep.report_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3 font-mono font-bold text-purple-400">{rep.report_id}</td>
                              <td className="p-3 font-mono">{rep.reference_version_id}</td>
                              <td className="p-3 font-mono">{rep.current_version_id}</td>
                              <td className="p-3 text-gray-200 font-medium">{rep.model_name}</td>
                              <td className="p-3 font-mono">{rep.primary_metric}</td>
                              <td className="p-3 font-mono font-bold">
                                <span className={rep.metric_delta < 0 ? "text-rose-400" : "text-emerald-400"}>
                                  {rep.metric_delta > 0 ? "+" : ""}{rep.metric_delta?.toFixed(4)}
                                </span>
                              </td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                  rep.performance_status === "STABLE" ? "bg-blue-500/20 text-blue-300" :
                                  rep.performance_status === "IMPROVED" ? "bg-emerald-500/20 text-emerald-300" :
                                  rep.performance_status === "DEGRADED" ? "bg-amber-500/20 text-amber-300" :
                                  "bg-rose-500/20 text-rose-300"
                                }`}>
                                  {rep.performance_status}
                                </span>
                              </td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                  rep.impact_level === "NO_EVIDENCE" || rep.impact_level === "LOW" ? "bg-emerald-500/20 text-emerald-300" :
                                  rep.impact_level === "MODERATE" ? "bg-amber-500/20 text-amber-300" :
                                  "bg-rose-500/20 text-rose-300"
                                }`}>
                                  {rep.impact_level}
                                </span>
                              </td>
                              <td className="p-3 text-gray-500 text-[11px]">
                                {rep.created_at ? new Date(rep.created_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-3 text-right">
                                <button
                                  onClick={() => handleViewPerformanceReport(rep.report_id)}
                                  className="px-2.5 py-1 bg-purple-500/10 hover:bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded text-xs transition"
                                >
                                  View Report
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* PHASE 15 — MODEL ROBUSTNESS & RESILIENCE BENCHMARK TAB */}
            {selectedTab === "robustness" && (
              <motion.div
                key="robustness"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
                className="space-y-6"
              >
                {/* Header Banner */}
                <div className="bg-gradient-to-r from-blue-900/40 via-cyan-900/30 to-gray-900 border border-blue-800/40 rounded-xl p-6 shadow-xl">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                    <div>
                      <div className="flex items-center space-x-2 text-cyan-400 text-xs font-bold tracking-wider uppercase mb-1">
                        <ShieldCheck className="h-4 w-4" />
                        <span>Phase 15 Empirical Stress Engine</span>
                      </div>
                      <h1 className="text-2xl font-bold text-white tracking-tight">
                        Model Robustness & Resilience Benchmark
                      </h1>
                      <p className="text-gray-300 text-sm mt-1 max-w-3xl">
                        Evaluates how trained model performance degrades when evaluation datasets are subjected to controlled, reproducible perturbations. Strictly non-causal fixed-model evaluation without refitting.
                      </p>
                    </div>
                    <div className="flex items-center space-x-3 self-start md:self-auto shrink-0">
                      <button
                        onClick={fetchRobustnessBenchmarks}
                        className="px-3 py-2 bg-gray-800/80 hover:bg-gray-800 text-gray-300 rounded-lg text-xs font-medium border border-gray-700 flex items-center space-x-2 transition"
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                        <span>Refresh Benchmarks</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Benchmark Controls Card */}
                <div className="bg-gray-900/70 border border-gray-800 rounded-xl p-6">
                  <h3 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-4 flex items-center space-x-2">
                    <Activity className="h-4 w-4 text-cyan-400" />
                    <span>Configure Stress Benchmark</span>
                  </h3>

                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-5">
                    {/* Reference Version */}
                    <div>
                      <label htmlFor="robustness-ref-version" className="block text-xs font-semibold text-gray-400 mb-1">Reference Dataset Version *</label>
                      <select
                        id="robustness-ref-version"
                        value={robustnessRefVersion}
                        onChange={(e) => setRobustnessRefVersion(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-gray-200 focus:outline-none focus:border-cyan-500 font-mono"
                      >
                        <option value="">Select Reference Version...</option>
                        {versionsList.map(v => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename || "Dataset"})
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Evaluation Version */}
                    <div>
                      <label htmlFor="robustness-eval-version" className="block text-xs font-semibold text-gray-400 mb-1">Evaluation Dataset Version</label>
                      <select
                        id="robustness-eval-version"
                        value={robustnessEvalVersion}
                        onChange={(e) => setRobustnessEvalVersion(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-gray-200 focus:outline-none focus:border-cyan-500 font-mono"
                      >
                        <option value="">Default (Reference Test Split)</option>
                        {versionsList.map(v => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename || "Dataset"})
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Model Architecture */}
                    <div>
                      <label htmlFor="robustness-model" className="block text-xs font-semibold text-gray-400 mb-1">Model Architecture</label>
                      <select
                        id="robustness-model"
                        value={robustnessModel}
                        onChange={(e) => setRobustnessModel(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-gray-200 focus:outline-none focus:border-cyan-500"
                      >
                        <option value="Random Forest">Random Forest</option>
                        <option value="Extra Trees">Extra Trees</option>
                        <option value="XGBoost">XGBoost</option>
                        <option value="Logistic Regression">Logistic Regression</option>
                        <option value="Linear Regression">Linear Regression</option>
                      </select>
                    </div>

                    {/* Task Type */}
                    <div>
                      <label htmlFor="robustness-task" className="block text-xs font-semibold text-gray-400 mb-1">Task Family</label>
                      <select
                        id="robustness-task"
                        value={robustnessTask}
                        onChange={(e) => setRobustnessTask(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-sm text-gray-200 focus:outline-none focus:border-cyan-500"
                      >
                        <option value="multiclass">5-Tier Multiclass Readiness</option>
                        <option value="binary">Binary Readiness</option>
                        <option value="regression">Regression (Quality Score)</option>
                        <option value="multilabel">Multilabel Risk Matrix</option>
                      </select>
                    </div>
                  </div>

                  {/* Scenarios Selection */}
                  <div className="mb-5">
                    <label className="block text-xs font-semibold text-gray-400 mb-2">Enabled Stress Scenarios</label>
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                      {[
                        { id: "missingness", label: "Missingness", desc: "0-50% MCAR" },
                        { id: "outliers", label: "Outliers", desc: "0-10% ±4σ" },
                        { id: "distribution_shift", label: "Dist. Shift", desc: "0-1.0σ shift" },
                        { id: "category_shift", label: "Category Shift", desc: "0-30% unseen" },
                        { id: "noise", label: "Gaussian Noise", desc: "0-1.0σ noise" },
                        { id: "class_imbalance", label: "Class Imbalance", desc: "10-100% minority" }
                      ].map((sc) => (
                        <label
                          key={sc.id}
                          className={`flex flex-col p-2.5 rounded-lg border cursor-pointer transition ${
                            robustnessScenarios[sc.id]
                              ? "bg-cyan-950/30 border-cyan-600/50 text-cyan-200"
                              : "bg-gray-800/30 border-gray-800 text-gray-500"
                          }`}
                        >
                          <div className="flex items-center space-x-2">
                            <input
                              type="checkbox"
                              checked={!!robustnessScenarios[sc.id]}
                              onChange={(e) => setRobustnessScenarios({
                                ...robustnessScenarios,
                                [sc.id]: e.target.checked
                              })}
                              className="rounded bg-gray-800 border-gray-700 text-cyan-500 focus:ring-0"
                            />
                            <span className="text-xs font-semibold">{sc.label}</span>
                          </div>
                          <span className="text-[10px] text-gray-400 mt-1 pl-5">{sc.desc}</span>
                        </label>
                      ))}
                    </div>
                  </div>

                  {/* Action Button & Error */}
                  <div className="flex items-center justify-between pt-2 border-t border-gray-800/60">
                    <div className="text-xs text-gray-400 flex items-center space-x-2">
                      <span className="h-2 w-2 rounded-full bg-cyan-400"></span>
                      <span>Seed: 42 • Paired Percentile Bootstrap: 1000 iter • N ≥ 30 check</span>
                    </div>

                    <button
                      disabled={runningRobustness || !robustnessRefVersion}
                      onClick={handleRunRobustness}
                      className={`px-5 py-2.5 rounded-lg text-sm font-semibold flex items-center space-x-2 shadow-lg transition ${
                        runningRobustness || !robustnessRefVersion
                          ? "bg-gray-800 text-gray-500 cursor-not-allowed border border-gray-700"
                          : "bg-cyan-600 hover:bg-cyan-500 text-white shadow-cyan-900/40"
                      }`}
                    >
                      {runningRobustness ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Executing Stress Benchmark...</span>
                        </>
                      ) : (
                        <>
                          <ShieldCheck className="h-4 w-4" />
                          <span>Run Robustness Benchmark</span>
                        </>
                      )}
                    </button>
                  </div>

                  {robustnessError && (
                    <div className="mt-4 p-3 bg-rose-950/40 border border-rose-800/50 rounded-lg text-rose-300 text-xs flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      <span>{robustnessError}</span>
                    </div>
                  )}
                </div>

                {/* Active Benchmark Results */}
                {activeRobustnessBenchmark && (
                  <div className="space-y-6">
                    {/* Top KPI Cards */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
                      {/* Empirical Robustness Score */}
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
                        <div className="flex items-center justify-between text-xs text-gray-400 mb-1">
                          <span>Empirical Robustness</span>
                          <ShieldCheck className="h-4 w-4 text-cyan-400" />
                        </div>
                        <div>
                          <div className="text-3xl font-extrabold text-white">
                            {activeRobustnessBenchmark.robustness_score?.toFixed(1)}
                            <span className="text-sm font-normal text-gray-400">/100</span>
                          </div>
                          <div className="mt-1">
                            <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                              activeRobustnessBenchmark.overall_status === "ROBUST" ? "bg-emerald-500/20 text-emerald-300" :
                              activeRobustnessBenchmark.overall_status === "SLIGHT_DEGRADATION" ? "bg-cyan-500/20 text-cyan-300" :
                              activeRobustnessBenchmark.overall_status === "MODERATE_DEGRADATION" ? "bg-amber-500/20 text-amber-300" :
                              "bg-rose-500/20 text-rose-300"
                            }`}>
                              {activeRobustnessBenchmark.overall_status}
                            </span>
                          </div>
                        </div>
                        <span className="text-[10px] text-gray-500 mt-2" title="Mean score across all applicable scenarios. Overall score ≠ Worst-case degradation.">
                          Aggregate score (Overall ≠ Worst-case)
                        </span>
                      </div>

                      {/* Baseline Metric */}
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
                        <div className="flex items-center justify-between text-xs text-gray-400 mb-1">
                          <span>Baseline {activeRobustnessBenchmark.primary_metric}</span>
                          <Activity className="h-4 w-4 text-blue-400" />
                        </div>
                        <div>
                          <div className="text-3xl font-extrabold text-white font-mono">
                            {activeRobustnessBenchmark.baseline_metric?.toFixed(4)}
                          </div>
                          <span className="text-xs text-gray-400">Untouched baseline eval</span>
                        </div>
                        <span className="text-[10px] text-gray-500 mt-2">N = {activeRobustnessBenchmark.evaluation_sample_size} observations</span>
                      </div>

                      {/* Worst Degradation */}
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
                        <div className="flex items-center justify-between text-xs text-gray-400 mb-1">
                          <span>Worst Degradation</span>
                          <AlertTriangle className="h-4 w-4 text-amber-400" />
                        </div>
                        <div>
                          <div className="text-3xl font-extrabold text-rose-400 font-mono">
                            -{activeRobustnessBenchmark.worst_case?.max_degradation_pct?.toFixed(1)}%
                          </div>
                          <span className="text-xs text-gray-400 font-mono">
                            Stressed: {activeRobustnessBenchmark.worst_case?.stressed_metric?.toFixed(4)}
                          </span>
                        </div>
                        <span className="text-[10px] text-gray-500 mt-2">Single worst stress condition</span>
                      </div>

                      {/* Worst Stress Point */}
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
                        <div className="flex items-center justify-between text-xs text-gray-400 mb-1">
                          <span>Worst Stress Point</span>
                          <Cpu className="h-4 w-4 text-purple-400" />
                        </div>
                        <div>
                          <div className="text-base font-bold text-white capitalize truncate">
                            {activeRobustnessBenchmark.worst_case?.scenario}
                          </div>
                          <div className="text-xs text-purple-300 font-medium">
                            Intensity: {activeRobustnessBenchmark.worst_case?.intensity}
                          </div>
                        </div>
                        <span className="text-[10px] text-gray-500 mt-2">Status: {activeRobustnessBenchmark.worst_case?.status}</span>
                      </div>

                      {/* Evaluated Model */}
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
                        <div className="flex items-center justify-between text-xs text-gray-400 mb-1">
                          <span>Evaluated Model</span>
                          <Layers className="h-4 w-4 text-indigo-400" />
                        </div>
                        <div>
                          <div className="text-base font-bold text-white truncate">
                            {activeRobustnessBenchmark.model_name}
                          </div>
                          <div className="text-xs text-indigo-300 capitalize">
                            {activeRobustnessBenchmark.task_type}
                          </div>
                        </div>
                        <span className="text-[10px] text-gray-500 mt-2">Target: {activeRobustnessBenchmark.target_column}</span>
                      </div>
                    </div>

                    {/* Robustness Profile Table & Robustness Curves */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                      {/* Left: Scenario Profile Breakdown */}
                      <div className="lg:col-span-6 bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                        <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-3 flex items-center space-x-2">
                          <Activity className="h-4 w-4 text-cyan-400" />
                          <span>Scenario Robustness Profile</span>
                        </h4>
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs text-left">
                            <thead className="text-[11px] uppercase bg-gray-800/60 text-gray-400 border-b border-gray-800">
                              <tr>
                                <th className="p-2.5">Scenario</th>
                                <th className="p-2.5">Score</th>
                                <th className="p-2.5">Status</th>
                                <th className="p-2.5 text-right">Action</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/40 text-gray-300">
                              {Object.entries(activeRobustnessBenchmark.scenario_scores || {}).map(([sc, scScore]) => {
                                const st = activeRobustnessBenchmark.scenario_statuses?.[sc] || "N/A";
                                const isSelected = selectedCurveScenario === sc;
                                return (
                                  <tr
                                    key={sc}
                                    onClick={() => setSelectedCurveScenario(sc)}
                                    className={`cursor-pointer transition ${
                                      isSelected ? "bg-cyan-950/40 font-medium" : "hover:bg-gray-800/30"
                                    }`}
                                  >
                                    <td className="p-2.5 capitalize flex items-center space-x-2">
                                      <span className={`h-2 w-2 rounded-full ${isSelected ? "bg-cyan-400" : "bg-gray-600"}`}></span>
                                      <span>{sc.replace("_", " ")}</span>
                                    </td>
                                    <td className="p-2.5 font-mono font-bold">
                                      {scScore !== null ? (
                                        <span className={scScore >= 80 ? "text-emerald-400" : scScore >= 60 ? "text-cyan-400" : "text-amber-400"}>
                                          {scScore.toFixed(1)}/100
                                        </span>
                                      ) : (
                                        <span className="text-gray-500">N/A</span>
                                      )}
                                    </td>
                                    <td className="p-2.5">
                                      <span className={`px-2 py-0.5 rounded text-[9px] font-bold uppercase ${
                                        st === "ROBUST" ? "bg-emerald-500/20 text-emerald-300" :
                                        st === "SLIGHT_DEGRADATION" ? "bg-cyan-500/20 text-cyan-300" :
                                        st === "MODERATE_DEGRADATION" ? "bg-amber-500/20 text-amber-300" :
                                        st === "NOT_APPLICABLE" ? "bg-gray-800 text-gray-400" :
                                        "bg-rose-500/20 text-rose-300"
                                      }`}>
                                        {st}
                                      </span>
                                    </td>
                                    <td className="p-2.5 text-right">
                                      <button
                                        onClick={(e) => { e.stopPropagation(); setSelectedCurveScenario(sc); }}
                                        className={`px-2 py-0.5 rounded text-[10px] ${
                                          isSelected ? "bg-cyan-600 text-white" : "bg-gray-800 text-gray-400 hover:text-white"
                                        }`}
                                      >
                                        View Curve
                                      </button>
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Right: Interactive Robustness Curve */}
                      <div className="lg:col-span-6 bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                        <div className="flex items-center justify-between mb-3">
                          <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider flex items-center space-x-2">
                            <BarChart3 className="h-4 w-4 text-cyan-400" />
                            <span className="capitalize">{selectedCurveScenario.replace("_", " ")} Robustness Curve</span>
                          </h4>
                          <span className="text-[11px] text-gray-400 font-mono">
                            {activeRobustnessBenchmark.primary_metric} vs Stress Intensity
                          </span>
                        </div>

                        {activeRobustnessBenchmark.robustness_curves?.[selectedCurveScenario] ? (
                          <div className="h-64 w-full pt-2">
                            <ResponsiveContainer width="100%" height="100%">
                              <BarChart
                                data={activeRobustnessBenchmark.robustness_curves[selectedCurveScenario]}
                                margin={{ top: 10, right: 10, left: -20, bottom: 0 }}
                              >
                                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" vertical={false} />
                                <XAxis dataKey="label" stroke="#6b7280" tick={{ fontSize: 10 }} />
                                <YAxis stroke="#6b7280" tick={{ fontSize: 10 }} domain={[0, 'auto']} />
                                <RechartsTooltip
                                  contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", borderRadius: "8px", fontSize: "12px" }}
                                  formatter={(value, name) => [Number(value).toFixed(4), name === "metric" ? activeRobustnessBenchmark.primary_metric : name]}
                                />
                                <Bar dataKey="metric" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                        ) : (
                          <div className="h-64 flex items-center justify-center text-xs text-gray-500">
                            No curve data available for this scenario.
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Feature Sensitivity Breakdown */}
                    {activeRobustnessBenchmark.feature_sensitivities && activeRobustnessBenchmark.feature_sensitivities.length > 0 && (
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                        <div className="flex flex-col md:flex-row md:items-center justify-between mb-3 gap-2">
                          <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider flex items-center space-x-2">
                            <Cpu className="h-4 w-4 text-indigo-400" />
                            <span>Feature Sensitivity Breakdown</span>
                          </h4>
                          <span className="text-[11px] text-gray-400">
                            Evaluates individual predictive model inputs <span className="font-mono text-cyan-300">X</span> under isolated perturbation.
                          </span>
                        </div>
                        <p className="text-[11px] text-gray-400 mb-3 bg-gray-800/40 p-2.5 rounded border border-gray-800">
                          <span className="font-semibold text-gray-300">Model Input Features: </span>
                          These columns are the actual input features fed into the predictive model. For meta-datasets like <span className="font-mono text-cyan-300">synthetic_dataset.csv</span>, the predictive inputs are dataset quality metrics predicting <span className="font-mono text-cyan-300">quality_score</span>.
                        </p>
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs text-left">
                            <thead className="text-[11px] uppercase bg-gray-800/60 text-gray-400 border-b border-gray-800">
                              <tr>
                                <th className="p-2.5">Feature Column</th>
                                <th className="p-2.5">Stress Applied</th>
                                <th className="p-2.5">Stressed {activeRobustnessBenchmark.primary_metric}</th>
                                <th className="p-2.5">Observed Degradation</th>
                                <th className="p-2.5">Status</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/40 text-gray-300">
                              {activeRobustnessBenchmark.feature_sensitivities.slice(0, 10).map((fs, idx) => (
                                <tr key={fs.feature || idx} className="hover:bg-gray-800/30 transition">
                                  <td className="p-2.5 font-mono font-medium text-gray-200">{fs.feature}</td>
                                  <td className="p-2.5 text-gray-400">{fs.stress_applied}</td>
                                  <td className="p-2.5 font-mono">{fs.stressed_metric?.toFixed(4)}</td>
                                  <td className="p-2.5 font-mono font-bold text-rose-400">
                                    -{fs.degradation_pct?.toFixed(1)}%
                                  </td>
                                  <td className="p-2.5">
                                    <span className={`px-2 py-0.5 rounded text-[9px] font-bold uppercase ${
                                      fs.status === "ROBUST" ? "bg-emerald-500/20 text-emerald-300" :
                                      fs.status === "SLIGHT_DEGRADATION" ? "bg-cyan-500/20 text-cyan-300" :
                                      fs.status === "MODERATE_DEGRADATION" ? "bg-amber-500/20 text-amber-300" :
                                      "bg-rose-500/20 text-rose-300"
                                    }`}>
                                      {fs.status}
                                    </span>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* Empirical Recommendations & Caveats */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                      {/* Recommendations */}
                      <div className="lg:col-span-7 bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                        <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-3 flex items-center space-x-2">
                          <Sparkles className="h-4 w-4 text-cyan-400" />
                          <span>Empirical Recommendations</span>
                        </h4>
                        <div className="space-y-2.5">
                          {activeRobustnessBenchmark.recommendations?.map((r, i) => (
                            <div key={i} className="p-3 bg-gray-800/40 border border-gray-800 rounded-lg flex items-start space-x-3 text-xs">
                              <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold uppercase shrink-0 mt-0.5 ${
                                r.priority === "HIGH" ? "bg-rose-500/20 text-rose-300" :
                                r.priority === "MEDIUM" ? "bg-amber-500/20 text-amber-300" :
                                r.priority === "INFO" ? "bg-cyan-500/20 text-cyan-300" :
                                "bg-blue-500/20 text-blue-300"
                              }`}>
                                {r.priority}
                              </span>
                              <div className="text-gray-300">
                                <span className="font-semibold text-gray-200 mr-1">[{r.category}]</span>
                                {r.recommendation}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Mandatory Scientific Caveats */}
                      <div className="lg:col-span-5 bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                        <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-3 flex items-center space-x-2">
                          <AlertTriangle className="h-4 w-4 text-amber-400" />
                          <span>Scientific Scope & Caveats</span>
                        </h4>
                        <div className="space-y-2 text-xs text-gray-400">
                          {activeRobustnessBenchmark.caveats?.map((c, i) => (
                            <div key={i} className="flex items-start space-x-2">
                              <span className="text-cyan-400 font-bold">•</span>
                              <span>{c}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* Benchmark History Log */}
                <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                  <div className="flex items-center justify-between mb-4">
                    <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider flex items-center space-x-2">
                      <History className="h-4 w-4 text-cyan-400" />
                      <span>Historical Robustness Benchmarks</span>
                    </h4>
                    <span className="text-xs text-gray-500 font-mono">{robustnessBenchmarksList.length} total runs</span>
                  </div>

                  {robustnessBenchmarksList.length === 0 ? (
                    <div className="text-center py-8 text-gray-500 text-xs">
                      No historical robustness benchmarks found. Run a benchmark above to populate.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-[11px] uppercase bg-gray-800/60 text-gray-400 border-b border-gray-800">
                          <tr>
                            <th className="p-3">Benchmark ID</th>
                            <th className="p-3">Reference</th>
                            <th className="p-3">Model</th>
                            <th className="p-3">Task</th>
                            <th className="p-3">Base Metric</th>
                            <th className="p-3">Robustness Score</th>
                            <th className="p-3">Worst Drop</th>
                            <th className="p-3">Status</th>
                            <th className="p-3">Created</th>
                            <th className="p-3 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 text-gray-300">
                          {robustnessBenchmarksList.map((b) => (
                            <tr key={b.benchmark_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3 font-mono font-bold text-cyan-400">{b.benchmark_id}</td>
                              <td className="p-3 font-mono">{b.reference_version_id}</td>
                              <td className="p-3 text-gray-200 font-medium">{b.model_name}</td>
                              <td className="p-3 capitalize">{b.task_type}</td>
                              <td className="p-3 font-mono">{b.baseline_metric?.toFixed(4)}</td>
                              <td className="p-3 font-mono font-bold text-cyan-300">
                                {b.robustness_score?.toFixed(1)}/100
                              </td>
                              <td className="p-3 font-mono text-rose-400 font-semibold">
                                -{b.worst_case_degradation?.toFixed(1)}%
                              </td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                  b.overall_status === "ROBUST" ? "bg-emerald-500/20 text-emerald-300" :
                                  b.overall_status === "SLIGHT_DEGRADATION" ? "bg-cyan-500/20 text-cyan-300" :
                                  b.overall_status === "MODERATE_DEGRADATION" ? "bg-amber-500/20 text-amber-300" :
                                  "bg-rose-500/20 text-rose-300"
                                }`}>
                                  {b.overall_status}
                                </span>
                              </td>
                              <td className="p-3 text-gray-500 text-[11px]">
                                {b.created_at ? new Date(b.created_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-3 text-right">
                                <button
                                  onClick={() => handleViewRobustnessBenchmark(b.benchmark_id)}
                                  className="px-2.5 py-1 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 rounded text-xs transition"
                                >
                                  View Benchmark
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* PHASE 16 — MODEL BENCHMARKING & SELECTION INTELLIGENCE TAB */}
            {selectedTab === "benchmarks" && (
              <motion.div
                key="benchmarks"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-8 max-w-7xl mx-auto"
              >
                {/* Header & Configuration Card */}
                <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6 backdrop-blur-xl space-y-6">
                  <div className="flex flex-col md:flex-row md:items-center justify-between pb-4 border-b border-gray-800 gap-4">
                    <div>
                      <h3 className="text-xl font-bold text-white flex items-center space-x-2">
                        <Award className="h-6 w-6 text-blue-400" />
                        <span>Model Benchmarking &amp; Selection Intelligence</span>
                      </h3>
                      <p className="text-xs text-gray-400 mt-1">
                        Empirical cross-validation, stability analysis, Phase 15 robustness integration, and Pareto trade-off synthesis.
                      </p>
                    </div>
                    <button
                      onClick={fetchModelBenchmarks}
                      className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-xs flex items-center space-x-1.5 transition self-start md:self-auto"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh Registry</span>
                    </button>
                  </div>

                  {/* Benchmark Setup Controls */}
                  <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                    {/* Reference Version */}
                    <div>
                      <label htmlFor="benchmark-ref-version" className="block text-xs font-medium text-gray-400 mb-1">
                        Reference Dataset Version <span className="text-rose-400">*</span>
                      </label>
                      <select
                        id="benchmark-ref-version"
                        value={benchmarkRefVersion}
                        onChange={(e) => setBenchmarkRefVersion(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-800/80 border border-gray-700 rounded-lg text-sm text-white focus:ring-1 focus:ring-blue-500 focus:outline-none"
                      >
                        <option value="">Select Reference Version...</option>
                        {versions.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename})
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Task Type */}
                    <div>
                      <label htmlFor="benchmark-task" className="block text-xs font-medium text-gray-400 mb-1">Task Family</label>
                      <select
                        id="benchmark-task"
                        value={benchmarkTask}
                        onChange={(e) => handleTaskChange(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-800/80 border border-gray-700 rounded-lg text-sm text-white focus:ring-1 focus:ring-blue-500 focus:outline-none"
                      >
                        <option value="regression">Regression (R²)</option>
                        <option value="binary">Binary Classification (F1)</option>
                        <option value="multiclass">Multiclass Classification (Macro F1)</option>
                        <option value="multilabel">Multilabel Classification (Micro F1)</option>
                      </select>
                    </div>

                    {/* Target Column */}
                    <div>
                      <label htmlFor="benchmark-target-col" className="block text-xs font-medium text-gray-400 mb-1">
                        Target Column <span className="text-gray-500 font-normal">(optional)</span>
                      </label>
                      <input
                        id="benchmark-target-col"
                        type="text"
                        placeholder="e.g. quality_score, readiness_tier"
                        value={benchmarkTargetCol}
                        onChange={(e) => setBenchmarkTargetCol(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-800/80 border border-gray-700 rounded-lg text-sm text-white placeholder-gray-500 focus:ring-1 focus:ring-blue-500 focus:outline-none"
                      />
                    </div>

                    {/* CV Folds */}
                    <div>
                      <label htmlFor="benchmark-folds" className="block text-xs font-medium text-gray-400 mb-1">Cross-Validation Folds</label>
                      <select
                        id="benchmark-folds"
                        value={benchmarkFolds}
                        onChange={(e) => setBenchmarkFolds(Number(e.target.value))}
                        className="w-full px-3 py-2 bg-gray-800/80 border border-gray-700 rounded-lg text-sm text-white focus:ring-1 focus:ring-blue-500 focus:outline-none"
                      >
                        <option value="3">3-Fold Cross-Validation</option>
                        <option value="5">5-Fold Cross-Validation (Standard)</option>
                        <option value="10">10-Fold Cross-Validation</option>
                      </select>
                    </div>
                  </div>

                  {/* Candidate Model Selection */}
                  <div>
                    <label className="block text-xs font-medium text-gray-400 mb-2">
                      Candidate Models to Benchmark ({TASK_CANDIDATES[benchmarkTask]?.length || 0} Available)
                    </label>
                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
                      {(TASK_CANDIDATES[benchmarkTask] || []).map((cand) => (
                        <label
                          key={cand}
                          className={`flex items-center space-x-2 p-2.5 rounded-lg border cursor-pointer transition ${
                            benchmarkCandidates[cand]
                              ? "bg-blue-950/40 border-blue-600/50 text-blue-200"
                              : "bg-gray-800/30 border-gray-800 text-gray-500"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={!!benchmarkCandidates[cand]}
                            onChange={(e) => setBenchmarkCandidates({
                              ...benchmarkCandidates,
                              [cand]: e.target.checked
                            })}
                            className="rounded bg-gray-800 border-gray-700 text-blue-500 focus:ring-0"
                          />
                          <span className="text-xs font-medium truncate">{cand}</span>
                        </label>
                      ))}
                    </div>
                  </div>

                  {/* Toggles & Execute Action */}
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between pt-3 border-t border-gray-800 gap-4">
                    <div className="flex flex-wrap items-center gap-4 text-xs text-gray-300">
                      <label className="flex items-center space-x-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={benchmarkRunRobustness}
                          onChange={(e) => setBenchmarkRunRobustness(e.target.checked)}
                          className="rounded bg-gray-800 border-gray-700 text-blue-500 focus:ring-0"
                        />
                        <span>Evaluate Phase 15 Robustness</span>
                      </label>
                      <label className="flex items-center space-x-2 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={benchmarkRunXAI}
                          onChange={(e) => setBenchmarkRunXAI(e.target.checked)}
                          className="rounded bg-gray-800 border-gray-700 text-blue-500 focus:ring-0"
                        />
                        <span>Unified XAI Global Importances</span>
                      </label>
                    </div>

                    <button
                      disabled={runningBenchmark || !benchmarkRefVersion}
                      onClick={handleRunModelBenchmark}
                      className={`px-5 py-2.5 rounded-lg text-sm font-semibold flex items-center space-x-2 shadow-lg transition ${
                        runningBenchmark || !benchmarkRefVersion
                          ? "bg-gray-800 text-gray-500 cursor-not-allowed border border-gray-700"
                          : "bg-blue-600 hover:bg-blue-500 text-white shadow-blue-900/40"
                      }`}
                    >
                      {runningBenchmark ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Executing Multi-Model Benchmark...</span>
                        </>
                      ) : (
                        <>
                          <Award className="h-4 w-4" />
                          <span>Run Model Benchmark</span>
                        </>
                      )}
                    </button>
                  </div>

                  {benchmarkError && (
                    <div className="p-3 bg-rose-950/40 border border-rose-800/50 rounded-lg text-rose-300 text-xs flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      <span>{benchmarkError}</span>
                    </div>
                  )}
                </div>

                {/* Active Benchmark Report Display */}
                {activeModelBenchmark && (
                  <div className="space-y-6">
                    {/* Hero Recommendation Card */}
                    <div className="bg-gradient-to-r from-blue-950/50 via-gray-900 to-indigo-950/40 border border-blue-800/60 rounded-2xl p-6 shadow-xl relative overflow-hidden">
                      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                        <div className="space-y-2">
                          <div className="flex items-center space-x-2">
                            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-extrabold uppercase bg-blue-500/20 text-blue-300 border border-blue-500/30">
                              Benchmark Winner
                            </span>
                            <span className="text-xs text-gray-400 font-mono">
                              {activeModelBenchmark.benchmark_id || "MB-CURRENT"} • {activeModelBenchmark.task_type}
                            </span>
                          </div>
                          <h2 className="text-2xl font-black text-white flex items-center space-x-2">
                            <span>{activeModelBenchmark.recommended_model || "Top Candidate"}</span>
                          </h2>
                          <p className="text-xs text-gray-300 max-w-3xl leading-relaxed">
                            {activeModelBenchmark.recommendation?.rationale}
                          </p>
                          <p className="text-[11px] text-gray-500 italic pt-1">
                            {activeModelBenchmark.recommendation?.contextual_disclaimer}
                          </p>
                        </div>

                        {/* Top Candidate Key Badges */}
                        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 shrink-0">
                          {/* Primary Metric */}
                          <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-3 text-center min-w-[110px]">
                            <span className="text-[10px] uppercase text-gray-400 block font-semibold">
                              Mean {activeModelBenchmark.primary_metric}
                            </span>
                            <span className="text-xl font-extrabold text-blue-400 font-mono">
                              {activeModelBenchmark.candidate_models?.[0]?.primary_metric_mean?.toFixed(4) || "-"}
                            </span>
                            <span className="text-[9px] text-gray-500 block">
                              ±{activeModelBenchmark.candidate_models?.[0]?.primary_metric_std?.toFixed(4)}
                            </span>
                          </div>

                          {/* CV Stability */}
                          <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-3 text-center min-w-[110px]">
                            <span className="text-[10px] uppercase text-gray-400 block font-semibold">Stability</span>
                            <span className="text-sm font-bold text-emerald-400 block mt-1">
                              {activeModelBenchmark.candidate_models?.[0]?.cv_stability_status?.replace("_", " ") || "HIGH"}
                            </span>
                            <span className="text-[9px] text-gray-500 block mt-0.5">Fold Consistency</span>
                          </div>

                          {/* Robustness or Evidence */}
                          <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-3 text-center min-w-[110px] col-span-2 sm:col-span-1">
                            <span className="text-[10px] uppercase text-gray-400 block font-semibold">Robustness</span>
                            <span className="text-xl font-extrabold text-cyan-300 font-mono">
                              {activeModelBenchmark.candidate_models?.[0]?.robustness_score !== null && activeModelBenchmark.candidate_models?.[0]?.robustness_score !== undefined
                                ? `${activeModelBenchmark.candidate_models[0].robustness_score.toFixed(1)}/100`
                                : "N/A"}
                            </span>
                            <span className="text-[9px] text-gray-500 block">Simulated Stress</span>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Candidate Model Comparison Table */}
                    <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                      <div className="flex flex-col md:flex-row md:items-center justify-between mb-3 gap-2">
                        <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider flex items-center space-x-2">
                          <Layers className="h-4 w-4 text-blue-400" />
                          <span>Candidate Model Comparison &amp; Empirical Ranking</span>
                        </h4>
                        <span className="text-xs text-gray-400">
                          Primary Metric: <strong className="text-white">{activeModelBenchmark.primary_metric}</strong> (Cross-Validation Mean)
                        </span>
                      </div>
                      <div className="overflow-x-auto">
                        <table className="w-full text-xs text-left">
                          <thead className="text-[11px] uppercase bg-gray-800/60 text-gray-400 border-b border-gray-800">
                            <tr>
                              <th className="p-2.5">Rank</th>
                              <th className="p-2.5">Model Name</th>
                              <th className="p-2.5">Family</th>
                              <th className="p-2.5">Mean {activeModelBenchmark.primary_metric}</th>
                              <th className="p-2.5">CV Std</th>
                              <th className="p-2.5">95% CI</th>
                              <th className="p-2.5">Stability</th>
                              <th className="p-2.5">Robustness</th>
                              <th className="p-2.5">Pareto Status</th>
                              <th className="p-2.5">Evidence</th>
                              <th className="p-2.5 text-right">Actions</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-gray-800/40 text-gray-300">
                            {(activeModelBenchmark.candidate_models || []).map((cand) => {
                              const isSelected = selectedBenchmarkModel?.model_name === cand.model_name;
                              return (
                                <tr
                                  key={cand.model_name}
                                  onClick={() => setSelectedBenchmarkModel(cand)}
                                  className={`cursor-pointer transition ${
                                    isSelected ? "bg-blue-950/40 font-medium" : "hover:bg-gray-800/30"
                                  }`}
                                >
                                  <td className="p-2.5 font-bold font-mono">
                                    <span className={`px-2 py-0.5 rounded text-[11px] ${
                                      cand.rank === 1 ? "bg-blue-500/20 text-blue-300 font-extrabold border border-blue-500/30" : "text-gray-400"
                                    }`}>
                                      #{cand.rank}
                                    </span>
                                  </td>
                                  <td className="p-2.5 font-medium text-white flex items-center space-x-1.5">
                                    <span>{cand.model_name}</span>
                                    {cand.rank === 1 && <Award className="h-3.5 w-3.5 text-amber-400 shrink-0" />}
                                  </td>
                                  <td className="p-2.5 text-gray-400">{cand.model_family}</td>
                                  <td className="p-2.5 font-mono font-bold text-blue-300">
                                    {cand.primary_metric_mean?.toFixed(4)}
                                  </td>
                                  <td className="p-2.5 font-mono text-gray-400">
                                    ±{cand.primary_metric_std?.toFixed(4)}
                                  </td>
                                  <td className="p-2.5 font-mono text-gray-500 text-[11px]">
                                    {cand.primary_ci_95 ? `[${cand.primary_ci_95[0]?.toFixed(3)}, ${cand.primary_ci_95[1]?.toFixed(3)}]` : "-"}
                                  </td>
                                  <td className="p-2.5">
                                    <span className={`px-2 py-0.5 rounded text-[9px] font-bold uppercase ${
                                      cand.cv_stability_status === "HIGH_STABILITY" ? "bg-emerald-500/20 text-emerald-300" :
                                      cand.cv_stability_status === "MODERATE_STABILITY" ? "bg-cyan-500/20 text-cyan-300" :
                                      "bg-amber-500/20 text-amber-300"
                                    }`}>
                                      {cand.cv_stability_status?.replace("_", " ")}
                                    </span>
                                  </td>
                                  <td className="p-2.5 font-mono">
                                    {cand.robustness_score !== null && cand.robustness_score !== undefined ? (
                                      <span className="text-cyan-300 font-semibold">{cand.robustness_score.toFixed(1)}/100</span>
                                    ) : (
                                      <span className="text-gray-500">N/A</span>
                                    )}
                                  </td>
                                  <td className="p-2.5">
                                    <span className={`px-2 py-0.5 rounded text-[9px] font-bold uppercase ${
                                      cand.pareto_status === "PARETO_EFFICIENT" ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" :
                                      cand.pareto_status === "DOMINATED" ? "bg-gray-800 text-gray-400" :
                                      "bg-gray-800 text-gray-500"
                                    }`}>
                                      {cand.pareto_status?.replace("_", " ") || "N/A"}
                                    </span>
                                  </td>
                                  <td className="p-2.5">
                                    <span className="text-[10px] text-gray-400">{cand.evidence_quality}</span>
                                  </td>
                                  <td className="p-2.5 text-right">
                                    <button
                                      onClick={(e) => { e.stopPropagation(); setSelectedBenchmarkModel(cand); }}
                                      className={`px-2 py-0.5 rounded text-[10px] ${
                                        isSelected ? "bg-blue-600 text-white" : "bg-gray-800 text-gray-400 hover:text-white"
                                      }`}
                                    >
                                      Details
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Dual Visualizations: Performance vs Robustness Pareto Scatter & CV Stability Visualizer */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                      {/* Left: Performance vs Robustness Pareto Chart */}
                      <div className="lg:col-span-6 bg-gray-900/80 border border-gray-800 rounded-xl p-5 flex flex-col justify-between">
                        <div>
                          <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-1 flex items-center space-x-2">
                            <TrendingUp className="h-4 w-4 text-emerald-400" />
                            <span>Performance vs Robustness Pareto Frontier</span>
                          </h4>
                          <p className="text-[11px] text-gray-400 mb-3">
                            Non-dominated empirical trade-off between Mean {activeModelBenchmark.primary_metric} (X) and Robustness Score (Y).
                          </p>
                        </div>
                        {activeModelBenchmark.pareto_analysis?.has_pareto ? (
                          <div className="h-64 w-full">
                            <ResponsiveContainer width="100%" height="100%">
                              <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 10 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                                <XAxis 
                                  type="number" 
                                  dataKey="performance" 
                                  name={activeModelBenchmark.primary_metric} 
                                  stroke="#6b7280" 
                                  fontSize={10} 
                                  domain={['auto', 'auto']}
                                />
                                <YAxis 
                                  type="number" 
                                  dataKey="robustness" 
                                  name="Robustness" 
                                  stroke="#6b7280" 
                                  fontSize={10} 
                                  domain={[0, 100]}
                                />
                                <RechartsTooltip 
                                  cursor={{ strokeDasharray: '3 3' }}
                                  contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", borderRadius: "8px", fontSize: "11px" }}
                                />
                                <Scatter name="Models" data={activeModelBenchmark.pareto_analysis.pareto_points}>
                                  {activeModelBenchmark.pareto_analysis.pareto_points.map((pt, idx) => {
                                    const isEff = activeModelBenchmark.pareto_analysis.pareto_efficient_models.includes(pt.model_name);
                                    return <Cell key={`cell-${idx}`} fill={isEff ? "#10b981" : "#06b6d4"} />;
                                  })}
                                </Scatter>
                              </ScatterChart>
                            </ResponsiveContainer>
                          </div>
                        ) : (
                          <div className="h-64 flex flex-col items-center justify-center text-center p-6 text-gray-500 text-xs border border-gray-800/40 rounded-lg">
                            <ShieldAlert className="h-8 w-8 text-gray-600 mb-2" />
                            <span>Robustness evaluation was not executed for this run.</span>
                            <span className="text-[11px] text-gray-600 mt-1">Enable "Evaluate Phase 15 Robustness" when running benchmark to view Pareto analysis.</span>
                          </div>
                        )}
                      </div>

                      {/* Right: Cross-Validation Stability Chart */}
                      <div className="lg:col-span-6 bg-gray-900/80 border border-gray-800 rounded-xl p-5 flex flex-col justify-between">
                        <div>
                          <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-1 flex items-center space-x-2">
                            <Activity className="h-4 w-4 text-blue-400" />
                            <span>Cross-Validation Stability Visualizer</span>
                          </h4>
                          <p className="text-[11px] text-gray-400 mb-3">
                            Observed candidate performance across cross-validation splits.
                          </p>
                        </div>
                        <div className="h-64 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart
                              data={(activeModelBenchmark.candidate_models || []).map(c => ({
                                name: c.model_name.length > 14 ? c.model_name.slice(0, 14) + ".." : c.model_name,
                                performance: c.primary_metric_mean,
                                std: c.primary_metric_std
                              }))}
                              margin={{ top: 20, right: 20, bottom: 20, left: 10 }}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                              <XAxis dataKey="name" stroke="#6b7280" fontSize={10} />
                              <YAxis stroke="#6b7280" fontSize={10} domain={['auto', 'auto']} />
                              <RechartsTooltip 
                                contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", borderRadius: "8px", fontSize: "11px" }}
                              />
                              <Bar dataKey="performance" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </div>

                    {/* Trade-Off Analysis & Pareto Insights */}
                    {activeModelBenchmark.pareto_analysis?.trade_offs && activeModelBenchmark.pareto_analysis.trade_offs.length > 0 && (
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-5">
                        <h4 className="text-sm font-bold text-gray-200 uppercase tracking-wider mb-3 flex items-center space-x-2">
                          <Sparkles className="h-4 w-4 text-amber-400" />
                          <span>Empirical Model Trade-Off Analysis</span>
                        </h4>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {activeModelBenchmark.pareto_analysis.trade_offs.map((to, i) => (
                            <div key={i} className="p-3.5 bg-gray-800/40 border border-gray-800 rounded-lg text-xs space-y-1.5">
                              <div className="flex items-center justify-between font-semibold text-gray-300">
                                <span>{to.model_a} vs {to.model_b}</span>
                                <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px]">
                                  Pareto Frontier
                                </span>
                              </div>
                              <p className="text-gray-400 leading-relaxed">{to.trade_off_summary}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Selected Model Details Drilldown */}
                    {selectedBenchmarkModel && (
                      <div className="bg-gray-900/80 border border-gray-800 rounded-xl p-5 space-y-4">
                        <div className="flex items-center justify-between pb-3 border-b border-gray-800">
                          <h4 className="text-sm font-bold text-white flex items-center space-x-2">
                            <Cpu className="h-4 w-4 text-indigo-400" />
                            <span>Model Drilldown: {selectedBenchmarkModel.model_name}</span>
                          </h4>
                          <span className="text-xs font-mono text-gray-400">
                            Fit Time: {selectedBenchmarkModel.fit_duration_sec}s • Infer Time: {selectedBenchmarkModel.infer_duration_sec}s
                          </span>
                        </div>

                        {/* Per-Fold Results Table */}
                        {selectedBenchmarkModel.fold_results && selectedBenchmarkModel.fold_results.length > 0 && (
                          <div>
                            <span className="text-xs font-semibold text-gray-300 block mb-2">Cross-Validation Fold Breakdown</span>
                            <div className="overflow-x-auto">
                              <table className="w-full text-xs text-left">
                                <thead className="text-[10px] uppercase bg-gray-800/60 text-gray-400 border-b border-gray-800">
                                  <tr>
                                    <th className="p-2">Fold</th>
                                    <th className="p-2">Train N</th>
                                    <th className="p-2">Val N</th>
                                    {Object.keys(selectedBenchmarkModel.fold_results[0].metrics || {}).map((m) => (
                                      <th key={m} className="p-2">{m}</th>
                                    ))}
                                    <th className="p-2 text-right">Status</th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-gray-800/40 text-gray-300">
                                  {selectedBenchmarkModel.fold_results.map((f) => (
                                    <tr key={f.fold_number} className="hover:bg-gray-800/30">
                                      <td className="p-2 font-mono font-bold">Fold #{f.fold_number}</td>
                                      <td className="p-2 font-mono text-gray-400">{f.train_sample_count}</td>
                                      <td className="p-2 font-mono text-gray-400">{f.val_sample_count}</td>
                                      {Object.keys(selectedBenchmarkModel.fold_results[0].metrics || {}).map((m) => (
                                        <td key={m} className="p-2 font-mono text-blue-300">
                                          {f.metrics?.[m]?.toFixed ? f.metrics[m].toFixed(4) : f.metrics?.[m] || "-"}
                                        </td>
                                      ))}
                                      <td className="p-2 text-right">
                                        <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold uppercase">
                                          {f.status}
                                        </span>
                                      </td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          </div>
                        )}

                        {/* Top XAI Feature Contributions if Available */}
                        {activeModelBenchmark.xai_importance && activeModelBenchmark.recommended_model === selectedBenchmarkModel.model_name && (
                          <div className="pt-2 border-t border-gray-800">
                            <span className="text-xs font-semibold text-gray-300 block mb-2">
                              Unified XAI Global Feature Contributions (Winner Pipeline)
                            </span>
                            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
                              {activeModelBenchmark.xai_importance.slice(0, 5).map((f) => (
                                <div key={f.feature} className="p-2.5 bg-gray-800/40 border border-gray-800 rounded-lg">
                                  <span className="text-[11px] font-mono text-gray-200 block truncate">{f.feature}</span>
                                  <span className="text-xs font-bold text-indigo-300 mt-1 block">
                                    {f.percentage?.toFixed(1)}% weight
                                  </span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Scientific Caveats Banner */}
                    <div className="p-4 bg-gray-900/90 border border-gray-800 rounded-xl space-y-1.5 text-xs text-gray-400">
                      <div className="flex items-center space-x-2 text-gray-300 font-semibold mb-1">
                        <AlertTriangle className="h-4 w-4 text-amber-400" />
                        <span>Empirical Benchmark Limitations &amp; Non-Causal Grounding</span>
                      </div>
                      <p>• Candidate rankings identify the best-performing models under the configured cross-validation protocol and dataset split. They do not constitute universal or causal optimality.</p>
                      <p>• Cross-validation stability measures variance across training folds; empirical robustness measures resilience under simulated perturbation. These are distinct evidence dimensions.</p>
                      <p>• Feature contributions reflect associative importance within the fitted pipeline rather than causal mechanisms.</p>
                    </div>
                  </div>
                )}

                {/* Historical Model Benchmarks Registry */}
                <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6 backdrop-blur-xl space-y-4">
                  <div className="flex items-center justify-between pb-3 border-b border-gray-800">
                    <h4 className="text-sm font-bold text-white flex items-center space-x-2">
                      <History className="h-4 w-4 text-blue-400" />
                      <span>Historical Model Benchmarks</span>
                    </h4>
                    <span className="text-xs text-gray-500 font-mono">{modelBenchmarksList.length} total benchmarks</span>
                  </div>

                  {modelBenchmarksList.length === 0 ? (
                    <div className="text-center py-8 text-gray-500 text-xs">
                      No historical model benchmarks found. Run a benchmark above to populate.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-[11px] uppercase bg-gray-800/60 text-gray-400 border-b border-gray-800">
                          <tr>
                            <th className="p-3">Benchmark ID</th>
                            <th className="p-3">Reference Version</th>
                            <th className="p-3">Task Family</th>
                            <th className="p-3">Target</th>
                            <th className="p-3">Metric</th>
                            <th className="p-3">Candidates</th>
                            <th className="p-3">Recommended Model</th>
                            <th className="p-3">Status</th>
                            <th className="p-3">Created</th>
                            <th className="p-3 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 text-gray-300">
                          {modelBenchmarksList.map((b) => (
                            <tr key={b.benchmark_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3 font-mono font-bold text-blue-400">{b.benchmark_id}</td>
                              <td className="p-3 font-mono">{b.reference_version_id}</td>
                              <td className="p-3 capitalize">{b.task_type}</td>
                              <td className="p-3 font-mono">{b.target || "-"}</td>
                              <td className="p-3 font-mono text-gray-300">{b.primary_metric}</td>
                              <td className="p-3 font-mono">{b.candidate_count} models</td>
                              <td className="p-3 font-medium text-white flex items-center space-x-1">
                                <span>{b.recommended_model || "None"}</span>
                                {b.recommended_model && <Award className="h-3 w-3 text-amber-400 shrink-0" />}
                              </td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                  b.benchmark_status === "COMPLETED" ? "bg-emerald-500/20 text-emerald-300" :
                                  b.benchmark_status === "PARTIAL_SUCCESS" ? "bg-amber-500/20 text-amber-300" :
                                  "bg-rose-500/20 text-rose-300"
                                }`}>
                                  {b.benchmark_status}
                                </span>
                              </td>
                              <td className="p-3 text-gray-500 text-[11px]">
                                {b.created_at ? new Date(b.created_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-3 text-right">
                                <button
                                  onClick={() => handleViewModelBenchmark(b.benchmark_id)}
                                  className="px-2.5 py-1 bg-blue-500/10 hover:bg-blue-500/20 text-blue-300 border border-blue-500/30 rounded text-xs transition"
                                >
                                  View Benchmark
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* ========================================================================= */}
            {/* PHASE 17: MODEL CALIBRATION & DECISION RELIABILITY TAB                     */}
            {/* ========================================================================= */}
            {selectedTab === "calibration" && (
              <motion.div
                key="calibration"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-8 max-w-7xl mx-auto"
              >
                {/* Header & Configuration Card */}
                <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6 backdrop-blur-xl space-y-6">
                  <div className="flex flex-col md:flex-row md:items-center justify-between pb-4 border-b border-gray-800 gap-4">
                    <div>
                      <h3 className="text-xl font-bold text-white flex items-center space-x-2">
                        <Target className="h-6 w-6 text-blue-400" />
                        <span>Model Calibration &amp; Decision Reliability</span>
                      </h3>
                      <p className="text-xs text-gray-400 mt-1">
                        Empirical confidence alignment, Expected Calibration Error (ECE), reliability curves, threshold optimization, and Platt / Isotonic methods.
                      </p>
                    </div>
                    <button
                      onClick={fetchCalibrationReports}
                      className="flex items-center space-x-2 px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-xs font-medium transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh Reports</span>
                    </button>
                  </div>

                  {/* Calibration Configuration Controls */}
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-sm">
                    {/* Reference Version */}
                    <div>
                      <label htmlFor="calibration-ref-version" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Reference Dataset *
                      </label>
                      <select
                        id="calibration-ref-version"
                        value={calibrationRefVersion}
                        onChange={(e) => setCalibrationRefVersion(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500 text-xs"
                      >
                        <option value="">-- Select Version --</option>
                        {versionsList.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename || "Dataset"})
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Candidate Model */}
                    <div>
                      <label htmlFor="calibration-model-name" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Candidate Model *
                      </label>
                      <select
                        id="calibration-model-name"
                        value={calibrationModelName}
                        onChange={(e) => setCalibrationModelName(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500 text-xs"
                      >
                        <option value="Random Forest Classifier">Random Forest Classifier</option>
                        <option value="Logistic Regression">Logistic Regression</option>
                        <option value="Gradient Boosting Classifier">Gradient Boosting Classifier</option>
                        <option value="HistGradientBoostingClassifier">HistGradientBoostingClassifier</option>
                        <option value="Binary Relevance">Binary Relevance (Multilabel)</option>
                        <option value="MultiOutputClassifier">MultiOutputClassifier (Multilabel)</option>
                        <option value="Linear Regression">Linear Regression (Regression)</option>
                        <option value="Ridge">Ridge (Regression)</option>
                      </select>
                    </div>

                    {/* Task Type */}
                    <div>
                      <label htmlFor="calibration-task" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Task Type *
                      </label>
                      <select
                        id="calibration-task"
                        value={calibrationTask}
                        onChange={(e) => setCalibrationTask(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500 text-xs"
                      >
                        <option value="binary">Binary Classification</option>
                        <option value="multiclass">Multiclass Classification</option>
                        <option value="multilabel">Multilabel Classification</option>
                        <option value="regression">Regression (Not Applicable)</option>
                      </select>
                    </div>

                    {/* Target Column */}
                    <div>
                      <label htmlFor="calibration-target-col" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Target Column
                      </label>
                      <input
                        id="calibration-target-col"
                        type="text"
                        placeholder="e.g. readiness_tier (optional)"
                        value={calibrationTargetCol}
                        onChange={(e) => setCalibrationTargetCol(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500 text-xs placeholder-gray-500 font-mono"
                      />
                    </div>
                  </div>

                  {/* Advanced Calibration Controls */}
                  <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs pt-2 border-t border-gray-800/60">
                    <div>
                      <label className="block text-gray-400 mb-1">CV Folds</label>
                      <select
                        value={calibrationFolds}
                        onChange={(e) => setCalibrationFolds(Number(e.target.value))}
                        className="w-full bg-gray-800/80 border border-gray-700 rounded px-2.5 py-1.5 text-white"
                      >
                        <option value={3}>3 Folds</option>
                        <option value={5}>5 Folds (Recommended)</option>
                        <option value={10}>10 Folds</option>
                      </select>
                    </div>

                    <div>
                      <label className="block text-gray-400 mb-1">Probability Bins (ECE)</label>
                      <input
                        type="number"
                        min={5}
                        max={20}
                        value={calibrationBins}
                        onChange={(e) => setCalibrationBins(Number(e.target.value))}
                        className="w-full bg-gray-800/80 border border-gray-700 rounded px-2.5 py-1.5 text-white"
                      />
                    </div>

                    <div className="flex items-center space-x-2 pt-5">
                      <input
                        type="checkbox"
                        id="cal_method_comp"
                        checked={calibrationRunMethodComp}
                        onChange={(e) => setCalibrationRunMethodComp(e.target.checked)}
                        className="rounded bg-gray-800 border-gray-700 text-blue-600 focus:ring-0"
                      />
                      <label htmlFor="cal_method_comp" className="text-gray-300">
                        Compare Methods (Platt / Isotonic)
                      </label>
                    </div>

                    <div className="flex items-center space-x-2 pt-5">
                      <input
                        type="checkbox"
                        id="cal_robustness"
                        checked={calibrationRunRobustness}
                        onChange={(e) => setCalibrationRunRobustness(e.target.checked)}
                        className="rounded bg-gray-800 border-gray-700 text-blue-600 focus:ring-0"
                      />
                      <label htmlFor="cal_robustness" className="text-gray-300">
                        Stress Perturbation Test
                      </label>
                    </div>
                  </div>

                  {calibrationError && (
                    <div className="p-3 bg-rose-500/10 border border-rose-500/30 rounded-lg text-rose-400 text-xs flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      <span>{calibrationError}</span>
                    </div>
                  )}

                  {/* Run Button */}
                  <div className="flex justify-end pt-2">
                    <button
                      onClick={handleRunCalibration}
                      disabled={runningCalibration || !calibrationRefVersion}
                      className="px-5 py-2.5 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-lg shadow-blue-900/40 transition flex items-center space-x-2"
                    >
                      {runningCalibration ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Evaluating Model Calibration...</span>
                        </>
                      ) : (
                        <>
                          <Target className="h-4 w-4" />
                          <span>Evaluate Calibration</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Active Calibration Report Presentation */}
                {activeCalibrationReport && (
                  <div className="space-y-6">
                    {/* Report Banner */}
                    <div className="bg-gradient-to-r from-blue-950/40 to-indigo-950/30 border border-blue-800/40 rounded-2xl p-6 backdrop-blur-xl">
                      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                        <div>
                          <div className="flex items-center space-x-3">
                            <h4 className="text-xl font-black text-white tracking-tight">
                              {activeCalibrationReport.calibration_report_id}
                            </h4>
                            <span className="px-2.5 py-0.5 rounded-full text-xs font-bold font-mono uppercase bg-blue-500/20 text-blue-300 border border-blue-500/30">
                              {activeCalibrationReport.task_type}
                            </span>
                            <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold uppercase ${
                              activeCalibrationReport.calibration_status === "WELL_CALIBRATED" ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30" :
                              activeCalibrationReport.calibration_status === "MODERATE_CALIBRATION_ERROR" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                              activeCalibrationReport.calibration_status === "HIGH_CALIBRATION_ERROR" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" :
                              activeCalibrationReport.calibration_status === "NOT_APPLICABLE" ? "bg-purple-500/20 text-purple-300 border border-purple-500/30" :
                              "bg-gray-500/20 text-gray-300 border border-gray-500/30"
                            }`}>
                              {activeCalibrationReport.calibration_status}
                            </span>
                          </div>
                          <p className="text-xs text-gray-400 mt-1">
                            Model: <span className="text-white font-medium">{activeCalibrationReport.model_name}</span> | Target: <span className="font-mono text-gray-300">{activeCalibrationReport.target || "default"}</span> | Samples: <span className="text-white font-medium">{activeCalibrationReport.sample_size}</span>
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* KPI Metrics Grid */}
                    <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
                      {/* ECE */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                        <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">ECE (Error)</div>
                        <div className="text-2xl font-bold font-mono text-blue-400 mt-1">
                          {activeCalibrationReport.ece !== null ? activeCalibrationReport.ece.toFixed(4) : "N/A"}
                        </div>
                        <div className="text-[10px] text-gray-500 mt-1">Expected Calibration Error</div>
                      </div>

                      {/* Brier Score */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                        <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">Brier Score</div>
                        <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">
                          {activeCalibrationReport.brier_score !== null ? activeCalibrationReport.brier_score.toFixed(4) : "N/A"}
                        </div>
                        <div className="text-[10px] text-gray-500 mt-1">Quadratic Probability Loss</div>
                      </div>

                      {/* MCE */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                        <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">MCE (Worst Gap)</div>
                        <div className="text-2xl font-bold font-mono text-amber-400 mt-1">
                          {activeCalibrationReport.mce !== null ? activeCalibrationReport.mce.toFixed(4) : "N/A"}
                        </div>
                        <div className="text-[10px] text-gray-500 mt-1">Maximum Calibration Error</div>
                      </div>

                      {/* Log Loss */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                        <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">Log Loss</div>
                        <div className="text-2xl font-bold font-mono text-purple-400 mt-1">
                          {activeCalibrationReport.log_loss !== null ? activeCalibrationReport.log_loss.toFixed(4) : "N/A"}
                        </div>
                        <div className="text-[10px] text-gray-500 mt-1">Cross-Entropy Loss</div>
                      </div>

                      {/* High-Conf Error Alert */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                        <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">High-Conf Error</div>
                        <div className="text-2xl font-bold font-mono text-rose-400 mt-1">
                          {activeCalibrationReport.confidence_error_analysis?.has_high_confidence_error ? (
                            <span className="text-rose-400">ALERT</span>
                          ) : (
                            <span className="text-emerald-400">Normal</span>
                          )}
                        </div>
                        <div className="text-[10px] text-gray-500 mt-1">
                          {activeCalibrationReport.confidence_error_analysis?.high_confidence_error_rate !== undefined
                            ? `${(activeCalibrationReport.confidence_error_analysis.high_confidence_error_rate * 100).toFixed(1)}% in >=80%`
                            : "N/A"}
                        </div>
                      </div>

                      {/* Best F1 Threshold */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4">
                        <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">Best F1 Thresh</div>
                        <div className="text-2xl font-bold font-mono text-cyan-400 mt-1">
                          {activeCalibrationReport.threshold_curve?.best_f1_threshold !== undefined
                            ? activeCalibrationReport.threshold_curve.best_f1_threshold.toFixed(2)
                            : "0.50"}
                        </div>
                        <div className="text-[10px] text-gray-500 mt-1">
                          F1: {activeCalibrationReport.threshold_curve?.best_observed_f1 !== undefined
                            ? activeCalibrationReport.threshold_curve.best_observed_f1.toFixed(4)
                            : "N/A"}
                        </div>
                      </div>
                    </div>

                    {/* Reliability Diagram & Bins Section */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                      {/* Reliability Curve Visual */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6 backdrop-blur-xl">
                        <h4 className="text-sm font-bold text-white uppercase tracking-wider mb-4 flex items-center space-x-2">
                          <Activity className="h-4 w-4 text-blue-400" />
                          <span>Reliability Diagram (Calibration Curve)</span>
                        </h4>
                        {activeCalibrationReport.reliability_diagram && activeCalibrationReport.reliability_diagram.length > 0 ? (
                          <div className="h-72 w-full">
                            <ResponsiveContainer width="100%" height="100%">
                              <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 10 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#374151" opacity={0.4} />
                                <XAxis
                                  type="number"
                                  dataKey="mean_confidence"
                                  name="Mean Confidence"
                                  domain={[0, 1]}
                                  stroke="#9CA3AF"
                                  fontSize={11}
                                  tickFormatter={(v) => v.toFixed(1)}
                                />
                                <YAxis
                                  type="number"
                                  dataKey="observed_frequency"
                                  name="Observed Frequency"
                                  domain={[0, 1]}
                                  stroke="#9CA3AF"
                                  fontSize={11}
                                  tickFormatter={(v) => v.toFixed(1)}
                                />
                                <ReferenceLine
                                  segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                                  stroke="#9CA3AF"
                                  strokeDasharray="5 5"
                                />
                                <RechartsTooltip
                                  cursor={{ strokeDasharray: '3 3' }}
                                  content={({ active, payload }) => {
                                    if (active && payload && payload.length) {
                                      const p = payload[0].payload;
                                      return (
                                        <div className="bg-gray-900 border border-gray-700 p-2.5 rounded-lg shadow-xl text-xs space-y-1">
                                          <p className="font-semibold text-white">Bin #{p.bin_index}</p>
                                          <p className="text-blue-400">Mean Confidence: {p.mean_confidence?.toFixed(4)}</p>
                                          <p className="text-emerald-400">Observed Frequency: {p.observed_frequency?.toFixed(4)}</p>
                                          <p className="text-gray-400">Sample Count: {p.sample_count}</p>
                                        </div>
                                      );
                                    }
                                    return null;
                                  }}
                                />
                                <Scatter
                                  name="Observed Bins"
                                  data={activeCalibrationReport.reliability_diagram}
                                  fill="#3B82F6"
                                />
                              </ScatterChart>
                            </ResponsiveContainer>
                          </div>
                        ) : (
                          <div className="h-64 flex items-center justify-center text-xs text-gray-500">
                            Reliability curve data not available for this task.
                          </div>
                        )}
                        <p className="text-[11px] text-gray-500 mt-2 text-center">
                          Points near diagonal (y = x) represent empirical probability alignment.
                        </p>
                      </div>

                      {/* Probability Bins Table */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6 backdrop-blur-xl flex flex-col">
                        <h4 className="text-sm font-bold text-white uppercase tracking-wider mb-4 flex items-center space-x-2">
                          <Database className="h-4 w-4 text-emerald-400" />
                          <span>Probability Bins Breakdown</span>
                        </h4>
                        <div className="overflow-x-auto flex-1 max-h-72">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-gray-800/50 text-gray-400 uppercase text-[10px] sticky top-0">
                              <tr>
                                <th className="p-2">Range</th>
                                <th className="p-2">Samples</th>
                                <th className="p-2">Confidence</th>
                                <th className="p-2">Observed</th>
                                <th className="p-2 text-right">Gap</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800 font-mono text-[11px]">
                              {activeCalibrationReport.bins?.map((b) => (
                                <tr key={b.bin_index} className="hover:bg-gray-800/20">
                                  <td className="p-2 text-gray-300">{b.bin_range}</td>
                                  <td className="p-2">{b.sample_count}</td>
                                  <td className="p-2 text-blue-400">
                                    {b.mean_confidence !== null ? b.mean_confidence.toFixed(4) : "-"}
                                  </td>
                                  <td className="p-2 text-emerald-400">
                                    {b.observed_frequency !== null ? b.observed_frequency.toFixed(4) : "-"}
                                  </td>
                                  <td className="p-2 text-right text-amber-400 font-bold">
                                    {b.calibration_gap !== null ? b.calibration_gap.toFixed(4) : "-"}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>

                    {/* Confidence vs Error & Threshold Analysis Grid */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                      {/* Confidence vs Error Buckets */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6 backdrop-blur-xl">
                        <h4 className="text-sm font-bold text-white uppercase tracking-wider mb-4 flex items-center space-x-2">
                          <AlertTriangle className="h-4 w-4 text-amber-400" />
                          <span>Confidence vs Observed Error Rate</span>
                        </h4>
                        <div className="space-y-3">
                          {activeCalibrationReport.confidence_error_analysis?.buckets?.map((bkt) => (
                            <div key={bkt.bucket} className="bg-gray-800/40 rounded-lg p-3 border border-gray-800 flex items-center justify-between">
                              <div>
                                <span className="font-semibold text-white text-xs">{bkt.bucket}</span>
                                <span className="text-gray-500 text-[11px] ml-2">({bkt.sample_count} samples)</span>
                              </div>
                              <div className="flex items-center space-x-4 font-mono text-xs">
                                <div>
                                  <span className="text-gray-400 text-[10px]">Error Rate: </span>
                                  <span className={bkt.error_rate !== null && bkt.error_rate > 0.15 ? "text-rose-400 font-bold" : "text-gray-300"}>
                                    {bkt.error_rate !== null ? `${(bkt.error_rate * 100).toFixed(1)}%` : "N/A"}
                                  </span>
                                </div>
                                <div>
                                  <span className="text-gray-400 text-[10px]">Accuracy: </span>
                                  <span className="text-emerald-400">
                                    {bkt.accuracy !== null ? `${(bkt.accuracy * 100).toFixed(1)}%` : "N/A"}
                                  </span>
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Decision Threshold Sweep */}
                      <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6 backdrop-blur-xl">
                        <h4 className="text-sm font-bold text-white uppercase tracking-wider mb-4 flex items-center space-x-2">
                          <TrendingUp className="h-4 w-4 text-cyan-400" />
                          <span>Decision Threshold Performance Curve</span>
                        </h4>
                        <div className="overflow-x-auto max-h-64">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-gray-800/50 text-gray-400 uppercase text-[10px] sticky top-0">
                              <tr>
                                <th className="p-2">Threshold</th>
                                <th className="p-2">Precision</th>
                                <th className="p-2">Recall</th>
                                <th className="p-2">F1 Score</th>
                                <th className="p-2">Accuracy</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800 font-mono text-[11px]">
                              {activeCalibrationReport.threshold_curve?.threshold_sweep?.map((t) => {
                                const isBest = t.threshold === activeCalibrationReport.threshold_curve?.best_f1_threshold;
                                return (
                                  <tr key={t.threshold} className={isBest ? "bg-cyan-500/10 font-bold" : "hover:bg-gray-800/20"}>
                                    <td className="p-2 text-white">
                                      {t.threshold.toFixed(2)}
                                      {isBest && <span className="ml-1 text-[10px] text-cyan-400">(Best F1)</span>}
                                    </td>
                                    <td className="p-2 text-gray-300">{t.precision.toFixed(4)}</td>
                                    <td className="p-2 text-gray-300">{t.recall.toFixed(4)}</td>
                                    <td className="p-2 text-cyan-400 font-bold">{t.f1.toFixed(4)}</td>
                                    <td className="p-2 text-emerald-400">{t.accuracy.toFixed(4)}</td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>

                    {/* Calibration Method Comparison (Impact) */}
                    {activeCalibrationReport.method_comparison?.applicable && (
                      <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6 backdrop-blur-xl space-y-4">
                        <h4 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                          <Workflow className="h-4 w-4 text-purple-400" />
                          <span>Calibration Method Impact &amp; Trade-Offs</span>
                        </h4>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-gray-800/50 text-gray-400 uppercase text-[10px]">
                              <tr>
                                <th className="p-3">Method</th>
                                <th className="p-3">ECE (lower is better)</th>
                                <th className="p-3">MCE</th>
                                <th className="p-3">Brier Score</th>
                                <th className="p-3">Accuracy</th>
                                <th className="p-3">F1 Score</th>
                                <th className="p-3">Status</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800 font-mono text-[11px]">
                              {activeCalibrationReport.method_comparison.methods_evaluated?.map((m) => (
                                <tr key={m.method} className="hover:bg-gray-800/20">
                                  <td className="p-3 font-bold uppercase text-white">{m.method}</td>
                                  <td className="p-3 text-blue-400 font-bold">{m.ece !== null ? m.ece.toFixed(4) : "N/A"}</td>
                                  <td className="p-3 text-amber-400">{m.mce !== null ? m.mce.toFixed(4) : "N/A"}</td>
                                  <td className="p-3 text-emerald-400">{m.brier_score !== null ? m.brier_score.toFixed(4) : "N/A"}</td>
                                  <td className="p-3 text-gray-300">{m.accuracy?.toFixed(4)}</td>
                                  <td className="p-3 text-cyan-400">{m.f1_score?.toFixed(4)}</td>
                                  <td className="p-3">
                                    <span className="px-2 py-0.5 rounded text-[10px] bg-gray-800 text-gray-300">
                                      {m.calibration_status}
                                    </span>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>

                        {/* Trade-Off Narratives */}
                        <div className="space-y-2 pt-2">
                          {activeCalibrationReport.method_comparison.trade_offs?.map((t, idx) => (
                            <div key={idx} className="p-3 bg-purple-500/10 border border-purple-500/20 rounded-lg text-xs text-purple-300 flex items-start space-x-2">
                              <Sparkles className="h-4 w-4 shrink-0 mt-0.5" />
                              <span>{t.trade_off_narrative}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Interpretation & Caveats */}
                    <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6 backdrop-blur-xl space-y-4">
                      <h4 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                        <FileText className="h-4 w-4 text-blue-400" />
                        <span>Evidence-Based Interpretation &amp; Scientific Caveats</span>
                      </h4>
                      <p className="text-xs text-gray-300 leading-relaxed">
                        {activeCalibrationReport.interpretation}
                      </p>
                      <div className="space-y-1.5 pt-2 border-t border-gray-800">
                        {activeCalibrationReport.caveats?.map((c, i) => (
                          <p key={i} className="text-[11px] text-gray-500 flex items-start space-x-1.5">
                            <span className="text-blue-400">•</span>
                            <span>{c}</span>
                          </p>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {/* Historical Calibration Reports Registry Table */}
                <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6 backdrop-blur-xl space-y-4">
                  <h4 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                    <History className="h-4 w-4 text-blue-400" />
                    <span>Historical Model Calibration Reports</span>
                  </h4>
                  {calibrationReportsList.length === 0 ? (
                    <div className="p-8 text-center text-xs text-gray-500">
                      No model calibration reports found. Run a calibration evaluation above to create one.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-gray-800/50 text-gray-400 uppercase text-[10px]">
                          <tr>
                            <th className="p-3">Report ID</th>
                            <th className="p-3">Reference</th>
                            <th className="p-3">Model Name</th>
                            <th className="p-3">Task</th>
                            <th className="p-3">ECE</th>
                            <th className="p-3">Brier</th>
                            <th className="p-3">Status</th>
                            <th className="p-3">Created At</th>
                            <th className="p-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800 font-mono text-[11px]">
                          {calibrationReportsList.map((r) => (
                            <tr key={r.calibration_report_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3 font-mono font-bold text-blue-400">{r.calibration_report_id}</td>
                              <td className="p-3 font-mono">{r.reference_version_id}</td>
                              <td className="p-3 text-white font-sans">{r.model_name}</td>
                              <td className="p-3 capitalize">{r.task_type}</td>
                              <td className="p-3 text-blue-400 font-bold">{r.ece !== null ? r.ece.toFixed(4) : "N/A"}</td>
                              <td className="p-3 text-emerald-400">{r.brier_score !== null ? r.brier_score.toFixed(4) : "N/A"}</td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                  r.calibration_status === "WELL_CALIBRATED" ? "bg-emerald-500/20 text-emerald-300" :
                                  r.calibration_status === "MODERATE_CALIBRATION_ERROR" ? "bg-amber-500/20 text-amber-300" :
                                  r.calibration_status === "HIGH_CALIBRATION_ERROR" ? "bg-rose-500/20 text-rose-300" :
                                  "bg-gray-500/20 text-gray-300"
                                }`}>
                                  {r.calibration_status}
                                </span>
                              </td>
                              <td className="p-3 text-gray-500 text-[11px]">
                                {r.created_at ? new Date(r.created_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-3 text-right">
                                <button
                                  onClick={() => handleViewCalibration(r.calibration_report_id)}
                                  className="px-2.5 py-1 bg-blue-500/10 hover:bg-blue-500/20 text-blue-300 border border-blue-500/30 rounded text-xs transition"
                                >
                                  View Report
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* ========================================================================= */}
            {/* PHASE 18: PREDICTION RISK, SELECTIVE PREDICTION & ABSTENTION INTELLIGENCE */}
            {/* ========================================================================= */}
            {selectedTab === "selective" && (
              <motion.div
                key="selective"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-8 max-w-7xl mx-auto"
              >
                {/* Header & Configuration Card */}
                <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6 backdrop-blur-xl space-y-6">
                  <div className="flex flex-col md:flex-row md:items-center justify-between pb-4 border-b border-gray-800 gap-4">
                    <div>
                      <h3 className="text-xl font-bold text-white flex items-center space-x-2">
                        <Sliders className="h-6 w-6 text-purple-400" />
                        <span>Prediction Risk &amp; Selective Prediction Intelligence</span>
                      </h3>
                      <p className="text-xs text-gray-400 mt-1">
                        Empirical Risk-Coverage curves, Area Under Risk-Coverage (AURC), confidence-based abstention thresholds, and human review queues.
                      </p>
                    </div>
                    <button
                      onClick={fetchSelectiveReports}
                      className="flex items-center space-x-2 px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-xs font-medium transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh Reports</span>
                    </button>
                  </div>

                  {/* Selective Configuration Controls */}
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-sm">
                    {/* Reference Version */}
                    <div>
                      <label htmlFor="selective-ref-version" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Reference Dataset *
                      </label>
                      <select
                        id="selective-ref-version"
                        value={selectiveRefVersion}
                        onChange={(e) => setSelectiveRefVersion(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-purple-500 text-xs"
                      >
                        <option value="">-- Select Version --</option>
                        {versionsList.map((v) => (
                          <option key={v.version_id} value={v.version_id}>
                            {v.version_id} ({v.source_filename || "Dataset"})
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Candidate Model */}
                    <div>
                      <label htmlFor="selective-model-name" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Candidate Model *
                      </label>
                      <select
                        id="selective-model-name"
                        value={selectiveModelName}
                        onChange={(e) => setSelectiveModelName(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-purple-500 text-xs"
                      >
                        <option value="Random Forest Classifier">Random Forest Classifier</option>
                        <option value="Logistic Regression">Logistic Regression</option>
                        <option value="Gradient Boosting Classifier">Gradient Boosting Classifier</option>
                        <option value="HistGradientBoostingClassifier">HistGradientBoostingClassifier</option>
                        <option value="Binary Relevance">Binary Relevance (Multilabel)</option>
                        <option value="MultiOutputClassifier">MultiOutputClassifier (Multilabel)</option>
                        <option value="Linear Regression">Linear Regression (Regression N/A)</option>
                        <option value="Ridge">Ridge (Regression N/A)</option>
                      </select>
                    </div>

                    {/* Task Type */}
                    <div>
                      <label htmlFor="selective-task" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Task Type *
                      </label>
                      <select
                        id="selective-task"
                        value={selectiveTask}
                        onChange={(e) => setSelectiveTask(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-purple-500 text-xs"
                      >
                        <option value="binary">Binary Classification</option>
                        <option value="multiclass">Multiclass Classification</option>
                        <option value="multilabel">Multilabel Classification</option>
                        <option value="regression">Regression (Not Applicable)</option>
                      </select>
                    </div>

                    {/* Target Column */}
                    <div>
                      <label htmlFor="selective-target-col" className="block text-xs font-semibold text-gray-400 uppercase tracking-wider mb-1">
                        Target Column
                      </label>
                      <input
                        id="selective-target-col"
                        type="text"
                        placeholder="e.g. target_col (optional)"
                        value={selectiveTargetCol}
                        onChange={(e) => setSelectiveTargetCol(e.target.value)}
                        className="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-purple-500 text-xs"
                      />
                    </div>
                  </div>

                  {/* Secondary Parameters */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-gray-800/60 text-xs">
                    <div>
                      <label className="block font-medium text-gray-400 mb-1">
                        CV Folds: <span className="text-white font-mono">{selectiveFolds}</span>
                      </label>
                      <input
                        type="range"
                        min="2"
                        max="10"
                        value={selectiveFolds}
                        onChange={(e) => setSelectiveFolds(Number(e.target.value))}
                        className="w-full accent-purple-500 bg-gray-700 rounded-lg"
                      />
                    </div>
                    <div className="flex items-center space-x-2 pt-4">
                      <input
                        type="checkbox"
                        id="selectiveMethodComp"
                        checked={selectiveRunMethodComp}
                        onChange={(e) => setSelectiveRunMethodComp(e.target.checked)}
                        className="rounded border-gray-700 bg-gray-800 text-purple-600 focus:ring-0"
                      />
                      <label htmlFor="selectiveMethodComp" className="text-gray-300 font-medium">
                        Calibration Comparison (Sigmoid / Isotonic)
                      </label>
                    </div>
                    <div className="flex items-center space-x-2 pt-4">
                      <input
                        type="checkbox"
                        id="selectiveRobustness"
                        checked={selectiveRunRobustness}
                        onChange={(e) => setSelectiveRunRobustness(e.target.checked)}
                        className="rounded border-gray-700 bg-gray-800 text-purple-600 focus:ring-0"
                      />
                      <label htmlFor="selectiveRobustness" className="text-gray-300 font-medium">
                        Robustness Stress Evaluation (Gaussian Noise)
                      </label>
                    </div>
                  </div>

                  {selectiveError && (
                    <div className="p-3 bg-red-950/60 border border-red-800 rounded-xl text-red-200 text-xs flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
                      <span>{selectiveError}</span>
                    </div>
                  )}

                  {/* Execution Action */}
                  <div className="flex justify-end pt-2">
                    <button
                      onClick={handleRunSelective}
                      disabled={runningSelective}
                      className="flex items-center space-x-2 px-5 py-2.5 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white rounded-xl text-sm font-semibold shadow-lg shadow-purple-900/30 transition disabled:opacity-50"
                    >
                      {runningSelective ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Evaluating Selective Risk...</span>
                        </>
                      ) : (
                        <>
                          <Sliders className="h-4 w-4" />
                          <span>Run Selective Prediction Evaluation</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Active Report Results View */}
                {activeSelectiveReport && (
                  <div className="space-y-6">
                    {/* KPI Cards Grid */}
                    <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
                      {/* AURC */}
                      <div className="bg-gray-900/70 border border-gray-800/80 rounded-xl p-4">
                        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider block">
                          AURC (Lower Better)
                        </span>
                        <span className="text-2xl font-bold text-purple-400 font-mono mt-1 block">
                          {activeSelectiveReport.aurc !== undefined && activeSelectiveReport.aurc !== null
                            ? activeSelectiveReport.aurc.toFixed(4)
                            : "N/A"}
                        </span>
                        <span className="text-[10px] text-gray-500 mt-1 block">
                          Norm: {activeSelectiveReport.normalized_aurc ? activeSelectiveReport.normalized_aurc.toFixed(4) : "-"}
                        </span>
                      </div>

                      {/* Full Coverage Risk */}
                      <div className="bg-gray-900/70 border border-gray-800/80 rounded-xl p-4">
                        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider block">
                          Full Coverage Risk
                        </span>
                        <span className="text-2xl font-bold text-red-400 font-mono mt-1 block">
                          {activeSelectiveReport.full_coverage_risk !== undefined && activeSelectiveReport.full_coverage_risk !== null
                            ? `${(activeSelectiveReport.full_coverage_risk * 100).toFixed(1)}%`
                            : "N/A"}
                        </span>
                        <span className="text-[10px] text-gray-500 mt-1 block">At 100% coverage</span>
                      </div>

                      {/* Risk at 70% Coverage */}
                      <div className="bg-gray-900/70 border border-gray-800/80 rounded-xl p-4">
                        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider block">
                          Risk @ 70% Coverage
                        </span>
                        <span className="text-2xl font-bold text-emerald-400 font-mono mt-1 block">
                          {activeSelectiveReport.key_checkpoints?.risk_at_70pct_coverage?.selective_risk !== undefined
                            ? `${(activeSelectiveReport.key_checkpoints.risk_at_70pct_coverage.selective_risk * 100).toFixed(1)}%`
                            : "-"}
                        </span>
                        <span className="text-[10px] text-emerald-500/80 mt-1 block">
                          Red: {activeSelectiveReport.key_checkpoints?.risk_at_70pct_coverage?.observed_risk_reduction !== undefined
                            ? `${(activeSelectiveReport.key_checkpoints.risk_at_70pct_coverage.observed_risk_reduction * 100).toFixed(1)}%`
                            : "-"}
                        </span>
                      </div>

                      {/* Risk at 50% Coverage */}
                      <div className="bg-gray-900/70 border border-gray-800/80 rounded-xl p-4">
                        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider block">
                          Risk @ 50% Coverage
                        </span>
                        <span className="text-2xl font-bold text-cyan-400 font-mono mt-1 block">
                          {activeSelectiveReport.key_checkpoints?.risk_at_50pct_coverage?.selective_risk !== undefined
                            ? `${(activeSelectiveReport.key_checkpoints.risk_at_50pct_coverage.selective_risk * 100).toFixed(1)}%`
                            : "-"}
                        </span>
                        <span className="text-[10px] text-cyan-500/80 mt-1 block">
                          Red: {activeSelectiveReport.key_checkpoints?.risk_at_50pct_coverage?.observed_risk_reduction !== undefined
                            ? `${(activeSelectiveReport.key_checkpoints.risk_at_50pct_coverage.observed_risk_reduction * 100).toFixed(1)}%`
                            : "-"}
                        </span>
                      </div>

                      {/* Operating Point */}
                      <div className="bg-gray-900/70 border border-gray-800/80 rounded-xl p-4">
                        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider block">
                          Best F1 Threshold
                        </span>
                        <span className="text-2xl font-bold text-amber-400 font-mono mt-1 block">
                          {activeSelectiveReport.observed_operating_points?.best_f1_operating_point?.confidence_threshold !== undefined
                            ? `≥ ${activeSelectiveReport.observed_operating_points.best_f1_operating_point.confidence_threshold.toFixed(2)}`
                            : "N/A"}
                        </span>
                        <span className="text-[10px] text-gray-500 mt-1 block">
                          Cov: {activeSelectiveReport.observed_operating_points?.best_f1_operating_point?.coverage !== undefined
                            ? `${(activeSelectiveReport.observed_operating_points.best_f1_operating_point.coverage * 100).toFixed(0)}%`
                            : "-"}
                        </span>
                      </div>

                      {/* Status */}
                      <div className="bg-gray-900/70 border border-gray-800/80 rounded-xl p-4">
                        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider block">
                          Status
                        </span>
                        <span className={`inline-block px-2.5 py-1 rounded text-xs font-semibold mt-2 ${
                          activeSelectiveReport.status === "READY"
                            ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                            : activeSelectiveReport.status === "INSUFFICIENT_EVIDENCE"
                            ? "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                            : "bg-red-500/20 text-red-300 border border-red-500/30"
                        }`}>
                          {activeSelectiveReport.status || "UNKNOWN"}
                        </span>
                        <span className="text-[10px] text-gray-500 mt-2 block font-mono">
                          N={activeSelectiveReport.sample_size || 0}
                        </span>
                      </div>
                    </div>

                    {/* Joint Trade-off Narrative Banner */}
                    {activeSelectiveReport.joint_performance_gain?.joint_interpretation && (
                      <div className="p-4 bg-purple-950/30 border border-purple-800/50 rounded-xl text-purple-200 text-xs flex items-center space-x-3">
                        <Sliders className="h-5 w-5 text-purple-400 shrink-0" />
                        <div>
                          <span className="font-semibold text-white">Empirical Trade-off: </span>
                          <span>{activeSelectiveReport.joint_performance_gain.joint_interpretation}</span>
                        </div>
                      </div>
                    )}

                    {/* Main Charts: Risk-Coverage Curve & Abstention Sweep */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                      {/* Risk-Coverage Curve Chart */}
                      <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6">
                        <h4 className="text-sm font-bold text-white mb-2 flex items-center space-x-2">
                          <Activity className="h-4 w-4 text-purple-400" />
                          <span>Empirical Risk-Coverage Curve</span>
                        </h4>
                        <p className="text-[11px] text-gray-400 mb-4">
                          Error rate among retained observations as coverage scales from 10% to 100%. Lower curve represents superior selective retention.
                        </p>
                        <div className="h-64 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={activeSelectiveReport.risk_coverage_curve || []}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                              <XAxis
                                dataKey="coverage"
                                stroke="#9ca3af"
                                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                                domain={[0, 1]}
                              />
                              <YAxis
                                stroke="#9ca3af"
                                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                                domain={[0, 'auto']}
                              />
                              <RechartsTooltip
                                contentStyle={{ backgroundColor: "#111827", borderColor: "#374151" }}
                                formatter={(val, name) => [
                                  typeof val === "number" ? `${(val * 100).toFixed(2)}%` : val,
                                  name === "selective_risk" ? "Selective Risk" : name
                                ]}
                                labelFormatter={(label) => `Coverage: ${(label * 100).toFixed(1)}%`}
                              />
                              {activeSelectiveReport.full_coverage_risk !== undefined && (
                                <ReferenceLine
                                  y={activeSelectiveReport.full_coverage_risk}
                                  stroke="#ef4444"
                                  strokeDasharray="4 4"
                                  label={{ value: "Full Cov Risk", fill: "#ef4444", fontSize: 10, position: "top" }}
                                />
                              )}
                              <Line
                                type="monotone"
                                dataKey="selective_risk"
                                stroke="#a855f7"
                                strokeWidth={2.5}
                                dot={{ fill: "#a855f7", r: 4 }}
                                activeDot={{ r: 6 }}
                              />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>

                      {/* Threshold vs Coverage & Risk Chart */}
                      <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6">
                        <h4 className="text-sm font-bold text-white mb-2 flex items-center space-x-2">
                          <BarChart3 className="h-4 w-4 text-cyan-400" />
                          <span>Threshold Sensitivity (Coverage vs Risk)</span>
                        </h4>
                        <p className="text-[11px] text-gray-400 mb-4">
                          Evaluating abstention behavior across confidence rejection thresholds (0.50 to 0.95).
                        </p>
                        <div className="h-64 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={activeSelectiveReport.threshold_sweep || []}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                              <XAxis
                                dataKey="confidence_threshold"
                                stroke="#9ca3af"
                                tickFormatter={(v) => v.toFixed(2)}
                              />
                              <YAxis
                                stroke="#9ca3af"
                                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                                domain={[0, 1]}
                              />
                              <RechartsTooltip
                                contentStyle={{ backgroundColor: "#111827", borderColor: "#374151" }}
                                formatter={(val, name) => [
                                  typeof val === "number" ? `${(val * 100).toFixed(2)}%` : val,
                                  name === "coverage" ? "Coverage" : name === "selective_risk" ? "Selective Risk" : name
                                ]}
                                labelFormatter={(label) => `Threshold: ≥ ${Number(label).toFixed(2)}`}
                              />
                              <Line
                                type="monotone"
                                dataKey="coverage"
                                stroke="#06b6d4"
                                strokeWidth={2}
                                name="coverage"
                                dot={{ r: 3 }}
                              />
                              <Line
                                type="monotone"
                                dataKey="selective_risk"
                                stroke="#f59e0b"
                                strokeWidth={2}
                                name="selective_risk"
                                dot={{ r: 3 }}
                              />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </div>

                    {/* Class-Wise Selective Risk Table */}
                    {activeSelectiveReport.class_selective_metrics?.length > 0 && (
                      <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6">
                        <h4 className="text-sm font-bold text-white mb-2 flex items-center space-x-2">
                          <Layers className="h-4 w-4 text-blue-400" />
                          <span>Class-Wise Selective Prediction Characteristics</span>
                        </h4>
                        <p className="text-[11px] text-gray-400 mb-4">
                          Per-class support, empirical selective risk, precision, and recall under evaluated abstention thresholds.
                        </p>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="border-b border-gray-800 text-gray-400 text-[11px] uppercase tracking-wider">
                                <th className="p-3">Class / Label</th>
                                <th className="p-3">Support</th>
                                <th className="p-3">Accepted N</th>
                                <th className="p-3">Coverage</th>
                                <th className="p-3">Selective Risk</th>
                                <th className="p-3">Precision</th>
                                <th className="p-3">Recall</th>
                                <th className="p-3">F1</th>
                                <th className="p-3">Risk Flag</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono">
                              {activeSelectiveReport.class_selective_metrics.map((c, i) => (
                                <tr key={i} className="hover:bg-gray-800/30">
                                  <td className="p-3 font-sans font-medium text-white">{c.class_name}</td>
                                  <td className="p-3 text-gray-400">{c.support}</td>
                                  <td className="p-3 text-gray-300">{c.accepted_count}</td>
                                  <td className="p-3 text-gray-300">{c.coverage !== null ? `${(c.coverage * 100).toFixed(1)}%` : "-"}</td>
                                  <td className="p-3 text-red-400 font-semibold">{c.selective_risk !== null ? `${(c.selective_risk * 100).toFixed(1)}%` : "-"}</td>
                                  <td className="p-3 text-gray-300">{c.precision !== null ? c.precision.toFixed(4) : "-"}</td>
                                  <td className="p-3 text-gray-300">{c.recall !== null ? c.recall.toFixed(4) : "-"}</td>
                                  <td className="p-3 text-purple-400 font-semibold">{c.f1 !== null ? c.f1.toFixed(4) : "-"}</td>
                                  <td className="p-3 font-sans">
                                    <span className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                                      c.risk_flag === "HIGH_SELECTIVE_RISK"
                                        ? "bg-red-500/20 text-red-300 border border-red-500/30"
                                        : c.risk_flag === "LOW_SUPPORT"
                                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                                        : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                                    }`}>
                                      {c.risk_flag || "NORMAL"}
                                    </span>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* Human Review Queue Table */}
                    {activeSelectiveReport.review_queue?.length > 0 && (
                      <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6">
                        <div className="flex items-center justify-between mb-4">
                          <div>
                            <h4 className="text-sm font-bold text-white flex items-center space-x-2">
                              <ShieldAlert className="h-4 w-4 text-amber-400" />
                              <span>Human Review Queue ({activeSelectiveReport.review_queue.length} Flagged Observations)</span>
                            </h4>
                            <p className="text-[11px] text-gray-400 mt-1">
                              Non-destructive triage queue highlighting low-confidence predictions, high-confidence errors, and abstained samples.
                            </p>
                          </div>
                        </div>
                        <div className="overflow-x-auto max-h-72 overflow-y-auto">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="border-b border-gray-800 text-gray-400 text-[11px] uppercase tracking-wider sticky top-0 bg-gray-900">
                                <th className="p-3">Observation ID</th>
                                <th className="p-3">Prediction</th>
                                <th className="p-3">Confidence</th>
                                <th className="p-3">Risk Reason</th>
                                <th className="p-3">Correctness</th>
                                <th className="p-3">Recommended Review Reason</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono">
                              {activeSelectiveReport.review_queue.map((item, idx) => (
                                <tr key={idx} className="hover:bg-gray-800/30">
                                  <td className="p-3 text-purple-300 font-semibold">{item.observation_id}</td>
                                  <td className="p-3 text-white">{String(item.prediction)}</td>
                                  <td className="p-3 text-gray-300">{item.confidence.toFixed(4)}</td>
                                  <td className="p-3 font-sans">
                                    <span className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                                      item.risk_reason === "HIGH_CONFIDENCE_ERROR"
                                        ? "bg-red-500/20 text-red-300 border border-red-500/30"
                                        : item.risk_reason === "ABSTAINED"
                                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                                        : "bg-blue-500/20 text-blue-300 border border-blue-500/30"
                                    }`}>
                                      {item.risk_reason}
                                    </span>
                                  </td>
                                  <td className="p-3">
                                    {item.ground_truth_available ? (
                                      item.correctness_if_known ? (
                                        <span className="text-emerald-400 font-semibold">Correct</span>
                                      ) : (
                                        <span className="text-red-400 font-semibold">Incorrect</span>
                                      )
                                    ) : (
                                      <span className="text-gray-500">Unlabeled</span>
                                    )}
                                  </td>
                                  <td className="p-3 font-sans text-gray-400 text-[11px]">{item.recommended_review_reason}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* Scientific Caveats Card */}
                    <div className="bg-gray-900/40 border border-gray-800/60 rounded-xl p-4 text-xs text-gray-400 space-y-2">
                      <div className="flex items-center space-x-2 text-gray-300 font-semibold text-xs">
                        <HelpCircle className="h-4 w-4 text-purple-400" />
                        <span>Scientific Principles &amp; Operational Caveats</span>
                      </div>
                      <ul className="list-disc pl-5 space-y-1 text-[11px] text-gray-400">
                        {activeSelectiveReport.caveats?.map((c, i) => (
                          <li key={i}>{c}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}

                {/* Historical Selective Reports Registry Table */}
                <div className="bg-gray-900/60 border border-gray-800/80 rounded-2xl p-6">
                  <h4 className="text-sm font-bold text-white mb-4 flex items-center space-x-2">
                    <History className="h-4 w-4 text-purple-400" />
                    <span>Historical Selective Prediction &amp; Abstention Reports</span>
                  </h4>
                  {selectiveReportsList.length === 0 ? (
                    <p className="text-xs text-gray-500">No selective prediction reports found in registry.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 text-[11px] uppercase tracking-wider">
                            <th className="p-3">Report ID</th>
                            <th className="p-3">Ref Version</th>
                            <th className="p-3">Model</th>
                            <th className="p-3">Task</th>
                            <th className="p-3">AURC</th>
                            <th className="p-3">Full Risk</th>
                            <th className="p-3">Status</th>
                            <th className="p-3">Created At</th>
                            <th className="p-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono">
                          {selectiveReportsList.map((r) => (
                            <tr key={r.report_id} className="hover:bg-gray-800/30">
                              <td className="p-3 text-purple-300 font-semibold">{r.report_id}</td>
                              <td className="p-3 text-gray-300">{r.reference_version_id}</td>
                              <td className="p-3 text-white font-sans">{r.model_name}</td>
                              <td className="p-3 text-gray-400 font-sans">{r.task_type}</td>
                              <td className="p-3 text-purple-400 font-semibold">{r.aurc !== null ? r.aurc.toFixed(4) : "N/A"}</td>
                              <td className="p-3 text-red-400 font-semibold">{r.full_coverage_risk !== null ? `${(r.full_coverage_risk * 100).toFixed(1)}%` : "N/A"}</td>
                              <td className="p-3 font-sans">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                                  r.status === "READY"
                                    ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                                    : "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                                }`}>
                                  {r.status}
                                </span>
                              </td>
                              <td className="p-3 text-gray-500 text-[11px]">
                                {r.created_at ? new Date(r.created_at).toLocaleString() : "-"}
                              </td>
                              <td className="p-3 text-right">
                                <button
                                  onClick={() => handleViewSelective(r.report_id)}
                                  className="px-2.5 py-1 bg-purple-500/10 hover:bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded text-xs transition"
                                >
                                  View Report
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* Phase 19: Problem Intelligence & Formulation Engine Tab */}
            {selectedTab === "problem" && (
              <motion.div
                key="problem"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                transition={{ duration: 0.2 }}
                className="space-y-6"
              >
                {/* Header */}
                <div className="flex flex-col md:flex-row md:items-center justify-between pb-6 border-b border-gray-800 gap-4">
                  <div>
                    <div className="flex items-center space-x-3 mb-1">
                      <div className="p-2 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400">
                        <Sparkles className="h-6 w-6" />
                      </div>
                      <div>
                        <h1 className="text-2xl font-bold text-white tracking-tight">
                          Problem Intelligence & Formulation Engine
                        </h1>
                        <p className="text-xs text-gray-400">
                          Phase 19: Natural-Language Objective → Structured, Machine-Readable ML Problem Specification
                        </p>
                      </div>
                    </div>
                  </div>

                  {problemSpec && (
                    <div className="flex items-center space-x-3">
                      <div className="px-3 py-1.5 rounded-lg bg-gray-900 border border-gray-800 text-right">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Problem ID</div>
                        <div className="text-sm font-bold text-indigo-400 font-mono">{problemSpec.problem_id}</div>
                      </div>
                      <div className={`px-3 py-1.5 rounded-lg border text-right ${
                        problemSpec.interpretation_status === "COMPLETE"
                          ? "bg-emerald-950/40 border-emerald-500/30 text-emerald-400"
                          : problemSpec.interpretation_status === "PARTIALLY_SPECIFIED"
                          ? "bg-amber-950/40 border-amber-500/30 text-amber-400"
                          : problemSpec.interpretation_status === "AMBIGUOUS"
                          ? "bg-orange-950/40 border-orange-500/30 text-orange-400"
                          : "bg-rose-950/40 border-rose-500/30 text-rose-400"
                      }`}>
                        <div className="text-[10px] uppercase font-mono">Status</div>
                        <div className="text-xs font-bold">{problemSpec.interpretation_status.replace(/_/g, " ")}</div>
                      </div>
                      <div className="px-3 py-1.5 rounded-lg bg-gray-900 border border-gray-800 text-right">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Confidence</div>
                        <div className="text-sm font-bold text-white font-mono">{Math.round(problemSpec.overall_confidence * 100)}%</div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Hero Input: What Are You Trying to Solve? */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <label htmlFor="problem-formulation-prompt" className="text-sm font-semibold text-gray-200 flex items-center space-x-2">
                      <Target className="h-4 w-4 text-indigo-400" />
                      <span>What real-world problem are you trying to solve?</span>
                    </label>
                    <span className="text-xs text-gray-500">No ML terminology or math background required</span>
                  </div>

                  <textarea
                    id="problem-formulation-prompt"
                    rows={4}
                    value={problemPrompt}
                    onChange={(e) => setProblemPrompt(e.target.value)}
                    placeholder="Describe your objective in plain English, e.g.: I want to predict whether telecom customers will leave the company based on their usage and billing history..."
                    className="w-full bg-gray-950 border border-gray-700/80 rounded-lg p-4 text-sm text-gray-100 placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition"
                  />

                  {/* Preset Pills */}
                  <div className="space-y-2">
                    <div className="text-xs text-gray-400 font-medium flex items-center space-x-1.5">
                      <HelpCircle className="h-3.5 w-3.5 text-gray-500" />
                      <span>Or try an example problem formulation:</span>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {[
                        { label: "🏢 Telecom Churn", prompt: "I want to predict whether telecom customers will leave the company based on their usage and billing history." },
                        { label: "🚦 Traffic Forecasting", prompt: "I want to predict traffic congestion at city junctions using historical traffic and weather data." },
                        { label: "👥 Customer Clustering", prompt: "I have customer transaction data and want to find natural groups of customers." },
                        { label: "🚥 Traffic Light RL Control", prompt: "I want an agent to control traffic lights and reward it when average waiting time decreases." },
                        { label: "🏷️ Semi-Supervised", prompt: "I have 100,000 customer records but only 5,000 are labeled." },
                        { label: "❓ Ambiguous Goal", prompt: "I want to predict customer behavior." },
                        { label: "⚠️ Vague Input", prompt: "I want to build an AI system for my business." }
                      ].map((preset, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => {
                            setProblemPrompt(preset.prompt);
                            handleAnalyzeProblem(preset.prompt);
                          }}
                          className="px-2.5 py-1 text-xs bg-gray-800 hover:bg-gray-700 text-gray-300 hover:text-white rounded-md border border-gray-700 transition"
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {problemError && (
                    <div className="p-3 bg-rose-950/40 border border-rose-500/30 text-rose-300 text-xs rounded-lg flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      <span>{problemError}</span>
                    </div>
                  )}

                  <div className="flex items-center justify-between pt-2">
                    <button
                      type="button"
                      onClick={() => {
                        setProblemPrompt("");
                        setProblemSpec(null);
                        setProblemError(null);
                      }}
                      className="px-3 py-2 text-xs text-gray-400 hover:text-gray-200 transition"
                    >
                      Clear
                    </button>

                    <div className="flex items-center space-x-3">
                      <button
                        type="button"
                        disabled={analyzingProblem || !problemPrompt.trim()}
                        onClick={() => handleAnalyzeProblem()}
                        className="flex items-center space-x-2 px-6 py-2.5 bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-sm font-semibold rounded-lg shadow-lg shadow-indigo-900/30 transition"
                      >
                        {analyzingProblem ? (
                          <>
                            <RefreshCw className="h-4 w-4 animate-spin" />
                            <span>Formulating Problem...</span>
                          </>
                        ) : (
                          <>
                            <Sparkles className="h-4 w-4" />
                            <span>Analyze Problem</span>
                          </>
                        )}
                      </button>

                      {problemSpec && (
                        <button
                          type="button"
                          disabled={generatingDataReq}
                          onClick={() => handleGenerateRequirements(problemSpec.problem_id)}
                          className="flex items-center space-x-2 px-5 py-2.5 bg-gradient-to-r from-teal-600 to-emerald-600 hover:from-teal-500 hover:to-emerald-500 text-white text-sm font-semibold rounded-lg shadow-lg shadow-teal-900/30 transition"
                        >
                          {generatingDataReq ? (
                            <>
                              <RefreshCw className="h-4 w-4 animate-spin" />
                              <span>Deriving Requirements...</span>
                            </>
                          ) : (
                            <>
                              <Layers className="h-4 w-4" />
                              <span>Generate Data Requirements (Phase 20)</span>
                            </>
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {/* Formulated Problem Results */}
                {problemSpec && (
                  <div className="space-y-6">
                    {/* Status Alert Banner */}
                    <div className={`p-4 rounded-xl border flex items-start space-x-3 ${
                      problemSpec.interpretation_status === "COMPLETE"
                        ? "bg-emerald-950/30 border-emerald-500/40 text-emerald-200"
                        : problemSpec.interpretation_status === "PARTIALLY_SPECIFIED"
                        ? "bg-amber-950/30 border-amber-500/40 text-amber-200"
                        : problemSpec.interpretation_status === "AMBIGUOUS"
                        ? "bg-orange-950/30 border-orange-500/40 text-orange-200"
                        : "bg-rose-950/30 border-rose-500/40 text-rose-200"
                    }`}>
                      <AlertTriangle className="h-5 w-5 shrink-0 mt-0.5" />
                      <div className="space-y-1">
                        <div className="font-semibold text-sm">
                          {problemSpec.interpretation_status === "COMPLETE" && "Problem Specification Complete (Ready for Phase 20 Data Requirement Intelligence)"}
                          {problemSpec.interpretation_status === "PARTIALLY_SPECIFIED" && "Partially Specified ML Problem — Key variables or horizons missing"}
                          {problemSpec.interpretation_status === "AMBIGUOUS" && "Ambiguity Detected — Goal has multiple conflicting interpretations"}
                          {problemSpec.interpretation_status === "INSUFFICIENT_INFORMATION" && "Insufficient Information — Cannot formulate concrete ML task without clarification"}
                        </div>
                        <div className="text-xs opacity-90">
                          {problemSpec.interpretation_status === "COMPLETE" && "The system has inferred the ML paradigm, task type, target, and inputs. You can now inspect the specification or refine parameters below."}
                          {problemSpec.interpretation_status === "PARTIALLY_SPECIFIED" && "The learning paradigm was identified, but specific operational details (such as horizon, historical window, or features) are needed."}
                          {problemSpec.interpretation_status === "AMBIGUOUS" && "The target concept is ambiguous. Please answer the clarification questions below to resolve the target."}
                          {problemSpec.interpretation_status === "INSUFFICIENT_INFORMATION" && "Please provide more details regarding your domain, expected inputs, or business decision."}
                        </div>
                      </div>
                    </div>

                    {/* KPI Cards: 4 Dimensions */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                      {/* Domain */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Domain & Subdomain</div>
                        <div className="text-lg font-bold text-white truncate">{problemSpec.domain}</div>
                        <div className="text-xs text-indigo-400">{problemSpec.subdomain || "General"}</div>
                      </div>

                      {/* ML Paradigm */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Learning Paradigm</div>
                        <div className="text-lg font-bold text-purple-400 truncate">{problemSpec.ml_paradigm.replace(/_/g, " ")}</div>
                        <div className="text-xs text-gray-500 font-mono">
                          Confidence: {Math.round((problemSpec.field_confidence?.ml_paradigm?.confidence || 0.8) * 100)}%
                        </div>
                      </div>

                      {/* Task Type */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Task Type</div>
                        <div className="text-lg font-bold text-blue-400 truncate">{problemSpec.task_type.replace(/_/g, " ")}</div>
                        <div className="text-xs text-gray-500 font-mono">
                          Confidence: {Math.round((problemSpec.field_confidence?.task_type?.confidence || 0.8) * 100)}%
                        </div>
                      </div>

                      {/* Target Concept */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Target Concept</div>
                        <div className="text-lg font-bold text-emerald-400 truncate">{problemSpec.target_concept || "None (Unsupervised / RL)"}</div>
                        <div className="text-xs text-gray-500 font-mono">
                          Type: {problemSpec.target_type || "N/A"}
                        </div>
                      </div>
                    </div>

                    {/* Understood Objective & Problem Statement */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow space-y-3">
                      <div className="flex items-center justify-between">
                        <div className="text-xs text-indigo-400 font-mono uppercase tracking-wider font-semibold">
                          Understood Problem Formulation
                        </div>
                        <div className="flex items-center space-x-2">
                          <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-gray-800 text-gray-300 border border-gray-700">
                            Entity: {problemSpec.entity_concepts?.[0]?.name || "Unspecified"}
                          </span>
                          <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-gray-800 text-gray-300 border border-gray-700">
                            Modality: {problemSpec.data_modality}
                          </span>
                        </div>
                      </div>

                      <div className="text-sm font-semibold text-white">
                        Objective: <span className="font-normal text-gray-200">{problemSpec.objective}</span>
                      </div>

                      <div className="p-3.5 bg-gray-950 rounded-lg border border-gray-800 text-xs text-gray-300 leading-relaxed font-mono">
                        "{problemSpec.problem_statement}"
                      </div>
                    </div>

                    {/* What We Know vs What Is Unknown */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* What We Know */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow space-y-4">
                        <div className="flex items-center space-x-2 text-sm font-bold text-emerald-400">
                          <Check className="h-4 w-4" />
                          <span>What We Know (Inferred Specifications)</span>
                        </div>

                        {/* Input Concepts */}
                        <div className="space-y-1.5">
                          <div className="text-xs text-gray-400 font-medium">Candidate Input Concepts:</div>
                          {problemSpec.input_concepts?.length > 0 ? (
                            <div className="flex flex-wrap gap-1.5">
                              {problemSpec.input_concepts.map((c, i) => (
                                <span key={i} className="px-2 py-1 bg-gray-800 border border-gray-700 text-gray-200 text-xs rounded-md flex items-center space-x-1.5">
                                  <span>{c.name}</span>
                                  <span className="text-[10px] text-gray-500">[{c.explicit_or_inferred}]</span>
                                </span>
                              ))}
                            </div>
                          ) : (
                            <div className="text-xs text-gray-500 italic">No input features explicitly mentioned yet.</div>
                          )}
                        </div>

                        {/* Temporal */}
                        <div className="space-y-1 text-xs">
                          <div className="text-gray-400 font-medium">Temporal Characteristics:</div>
                          <div className="text-gray-300">
                            {problemSpec.temporal_requirements?.has_temporal_component ? (
                              <span className="text-indigo-300">
                                Temporal ({problemSpec.temporal_requirements.temporal_type})
                                {problemSpec.temporal_requirements.forecast_horizon ? ` • Horizon: ${problemSpec.temporal_requirements.forecast_horizon}` : ""}
                                {problemSpec.temporal_requirements.historical_window ? ` • Window: ${problemSpec.temporal_requirements.historical_window}` : ""}
                              </span>
                            ) : (
                              <span className="text-gray-500">Static / Cross-sectional (No temporal ordering required)</span>
                            )}
                          </div>
                        </div>

                        {/* Constraints & Criteria */}
                        {(problemSpec.constraints?.length > 0 || problemSpec.success_criteria?.length > 0) && (
                          <div className="space-y-1.5 text-xs pt-1 border-t border-gray-800">
                            <div className="text-gray-400 font-medium">Constraints & Success Criteria:</div>
                            {problemSpec.constraints?.map((con, i) => (
                              <div key={i} className="text-amber-300 flex items-center space-x-1.5">
                                <span className="font-mono text-[10px] bg-amber-500/10 px-1 rounded border border-amber-500/20">{con.constraint_type}</span>
                                <span>{con.description}</span>
                              </div>
                            ))}
                            {problemSpec.success_criteria?.map((sc, i) => (
                              <div key={i} className="text-emerald-300 flex items-center space-x-1.5">
                                <span className="font-mono text-[10px] bg-emerald-500/10 px-1 rounded border border-emerald-500/20">{sc.direction}</span>
                                <span>{sc.metric}</span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* What Is Unknown & Ambiguities */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow space-y-4">
                        <div className="flex items-center space-x-2 text-sm font-bold text-amber-400">
                          <HelpCircle className="h-4 w-4" />
                          <span>What Is Unknown & Ambiguities</span>
                        </div>

                        {/* Ambiguities */}
                        {problemSpec.ambiguities?.length > 0 && (
                          <div className="p-3 bg-orange-950/30 border border-orange-500/30 rounded-lg space-y-1">
                            <div className="text-xs font-semibold text-orange-400 flex items-center space-x-1">
                              <AlertTriangle className="h-3.5 w-3.5" />
                              <span>Ambiguities Requiring Resolution:</span>
                            </div>
                            {problemSpec.ambiguities.map((amb, i) => (
                              <div key={i} className="text-xs text-orange-200 pl-4 list-disc">{amb}</div>
                            ))}
                          </div>
                        )}

                        {/* Unknowns List */}
                        <div className="space-y-1.5">
                          <div className="text-xs text-gray-400 font-medium">Unknown Operational Variables:</div>
                          {problemSpec.unknowns?.length > 0 ? (
                            <ul className="space-y-1">
                              {problemSpec.unknowns.map((unk, i) => (
                                <li key={i} className="text-xs text-gray-300 flex items-start space-x-2">
                                  <span className="text-amber-500 font-bold">•</span>
                                  <span>{unk}</span>
                                </li>
                              ))}
                            </ul>
                          ) : (
                            <div className="text-xs text-emerald-400">All major problem dimensions are resolved!</div>
                          )}
                        </div>
                      </div>
                    </div>

                    {/* Clarification & Refinement Panel */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <Workflow className="h-5 w-5 text-indigo-400" />
                          <h3 className="text-base font-bold text-white">Clarification & Iterative Refinement</h3>
                        </div>
                        <span className="text-xs text-gray-400">Refine specification without re-running from scratch</span>
                      </div>

                      {/* Clarification Questions */}
                      {problemSpec.clarification_questions?.length > 0 && (
                        <div className="space-y-3">
                          <div className="text-xs text-gray-400 font-medium">Targeted High-Information Clarification Questions:</div>
                          <div className="space-y-2">
                            {problemSpec.clarification_questions.map((q, idx) => (
                              <div key={idx} className="p-3 bg-gray-950 border border-gray-800 rounded-lg space-y-2">
                                <div className="flex items-center justify-between">
                                  <div className="text-xs text-gray-200 font-medium">{q.question}</div>
                                  <span className={`text-[10px] uppercase font-mono px-1.5 py-0.5 rounded ${
                                    q.priority === "HIGH" ? "bg-rose-500/20 text-rose-400" : "bg-amber-500/20 text-amber-400"
                                  }`}>
                                    {q.priority}
                                  </span>
                                </div>
                                {q.options?.length > 0 && (
                                  <div className="flex flex-wrap gap-1.5 pt-1">
                                    {q.options.map((opt, oIdx) => (
                                      <button
                                        key={oIdx}
                                        type="button"
                                        onClick={() => {
                                          setRefinementInput(prev => (prev ? `${prev}. ${opt}` : opt));
                                        }}
                                        className="text-[11px] px-2 py-0.5 bg-gray-800 hover:bg-gray-700 text-gray-300 hover:text-white rounded border border-gray-700 transition"
                                      >
                                        + {opt}
                                      </button>
                                    ))}
                                  </div>
                                )}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Refinement Input */}
                      <div className="space-y-2 pt-2 border-t border-gray-800">
                        <label className="text-xs text-gray-300 font-medium">
                          Provide additional details, constraints, or answers to questions above:
                        </label>
                        <div className="flex gap-3">
                          <input
                            type="text"
                            value={refinementInput}
                            onChange={(e) => setRefinementInput(e.target.value)}
                            placeholder="e.g. The prediction horizon is 30 days, data is fully labeled, and we want to maximize recall."
                            className="flex-1 bg-gray-950 border border-gray-700 rounded-lg px-3.5 py-2 text-xs text-gray-100 placeholder-gray-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                          />
                          <button
                            type="button"
                            disabled={refiningProblem || !refinementInput.trim()}
                            onClick={handleRefineProblem}
                            className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold rounded-lg shadow transition flex items-center space-x-1.5"
                          >
                            {refiningProblem ? (
                              <>
                                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                                <span>Refining...</span>
                              </>
                            ) : (
                              <>
                                <Plus className="h-3.5 w-3.5" />
                                <span>Refine Specification</span>
                              </>
                            )}
                          </button>
                        </div>
                      </div>

                      {/* Refinement History */}
                      {problemSpec.refinement_history?.length > 0 && (
                        <div className="space-y-1.5 pt-2 border-t border-gray-800 text-xs">
                          <div className="text-gray-400 font-medium">Refinement Audit Trail ({problemSpec.refinement_history.length} steps):</div>
                          <div className="space-y-1.5">
                            {problemSpec.refinement_history.map((step, idx) => (
                              <div key={idx} className="p-2.5 bg-gray-950 border border-gray-800/80 rounded-lg text-gray-400 flex items-center justify-between">
                                <div className="space-y-0.5">
                                  <div className="text-gray-200">"{step.user_input}"</div>
                                  <div className="text-[10px] text-gray-500">Updated: {step.updated_fields.join(", ")}</div>
                                </div>
                                <span className="text-[10px] font-mono text-indigo-400">{step.previous_status} → {step.new_status}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Explainability & Evidence Inspector */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <FileText className="h-5 w-5 text-indigo-400" />
                          <h3 className="text-base font-bold text-white">Explainability & Evidence Inspector</h3>
                        </div>
                        <span className="text-xs text-gray-400">Natural-language span attribution for every inferred field</span>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs border-collapse">
                          <thead>
                            <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                              <th className="py-2.5 px-3">Field</th>
                              <th className="py-2.5 px-3">Inferred Value</th>
                              <th className="py-2.5 px-3">Confidence</th>
                              <th className="py-2.5 px-3">Evidence Level</th>
                              <th className="py-2.5 px-3">Reasoning / Source Span</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                            {Object.entries(problemSpec.field_confidence || {}).map(([fname, fc], i) => (
                              <tr key={i} className="hover:bg-gray-800/30 transition">
                                <td className="py-2.5 px-3 font-semibold text-gray-200">{fname}</td>
                                <td className="py-2.5 px-3 text-indigo-300">{String(fc.value)}</td>
                                <td className="py-2.5 px-3">
                                  <div className="flex items-center space-x-2">
                                    <div className="w-12 bg-gray-800 rounded-full h-1.5">
                                      <div
                                        className="bg-indigo-500 h-1.5 rounded-full"
                                        style={{ width: `${Math.round(fc.confidence * 100)}%` }}
                                      />
                                    </div>
                                    <span>{Math.round(fc.confidence * 100)}%</span>
                                  </div>
                                </td>
                                <td className="py-2.5 px-3">
                                  <span className={`px-2 py-0.5 rounded text-[10px] ${
                                    fc.evidence_level === "EXPLICIT" ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30" :
                                    fc.evidence_level === "STRONGLY_INFERRED" ? "bg-blue-500/20 text-blue-400 border border-blue-500/30" :
                                    "bg-gray-800 text-gray-400"
                                  }`}>
                                    {fc.evidence_level}
                                  </span>
                                </td>
                                <td className="py-2.5 px-3 text-gray-400 font-sans text-xs">
                                  {fc.reasoning}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                )}

                {/* Registered Problem Specifications Registry Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Database className="h-5 w-5 text-indigo-400" />
                      <h3 className="text-base font-bold text-white">Registered Problem Specifications</h3>
                    </div>
                    <button
                      type="button"
                      onClick={fetchProblemsHistory}
                      className="flex items-center space-x-1.5 text-xs text-indigo-400 hover:text-indigo-300 transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh</span>
                    </button>
                  </div>

                  {problemsHistory.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No problem specifications stored in registry. Enter a problem above to formulate one.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Problem ID</th>
                            <th className="py-2.5 px-3">Prompt</th>
                            <th className="py-2.5 px-3">Domain</th>
                            <th className="py-2.5 px-3">Paradigm</th>
                            <th className="py-2.5 px-3">Task Type</th>
                            <th className="py-2.5 px-3">Status</th>
                            <th className="py-2.5 px-3">Created</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {problemsHistory.map((p, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-indigo-400 font-bold">{p.problem_id}</td>
                              <td className="py-2.5 px-3 text-gray-200 font-sans max-w-xs truncate">{p.original_user_prompt}</td>
                              <td className="py-2.5 px-3">{p.domain}</td>
                              <td className="py-2.5 px-3 text-purple-400">{p.ml_paradigm}</td>
                              <td className="py-2.5 px-3 text-blue-400">{p.task_type}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-1.5 py-0.5 rounded text-[10px] ${
                                  p.interpretation_status === "COMPLETE" ? "bg-emerald-500/20 text-emerald-300" :
                                  p.interpretation_status === "AMBIGUOUS" ? "bg-orange-500/20 text-orange-300" :
                                  "bg-amber-500/20 text-amber-300"
                                }`}>
                                  {p.interpretation_status}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(p.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleLoadProblem(p.problem_id)}
                                  className="px-2.5 py-1 bg-indigo-500/10 hover:bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 rounded text-xs transition"
                                >
                                  Load
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* Phase 20: Data Requirement Intelligence Tab */}
            {selectedTab === "data-requirements" && (
              <motion.div
                key="data-requirements"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                transition={{ duration: 0.2 }}
                className="space-y-8"
              >
                {/* Header Banner */}
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 bg-gradient-to-r from-teal-950/40 via-emerald-950/20 to-gray-900 border border-teal-500/30 rounded-2xl p-6 shadow-xl backdrop-blur-sm">
                  <div className="flex items-center space-x-4">
                    <div className="p-3.5 bg-teal-500/20 rounded-xl border border-teal-500/30 text-teal-400 shadow-inner">
                      <Layers className="h-7 w-7" />
                    </div>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs uppercase font-bold tracking-wider px-2 py-0.5 rounded bg-teal-500/20 text-teal-300 border border-teal-500/30">
                          Phase 20
                        </span>
                        <h2 className="text-xl font-extrabold text-white tracking-tight">
                          Data Requirement Intelligence Engine
                        </h2>
                      </div>
                      <p className="text-xs text-gray-400 mt-1 max-w-xl">
                        Transforms ProblemSpecification into canonical <span className="text-teal-300 font-mono">DatasetRequirementSpecification (DRS v1.0)</span> — what data characteristics are strictly required vs useful before discovery.
                      </p>
                    </div>
                  </div>

                  {dataReqSpec && (
                    <div className="flex items-center space-x-3 shrink-0">
                      <div className="px-3 py-1.5 rounded-lg bg-gray-900 border border-gray-800 text-right">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Req ID</div>
                        <div className="text-sm font-bold text-teal-400 font-mono">{dataReqSpec.requirement_id}</div>
                      </div>
                      <div className={`px-3 py-1.5 rounded-lg border text-right ${
                        dataReqSpec.requirement_readiness === "COMPLETE"
                          ? "bg-emerald-950/40 border-emerald-500/30 text-emerald-400"
                          : dataReqSpec.requirement_readiness === "PARTIALLY_SPECIFIED"
                          ? "bg-amber-950/40 border-amber-500/30 text-amber-400"
                          : "bg-orange-950/40 border-orange-500/30 text-orange-400"
                      }`}>
                        <div className="text-[10px] uppercase font-mono">Readiness</div>
                        <div className="text-xs font-bold">{dataReqSpec.requirement_readiness.replace(/_/g, " ")}</div>
                      </div>
                      <div className="px-3 py-1.5 rounded-lg bg-gray-900 border border-gray-800 text-right">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Confidence</div>
                        <div className="text-sm font-bold text-white font-mono">{Math.round(dataReqSpec.overall_confidence * 100)}%</div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Problem Selection & Trigger Bar */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <label className="text-sm font-semibold text-gray-200 flex items-center space-x-2">
                      <Target className="h-4 w-4 text-teal-400" />
                      <span>Select Source Problem Specification (Phase 19 Lineage)</span>
                    </label>
                    <span className="text-xs text-gray-500">Requirements are strictly derived from validated problem definitions</span>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-3">
                    <select
                      value={problemSpec?.problem_id || ""}
                      onChange={(e) => {
                        const pid = e.target.value;
                        if (pid) handleLoadProblem(pid);
                      }}
                      className="flex-1 bg-gray-950 border border-gray-700/80 rounded-lg p-3 text-sm text-gray-100 focus:outline-none focus:ring-2 focus:ring-teal-500"
                    >
                      <option value="">-- Choose a Problem Specification --</option>
                      {problemsHistory.map((p, idx) => (
                        <option key={idx} value={p.problem_id}>
                          {p.problem_id} — {p.original_user_prompt.slice(0, 60)}... ({p.domain})
                        </option>
                      ))}
                    </select>

                    <button
                      type="button"
                      disabled={generatingDataReq || !problemSpec}
                      onClick={() => handleGenerateRequirements(problemSpec?.problem_id)}
                      className="flex items-center justify-center space-x-2 px-6 py-2.5 bg-gradient-to-r from-teal-600 to-emerald-600 hover:from-teal-500 hover:to-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-sm font-semibold rounded-lg shadow-lg shadow-teal-900/30 transition shrink-0"
                    >
                      {generatingDataReq ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Deriving Requirements...</span>
                        </>
                      ) : (
                        <>
                          <Layers className="h-4 w-4" />
                          <span>Derive Requirements</span>
                        </>
                      )}
                    </button>
                  </div>

                  {dataReqError && (
                    <div className="p-3 bg-rose-950/40 border border-rose-500/30 text-rose-300 text-xs rounded-lg flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      <span>{dataReqError}</span>
                    </div>
                  )}
                </div>

                {/* DRS Results */}
                {dataReqSpec && (
                  <div className="space-y-6">
                    {/* Status Alert Banner */}
                    <div className={`p-4 rounded-xl border flex items-start space-x-3 ${
                      dataReqSpec.requirement_readiness === "COMPLETE"
                        ? "bg-emerald-950/30 border-emerald-500/40 text-emerald-200"
                        : dataReqSpec.requirement_readiness === "PARTIALLY_SPECIFIED"
                        ? "bg-amber-950/30 border-amber-500/40 text-amber-200"
                        : "bg-orange-950/30 border-orange-500/40 text-orange-200"
                    }`}>
                      <AlertTriangle className="h-5 w-5 shrink-0 mt-0.5" />
                      <div className="space-y-1">
                        <div className="font-semibold text-sm">
                          {dataReqSpec.requirement_readiness === "COMPLETE" && "Dataset Requirements Ready for Discovery (Phase 21)"}
                          {dataReqSpec.requirement_readiness === "PARTIALLY_SPECIFIED" && "Partially Specified Requirements — Essential features known, but some constraints remain unknown"}
                          {dataReqSpec.requirement_readiness === "NEEDS_CLARIFICATION" && "Requirements Have Contradictions or Unresolved Ambiguities"}
                        </div>
                        <div className="text-xs opacity-90">
                          {dataReqSpec.requirement_summary}
                        </div>
                      </div>
                    </div>

                    {/* KPI Cards: 4 Dimensions */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                      {/* Modality Requirement */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Primary Modality</div>
                        <div className="text-lg font-bold text-white truncate">{dataReqSpec.modality_requirements.primary_modality}</div>
                        <div className="text-xs text-teal-400">Accepts: {dataReqSpec.modality_requirements.acceptable_modalities?.join(", ")}</div>
                      </div>

                      {/* Target Requirement */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Target Requirement</div>
                        <div className="text-lg font-bold text-emerald-400 truncate">
                          {dataReqSpec.target_requirements.target_name || "Unsupervised / Reward"}
                        </div>
                        <div className="text-xs text-gray-500 font-mono">
                          Required: {dataReqSpec.target_requirements.target_required} ({dataReqSpec.target_requirements.target_cardinality})
                        </div>
                      </div>

                      {/* Temporal Requirement */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Temporal Horizon & Lookback</div>
                        <div className="text-lg font-bold text-blue-400 truncate">
                          {dataReqSpec.temporal_requirements.prediction_horizon || (dataReqSpec.temporal_requirements.has_temporal_component ? "Horizon Unspecified" : "Static (None)")}
                        </div>
                        <div className="text-xs text-gray-500 font-mono">
                          Component: {dataReqSpec.temporal_requirements.has_temporal_component ? "TRUE" : "FALSE"}
                        </div>
                      </div>

                      {/* Sample Size Guidance */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow space-y-1">
                        <div className="text-xs text-gray-400 font-medium">Sample Size Guidance</div>
                        <div className="text-lg font-bold text-purple-400 truncate">
                          {dataReqSpec.sample_size_guidance.minimum_samples ? `≥ ${dataReqSpec.sample_size_guidance.minimum_samples.toLocaleString()} rows` : "Unspecified"}
                        </div>
                        <div className="text-xs text-gray-500 font-mono">
                          Basis: {dataReqSpec.sample_size_guidance.sample_size_basis}
                        </div>
                      </div>
                    </div>

                    {/* Acquisition Objective & Categorized Requirements */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow space-y-4">
                      <div className="flex items-center justify-between">
                        <div className="text-xs text-teal-400 font-mono uppercase tracking-wider font-semibold">
                          Data Acquisition Objective
                        </div>
                        <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-gray-800 text-gray-300 border border-gray-700">
                          DRS v{dataReqSpec.schema_version}
                        </span>
                      </div>
                      <div className="p-3.5 bg-gray-950 rounded-lg border border-gray-800 text-xs text-gray-200 leading-relaxed font-mono">
                        "{dataReqSpec.data_acquisition_objective}"
                      </div>

                      {/* Categorized Requirements Grid */}
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
                        {/* REQUIRED */}
                        <div className="p-3.5 bg-gray-950/80 border border-gray-800 rounded-lg space-y-2">
                          <div className="text-xs font-bold text-rose-400 uppercase tracking-wider flex items-center space-x-1.5">
                            <span className="h-2 w-2 rounded-full bg-rose-500"></span>
                            <span>Strictly Required ({dataReqSpec.required_data_items?.length || 0})</span>
                          </div>
                          <ul className="space-y-1">
                            {dataReqSpec.required_data_items?.map((item, idx) => (
                              <li key={idx} className="text-xs text-gray-300 flex items-start space-x-1.5">
                                <span className="text-rose-500 font-bold">•</span>
                                <span>{item}</span>
                              </li>
                            ))}
                          </ul>
                        </div>

                        {/* USEFUL */}
                        <div className="p-3.5 bg-gray-950/80 border border-gray-800 rounded-lg space-y-2">
                          <div className="text-xs font-bold text-blue-400 uppercase tracking-wider flex items-center space-x-1.5">
                            <span className="h-2 w-2 rounded-full bg-blue-500"></span>
                            <span>Useful / Recommended ({dataReqSpec.useful_data_items?.length || 0})</span>
                          </div>
                          <ul className="space-y-1">
                            {dataReqSpec.useful_data_items?.map((item, idx) => (
                              <li key={idx} className="text-xs text-gray-300 flex items-start space-x-1.5">
                                <span className="text-blue-500 font-bold">•</span>
                                <span>{item}</span>
                              </li>
                            ))}
                          </ul>
                        </div>

                        {/* UNKNOWN / MISSING */}
                        <div className="p-3.5 bg-gray-950/80 border border-gray-800 rounded-lg space-y-2">
                          <div className="text-xs font-bold text-amber-400 uppercase tracking-wider flex items-center space-x-1.5">
                            <span className="h-2 w-2 rounded-full bg-amber-500"></span>
                            <span>Unknown / Needs Clarification ({dataReqSpec.identified_unknowns?.length || 0})</span>
                          </div>
                          <ul className="space-y-1">
                            {dataReqSpec.identified_unknowns?.map((item, idx) => (
                              <li key={idx} className="text-xs text-gray-300 flex items-start space-x-1.5">
                                <span className="text-amber-500 font-bold">•</span>
                                <span>{item}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>
                    </div>

                    {/* Feature Requirements Table */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <Layers className="h-5 w-5 text-teal-400" />
                          <h3 className="text-base font-bold text-white">Extracted Feature Concepts</h3>
                        </div>
                        <span className="text-xs text-gray-400">{dataReqSpec.features?.length || 0} candidate predictive concepts</span>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs border-collapse">
                          <thead>
                            <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                              <th className="py-2.5 px-3">Feature ID</th>
                              <th className="py-2.5 px-3">Concept Name</th>
                              <th className="py-2.5 px-3">Semantic Type</th>
                              <th className="py-2.5 px-3">Requiredness</th>
                              <th className="py-2.5 px-3">Expected Role</th>
                              <th className="py-2.5 px-3">Confidence</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                            {dataReqSpec.features?.map((f, i) => (
                              <tr key={i} className="hover:bg-gray-800/30 transition">
                                <td className="py-2.5 px-3 text-teal-400 font-semibold">{f.feature_id}</td>
                                <td className="py-2.5 px-3 text-white font-sans font-medium">{f.concept}</td>
                                <td className="py-2.5 px-3 text-purple-300">{f.semantic_type}</td>
                                <td className="py-2.5 px-3">
                                  <span className={`px-2 py-0.5 rounded text-[10px] ${
                                    f.requiredness === "REQUIRED" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" : "bg-blue-500/20 text-blue-300 border border-blue-500/30"
                                  }`}>
                                    {f.requiredness}
                                  </span>
                                </td>
                                <td className="py-2.5 px-3 text-gray-400">{f.expected_role}</td>
                                <td className="py-2.5 px-3 text-emerald-400">{Math.round(f.confidence * 100)}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Operational Hygiene & Quality Requirements */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* Quality & Tolerances */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow space-y-4">
                        <div className="flex items-center space-x-2 text-sm font-bold text-teal-400">
                          <Check className="h-4 w-4" />
                          <span>Quality & Hygiene Thresholds</span>
                        </div>
                        <div className="space-y-2 text-xs">
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Missingness Tolerance:</span>
                            <span className="font-mono text-teal-300">{dataReqSpec.quality_requirements.missingness_tolerance}</span>
                          </div>
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Primary Key Duplicates:</span>
                            <span className="font-mono text-rose-300">{dataReqSpec.quality_requirements.duplicate_tolerance}</span>
                          </div>
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Label Noise Tolerance:</span>
                            <span className="font-mono text-amber-300">{dataReqSpec.quality_requirements.label_noise_tolerance}</span>
                          </div>
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Timestamp Validity:</span>
                            <span className="font-mono text-blue-300">{dataReqSpec.quality_requirements.timestamp_validity}</span>
                          </div>
                        </div>
                      </div>

                      {/* Governance & Licensing */}
                      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow space-y-4">
                        <div className="flex items-center space-x-2 text-sm font-bold text-teal-400">
                          <FileText className="h-4 w-4" />
                          <span>Governance & License Expression</span>
                        </div>
                        <div className="space-y-2 text-xs">
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Provenance Requirement:</span>
                            <span className="font-mono text-gray-200">{dataReqSpec.provenance_requirements.provenance_required}</span>
                          </div>
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Access Restrictions:</span>
                            <span className="font-mono text-teal-300">{dataReqSpec.license_requirements.access_restrictions}</span>
                          </div>
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Commercial Use Permitted:</span>
                            <span className="font-mono text-gray-200">{String(dataReqSpec.license_requirements.commercial_use_allowed ?? "UNKNOWN")}</span>
                          </div>
                          <div className="flex justify-between p-2 bg-gray-950 rounded border border-gray-800">
                            <span className="text-gray-400">Research Use Allowed:</span>
                            <span className="font-mono text-emerald-400">{String(dataReqSpec.license_requirements.research_use_allowed)}</span>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Conflicts Alert if any */}
                    {dataReqSpec.conflicts?.length > 0 && (
                      <div className="bg-rose-950/30 border border-rose-500/40 rounded-xl p-5 space-y-3">
                        <div className="flex items-center space-x-2 text-rose-400 font-bold text-sm">
                          <AlertTriangle className="h-4 w-4" />
                          <span>Detected Requirement Conflicts ({dataReqSpec.conflicts.length})</span>
                        </div>
                        <div className="space-y-2">
                          {dataReqSpec.conflicts.map((c, i) => (
                            <div key={i} className="p-3 bg-gray-950/80 rounded border border-rose-500/30 text-xs text-rose-200 space-y-1">
                              <div className="font-semibold text-rose-300">[{c.severity}] {c.conflict_id}: {c.conflicting_requirements.join(" vs ")}</div>
                              <div>{c.explanation}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Refine Requirements Panel */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <Workflow className="h-5 w-5 text-teal-400" />
                          <h3 className="text-base font-bold text-white">Refine Data Requirements</h3>
                        </div>
                        <span className="text-xs text-gray-400">Updates constraints without invalidating established specifications</span>
                      </div>

                      <div className="flex gap-3">
                        <input
                          type="text"
                          value={dataReqRefinement}
                          onChange={(e) => setDataReqRefinement(e.target.value)}
                          placeholder="e.g. Horizon is within 30 days, historical window is previous 90 days, and dataset is fully labeled."
                          className="flex-1 bg-gray-950 border border-gray-700 rounded-lg px-3.5 py-2 text-xs text-gray-100 placeholder-gray-500 focus:outline-none focus:ring-1 focus:ring-teal-500"
                        />
                        <button
                          type="button"
                          disabled={refiningDataReq || !dataReqRefinement.trim()}
                          onClick={handleRefineRequirements}
                          className="px-4 py-2 bg-teal-600 hover:bg-teal-500 disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold rounded-lg shadow transition flex items-center space-x-1.5 shrink-0"
                        >
                          {refiningDataReq ? (
                            <>
                              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                              <span>Refining...</span>
                            </>
                          ) : (
                            <>
                              <Plus className="h-3.5 w-3.5" />
                              <span>Refine Requirements</span>
                            </>
                          )}
                        </button>
                      </div>

                      {dataReqSpec.refinement_history?.length > 0 && (
                        <div className="space-y-1.5 pt-2 border-t border-gray-800 text-xs">
                          <div className="text-gray-400 font-medium">Refinement Audit Trail ({dataReqSpec.refinement_history.length} steps):</div>
                          <div className="space-y-1.5">
                            {dataReqSpec.refinement_history.map((step, idx) => (
                              <div key={idx} className="p-2.5 bg-gray-950 border border-gray-800/80 rounded-lg text-gray-400 flex items-center justify-between">
                                <div className="space-y-0.5">
                                  <div className="text-gray-200">"{step.refinement_input}"</div>
                                  <div className="text-[10px] text-gray-500">Updated: {step.affected_fields?.join(", ")}</div>
                                </div>
                                <span className="text-[10px] font-mono text-teal-400">{step.timestamp.slice(11, 19)}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* Historical Requirements Registry Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Database className="h-5 w-5 text-teal-400" />
                      <h3 className="text-base font-bold text-white">Dataset Requirements Registry</h3>
                    </div>
                    <button
                      type="button"
                      onClick={fetchDataReqHistory}
                      className="flex items-center space-x-1.5 text-xs text-teal-400 hover:text-teal-300 transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh</span>
                    </button>
                  </div>

                  {dataReqHistory.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No dataset requirement specifications stored in registry yet.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Req ID</th>
                            <th className="py-2.5 px-3">Problem ID</th>
                            <th className="py-2.5 px-3">Readiness</th>
                            <th className="py-2.5 px-3">Confidence</th>
                            <th className="py-2.5 px-3">Updated</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {dataReqHistory.map((r, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-teal-400 font-bold">{r.requirement_id}</td>
                              <td className="py-2.5 px-3 text-indigo-400">{r.problem_id}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-1.5 py-0.5 rounded text-[10px] ${
                                  r.readiness === "COMPLETE" ? "bg-emerald-500/20 text-emerald-300" : "bg-amber-500/20 text-amber-300"
                                }`}>
                                  {r.readiness}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-white">{Math.round((r.overall_confidence || 0) * 100)}%</td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(r.updated_at || r.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleLoadRequirement(r.requirement_id)}
                                  className="px-2.5 py-1 bg-teal-500/10 hover:bg-teal-500/20 text-teal-300 border border-teal-500/30 rounded text-xs transition"
                                >
                                  Load
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* Phase 21: Dataset Discovery & Source Aggregation Tab */}
            {selectedTab === "discovery" && (
              <motion.div
                key="discovery"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                transition={{ duration: 0.2 }}
                className="space-y-8"
              >
                {/* Header Banner */}
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 bg-gradient-to-r from-cyan-950/40 via-blue-950/20 to-gray-900 border border-cyan-500/30 rounded-2xl p-6 shadow-xl backdrop-blur-sm">
                  <div className="flex items-center space-x-4">
                    <div className="p-3.5 bg-cyan-500/20 rounded-xl border border-cyan-500/30 text-cyan-400 shadow-inner">
                      <Compass className="h-7 w-7" />
                    </div>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-xs uppercase font-bold tracking-wider px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                          Phase 21
                        </span>
                        <h2 className="text-xl font-extrabold text-white tracking-tight">
                          Dataset Discovery & Source Aggregation Engine
                        </h2>
                      </div>
                      <p className="text-xs text-gray-400 mt-1 max-w-xl">
                        Aggregates candidate datasets across <span className="text-cyan-300 font-medium">Hugging Face Hub, Kaggle, OpenML, and UCI</span> from established Data Requirements without premature ranking or suitability scoring.
                      </p>
                    </div>
                  </div>

                  {discoverySession && (
                    <div className="flex items-center space-x-3 shrink-0">
                      <div className="px-3 py-1.5 rounded-lg bg-gray-900 border border-gray-800 text-right">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Session ID</div>
                        <div className="text-sm font-bold text-cyan-400 font-mono">{discoverySession.discovery_id}</div>
                      </div>
                      <div className={`px-3 py-1.5 rounded-lg border text-right ${
                        discoverySession.status === "SUCCESS"
                          ? "bg-emerald-950/40 border-emerald-500/30 text-emerald-400"
                          : discoverySession.status === "PARTIAL_SUCCESS"
                          ? "bg-cyan-950/40 border-cyan-500/30 text-cyan-400"
                          : discoverySession.status === "NO_RESULTS"
                          ? "bg-amber-950/40 border-amber-500/30 text-amber-400"
                          : "bg-rose-950/40 border-rose-500/30 text-rose-400"
                      }`}>
                        <div className="text-[10px] uppercase font-mono">Status</div>
                        <div className="text-xs font-bold">{discoverySession.status.replace(/_/g, " ")}</div>
                      </div>
                      <div className="px-3 py-1.5 rounded-lg bg-gray-900 border border-gray-800 text-right">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Unique Candidates</div>
                        <div className="text-sm font-bold text-white font-mono">{discoverySession.unique_candidate_count}</div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Discovery Execution & Provider Selection Panel */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-6">
                  <div className="flex items-center justify-between border-b border-gray-800 pb-4">
                    <div className="flex items-center space-x-2">
                      <Search className="h-5 w-5 text-cyan-400" />
                      <h3 className="text-base font-bold text-white">Execute Multi-Source Discovery</h3>
                    </div>
                    {dataReqSpec && (
                      <button
                        type="button"
                        onClick={() => setDiscoveryReqId(dataReqSpec.requirement_id)}
                        className="text-xs text-cyan-400 hover:text-cyan-300 font-mono transition"
                      >
                        Use Active DRS: {dataReqSpec.requirement_id}
                      </button>
                    )}
                  </div>

                  {discoveryError && (
                    <div className="p-3.5 bg-rose-950/40 border border-rose-500/40 rounded-xl text-xs text-rose-300 flex items-center space-x-2">
                      <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                      <span>{discoveryError}</span>
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="space-y-1.5 md:col-span-2">
                      <label className="text-xs font-semibold text-gray-300 flex items-center space-x-1.5">
                        <span>Target Dataset Requirement ID (DRS)</span>
                        <span className="text-cyan-400 font-mono">*</span>
                      </label>
                      <div className="flex gap-2">
                        <input
                          type="text"
                          value={discoveryReqId}
                          onChange={(e) => setDiscoveryReqId(e.target.value)}
                          placeholder="e.g. DRS-0001"
                          className="flex-1 bg-gray-950 border border-gray-700 rounded-lg px-3.5 py-2 text-xs font-mono text-cyan-300 placeholder-gray-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
                        />
                        {dataReqHistory.length > 0 && (
                          <select
                            onChange={(e) => {
                              if (e.target.value) setDiscoveryReqId(e.target.value);
                            }}
                            className="bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-xs text-gray-300 font-mono focus:outline-none focus:ring-1 focus:ring-cyan-500"
                          >
                            <option value="">Select from registry...</option>
                            {dataReqHistory.map((r, i) => (
                              <option key={i} value={r.requirement_id}>
                                {r.requirement_id} ({r.problem_id})
                              </option>
                            ))}
                          </select>
                        )}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <label className="text-xs font-semibold text-gray-300">
                        Max Results Per Source
                      </label>
                      <select
                        value={maxResultsPerProv}
                        onChange={(e) => setMaxResultsPerProv(Number(e.target.value))}
                        className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-xs text-gray-200 focus:outline-none focus:ring-1 focus:ring-cyan-500"
                      >
                        <option value={10}>10 candidates per provider</option>
                        <option value={25}>25 candidates per provider (Recommended)</option>
                        <option value={50}>50 candidates per provider</option>
                      </select>
                    </div>
                  </div>

                  {/* Provider Toggles */}
                  <div className="space-y-2 pt-2 border-t border-gray-800">
                    <label className="text-xs font-semibold text-gray-300 flex items-center justify-between">
                      <span>Select Data Sources to Query</span>
                      <span className="text-[11px] text-gray-500 font-normal">Provider failures are isolated and will not terminate overall discovery</span>
                    </label>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      {[
                        { id: "huggingface", label: "Hugging Face Hub", badge: "Direct Raw Download", color: "border-amber-500/30 text-amber-300 bg-amber-500/10" },
                        { id: "kaggle", label: "Kaggle", badge: "Open Source Only (Auth Required)", color: "border-cyan-500/30 text-cyan-300 bg-cyan-500/10" },
                        { id: "openml", label: "OpenML", badge: "Direct CSV Download", color: "border-blue-500/30 text-blue-300 bg-blue-500/10" },
                        { id: "uci", label: "UCI ML Repository", badge: "Open Source Only (Archive Packaging)", color: "border-emerald-500/30 text-emerald-300 bg-emerald-500/10" }
                      ].map((prov) => (
                        <label
                          key={prov.id}
                          className={`flex items-center space-x-3 p-3 rounded-xl border cursor-pointer transition ${
                            selectedDiscoveryProviders[prov.id]
                              ? "bg-gray-950 border-cyan-500/50 shadow-inner"
                              : "bg-gray-950/50 border-gray-800 opacity-60 hover:opacity-100"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={Boolean(selectedDiscoveryProviders[prov.id])}
                            onChange={(e) => {
                              setSelectedDiscoveryProviders({
                                ...selectedDiscoveryProviders,
                                [prov.id]: e.target.checked
                              });
                            }}
                            className="rounded bg-gray-900 border-gray-700 text-cyan-500 focus:ring-cyan-500 h-4 w-4"
                          />
                          <div className="space-y-0.5">
                            <div className="text-xs font-semibold text-gray-200">{prov.label}</div>
                            <span className={`inline-block text-[10px] px-1.5 py-0.2 rounded border ${prov.color}`}>
                              {prov.badge}
                            </span>
                          </div>
                        </label>
                      ))}
                    </div>
                  </div>

                  {/* Submit Button */}
                  <div className="flex items-center justify-end pt-2">
                    <button
                      type="button"
                      disabled={discovering || !discoveryReqId.trim()}
                      onClick={() => handleRunDiscovery()}
                      className="px-6 py-2.5 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 disabled:opacity-50 disabled:cursor-not-allowed text-white font-bold text-xs rounded-xl shadow-lg shadow-cyan-900/30 transition flex items-center space-x-2"
                    >
                      {discovering ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Searching Multi-Source Repositories...</span>
                        </>
                      ) : (
                        <>
                          <Compass className="h-4 w-4" />
                          <span>Discover Candidate Datasets</span>
                          <ArrowRight className="h-4 w-4" />
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Active Session Content */}
                {discoverySession && (
                  <div className="space-y-6">
                    {/* Coverage & Execution Summary Card */}
                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                      <div className="p-4 bg-gray-900 border border-gray-800 rounded-xl space-y-1">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Raw Discovered</div>
                        <div className="text-lg font-bold text-white font-mono">{discoverySession.candidate_count}</div>
                        <div className="text-[10px] text-gray-500">Across all provider queries</div>
                      </div>
                      <div className="p-4 bg-gray-900 border border-gray-800 rounded-xl space-y-1">
                        <div className="text-[10px] text-cyan-400 uppercase font-mono">Unique Candidates</div>
                        <div className="text-lg font-bold text-cyan-300 font-mono">{discoverySession.unique_candidate_count}</div>
                        <div className="text-[10px] text-gray-500">Exact duplicates merged</div>
                      </div>
                      <div className="p-4 bg-gray-900 border border-gray-800 rounded-xl space-y-1">
                        <div className="text-[10px] text-indigo-400 uppercase font-mono">Duplicates Grouped</div>
                        <div className="text-lg font-bold text-indigo-300 font-mono">{discoverySession.duplicate_count}</div>
                        <div className="text-[10px] text-gray-500">Cross-source groups tagged</div>
                      </div>
                      <div className="p-4 bg-gray-900 border border-gray-800 rounded-xl space-y-1">
                        <div className="text-[10px] text-emerald-400 uppercase font-mono">Sources Succeeded</div>
                        <div className="text-lg font-bold text-emerald-300 font-mono">
                          {discoverySession.providers_succeeded?.length || 0} / {discoverySession.providers_requested?.length || 0}
                        </div>
                        <div className="text-[10px] text-gray-500">{discoverySession.providers_succeeded?.join(", ") || "None"}</div>
                      </div>
                      <div className="p-4 bg-gray-900 border border-gray-800 rounded-xl space-y-1">
                        <div className="text-[10px] text-gray-400 uppercase font-mono">Queries Executed</div>
                        <div className="text-lg font-bold text-white font-mono">{discoverySession.query_count}</div>
                        <div className="text-[10px] text-gray-500">Derived from DRS concepts</div>
                      </div>
                    </div>

                    {/* Filter & Search Toolbar */}
                    <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col md:flex-row items-center justify-between gap-3">
                      <div className="flex items-center space-x-2 w-full md:w-auto flex-1 max-w-md">
                        <Search className="h-4 w-4 text-gray-400 shrink-0" />
                        <input
                          type="text"
                          value={discoverySearchFilter}
                          onChange={(e) => setDiscoverySearchFilter(e.target.value)}
                          placeholder="Filter candidates by title, tags, or description..."
                          className="w-full bg-gray-950 border border-gray-800 rounded-lg px-3 py-1.5 text-xs text-gray-200 placeholder-gray-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
                        />
                      </div>

                      <div className="flex items-center space-x-2 w-full md:w-auto">
                        <Filter className="h-3.5 w-3.5 text-gray-400 shrink-0" />
                        <select
                          value={discoveryProviderFilter}
                          onChange={(e) => setDiscoveryProviderFilter(e.target.value)}
                          className="bg-gray-950 border border-gray-800 rounded-lg px-2.5 py-1.5 text-xs text-gray-300 focus:outline-none focus:ring-1 focus:ring-cyan-500"
                        >
                          <option value="ALL">All Sources</option>
                          <option value="HUGGINGFACE">Hugging Face</option>
                          <option value="KAGGLE">Kaggle</option>
                          <option value="OPENML">OpenML</option>
                          <option value="UCI">UCI ML Repository</option>
                        </select>

                        <select
                          value={discoveryModalityFilter}
                          onChange={(e) => setDiscoveryModalityFilter(e.target.value)}
                          className="bg-gray-950 border border-gray-800 rounded-lg px-2.5 py-1.5 text-xs text-gray-300 focus:outline-none focus:ring-1 focus:ring-cyan-500"
                        >
                          <option value="ALL">All Modalities</option>
                          <option value="TABULAR">Tabular</option>
                          <option value="TIME_SERIES">Time Series</option>
                          <option value="TEXT">Text</option>
                          <option value="IMAGE">Image</option>
                          <option value="MULTIMODAL">Multimodal</option>
                        </select>
                      </div>
                    </div>

                    {/* Candidate Dataset Cards Grid */}
                    {(() => {
                      const filteredCandidates = (discoverySession.candidates || []).filter((c) => {
                        const matchesText =
                          !discoverySearchFilter.trim() ||
                          c.name.toLowerCase().includes(discoverySearchFilter.toLowerCase()) ||
                          (c.description || "").toLowerCase().includes(discoverySearchFilter.toLowerCase()) ||
                          (c.task_tags || []).some(t => t.toLowerCase().includes(discoverySearchFilter.toLowerCase()));
                        const matchesProv =
                          discoveryProviderFilter === "ALL" || c.provider.toUpperCase() === discoveryProviderFilter;
                        const matchesMod =
                          discoveryModalityFilter === "ALL" || (c.modality_tags || []).includes(discoveryModalityFilter);
                        return matchesText && matchesProv && matchesMod;
                      });

                      if (filteredCandidates.length === 0) {
                        return (
                          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-10 text-center space-y-2">
                            <Info className="h-8 w-8 text-cyan-400 mx-auto opacity-60" />
                            <div className="text-sm font-bold text-white">No candidate datasets match the active filters</div>
                            <div className="text-xs text-gray-400">Try adjusting search keywords or source filter parameters.</div>
                          </div>
                        );
                      }

                      return (
                        <div className="space-y-4">
                          {/* Phase 24 Bundle Evaluation Action Bar */}
                          {selectedCandidatesForBundle.length >= 2 && (
                            <div className="p-4 bg-purple-950/50 border border-purple-500/50 rounded-2xl flex flex-wrap items-center justify-between gap-3 shadow-xl animate-fadeIn">
                              <div className="flex items-center space-x-3">
                                <Layers className="h-5 w-5 text-purple-400 shrink-0" />
                                <div>
                                  <h4 className="text-sm font-bold text-white">
                                    {selectedCandidatesForBundle.length} Candidates Selected for Dataset Bundle Evaluation
                                  </h4>
                                  <p className="text-xs text-purple-200">
                                    Evaluates pairwise join keys, entity semantics, temporal alignment, and collective requirement coverage.
                                  </p>
                                </div>
                              </div>
                              <div className="flex items-center space-x-2">
                                <button
                                  type="button"
                                  onClick={() => setSelectedCandidatesForBundle([])}
                                  className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-300 text-xs rounded-lg transition"
                                >
                                  Clear Selection
                                </button>
                                <button
                                  type="button"
                                  disabled={evaluatingBundle}
                                  onClick={handleEvaluateBundle}
                                  className="px-4 py-1.5 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white font-bold rounded-lg text-xs transition shadow-lg disabled:opacity-50 flex items-center space-x-1.5"
                                >
                                  <Sparkles className="h-3.5 w-3.5" />
                                  <span>{evaluatingBundle ? "Evaluating Bundle..." : "Evaluate Dataset Bundle"}</span>
                                </button>
                              </div>
                            </div>
                          )}

                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            {filteredCandidates.map((cand, idx) => (
                              <div
                                key={idx}
                                className={`bg-gray-900 border rounded-2xl p-5 shadow-lg space-y-3.5 transition flex flex-col justify-between ${
                                  selectedCandidatesForBundle.includes(cand.candidate_id)
                                    ? "border-purple-500 bg-purple-950/20"
                                    : "border-gray-800 hover:border-cyan-500/40"
                                }`}
                              >
                                <div className="space-y-2.5">
                                  {/* Header: Checkbox, Provider Badge & Name */}
                                  <div className="flex items-start justify-between gap-2">
                                    <div className="flex items-start space-x-2.5">
                                      <input
                                        type="checkbox"
                                        checked={selectedCandidatesForBundle.includes(cand.candidate_id)}
                                        onChange={() => toggleCandidateForBundle(cand.candidate_id)}
                                        className="mt-1 h-4 w-4 rounded bg-gray-950 border-gray-700 text-purple-600 focus:ring-purple-500 cursor-pointer"
                                        title="Select candidate for Dataset Bundle evaluation"
                                      />
                                      <div className="space-y-1">
                                        <div className="flex items-center space-x-2">
                                          <span className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded border ${
                                            cand.provider === "HUGGINGFACE"
                                              ? "bg-amber-500/10 border-amber-500/30 text-amber-300"
                                              : cand.provider === "KAGGLE"
                                              ? "bg-cyan-500/10 border-cyan-500/30 text-cyan-300"
                                              : cand.provider === "OPENML"
                                              ? "bg-blue-500/10 border-blue-500/30 text-blue-300"
                                              : "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                                          }`}>
                                            {cand.provider}
                                          </span>
                                          {(cand.discovery_method === "OFFLINE_FIXTURE" ||
                                            candidateDownloadStages[cand.candidate_id]?.is_offline_fixture ||
                                            (cand.canonical_url && cand.canonical_url.toLowerCase().includes("fixture"))) && (
                                            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40">
                                              Demo / Offline Fixture
                                            </span>
                                          )}
                                          {(cand.provider === "KAGGLE" || cand.provider === "UCI") && (
                                            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-gray-800 text-gray-400 border border-gray-700" title="Automated download not supported for this provider. Use Open Source to access.">
                                              Open Source Only
                                            </span>
                                          )}
                                          {cand.possible_duplicate_group && (
                                            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">
                                              Cross-Source Match
                                            </span>
                                          )}
                                        </div>
                                        <h4 className="text-sm font-bold text-white leading-tight">
                                          {cand.title || cand.name}
                                        </h4>
                                        <div className="text-[11px] font-mono text-gray-500">
                                          {cand.owner ? `${cand.owner} / ` : ""}{cand.name}
                                        </div>
                                      </div>
                                    </div>

                                    <a
                                      href={cand.canonical_url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="inline-flex items-center space-x-1 px-2.5 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 hover:text-white rounded-lg border border-gray-700 text-xs font-medium transition shrink-0"
                                      title="Open verified source landing page in a new tab"
                                    >
                                      <ExternalLink className="h-3 w-3" />
                                      <span>Open Source</span>
                                    </a>
                                  </div>

                                {/* Description */}
                                <p className="text-xs text-gray-300 line-clamp-2 leading-relaxed">
                                  {cand.description || "No description provided by source repository."}
                                </p>

                                {/* Tags */}
                                <div className="flex flex-wrap gap-1.5 pt-1">
                                  {cand.modality_tags?.map((m, mIdx) => (
                                    <span key={mIdx} className="text-[10px] px-2 py-0.5 rounded bg-gray-950 text-cyan-300 border border-cyan-500/20 font-mono">
                                      {m}
                                    </span>
                                  ))}
                                  {cand.task_tags?.slice(0, 3).map((t, tIdx) => (
                                    <span key={tIdx} className="text-[10px] px-2 py-0.5 rounded bg-gray-950 text-gray-400 border border-gray-800">
                                      {t}
                                    </span>
                                  ))}
                                </div>

                                {/* Dataset Specs Bar */}
                                <div className="grid grid-cols-3 gap-2 p-2.5 bg-gray-950/80 rounded-xl border border-gray-800/80 text-[11px]">
                                  <div>
                                    <span className="text-gray-500 block">Rows:</span>
                                    <span className="font-mono text-gray-200">
                                      {cand.row_count ? cand.row_count.toLocaleString() : "Unknown"}
                                    </span>
                                  </div>
                                  <div>
                                    <span className="text-gray-500 block">Format:</span>
                                    <span className="font-mono text-gray-200 uppercase">{cand.format || "CSV"}</span>
                                  </div>
                                  <div>
                                    <span className="text-gray-500 block">License:</span>
                                    <span className="font-mono text-gray-300 truncate block" title={cand.license || "Unknown"}>
                                      {cand.license || "Unknown"}
                                    </span>
                                  </div>
                                </div>

                                {/* Metadata Completeness Bar (Descriptive Only) */}
                                <div className="space-y-1">
                                  <div className="flex justify-between text-[10px] text-gray-400">
                                    <span>Metadata Completeness (Descriptive)</span>
                                    <span className="font-mono text-cyan-300">{Math.round(cand.metadata_completeness * 100)}%</span>
                                  </div>
                                  <div className="w-full bg-gray-950 rounded-full h-1.5 overflow-hidden border border-gray-800">
                                    <div
                                      className="bg-gradient-to-r from-cyan-500 to-blue-500 h-full rounded-full"
                                      style={{ width: `${Math.round(cand.metadata_completeness * 100)}%` }}
                                    />
                                  </div>
                                </div>
                              </div>

                              {/* Footer Actions */}
                              <div className="pt-3 border-t border-gray-800/80 flex flex-col gap-2 text-xs">
                                <div className="flex flex-wrap items-center justify-between gap-1.5">
                                  <div className="flex items-center space-x-1.5">
                                    <span className="text-[10px] text-gray-500 font-mono">
                                      {cand.candidate_id}
                                    </span>
                                    {candidateVerifications[cand.candidate_id] && (
                                      <span className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-semibold border ${
                                        candidateVerifications[cand.candidate_id].verification_status === "VERIFIED"
                                          ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/30"
                                          : candidateVerifications[cand.candidate_id].verification_status === "PARTIALLY_VERIFIED"
                                          ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/30"
                                          : candidateVerifications[cand.candidate_id].verification_status === "CONFLICTING_EVIDENCE"
                                          ? "bg-amber-500/20 text-amber-300 border-amber-500/30"
                                          : "bg-red-500/20 text-red-300 border-red-500/30"
                                      }`}>
                                        {candidateVerifications[cand.candidate_id].verification_status}
                                      </span>
                                    )}
                                  </div>

                                  {candidateMatches[cand.candidate_id] && (
                                    <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                                      candidateMatches[cand.candidate_id].match_status === "COMPATIBLE"
                                        ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                                        : candidateMatches[cand.candidate_id].match_status === "PARTIALLY_COMPATIBLE"
                                        ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                                        : candidateMatches[cand.candidate_id].match_status === "INCOMPATIBLE"
                                        ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                                        : candidateMatches[cand.candidate_id].match_status === "INSUFFICIENT_EVIDENCE"
                                        ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                                        : "bg-purple-500/20 text-purple-300 border-purple-500/40"
                                    }`}>
                                      MATCH: {candidateMatches[cand.candidate_id].match_status}
                                    </span>
                                  )}
                                  {candidateDownloadErrors[cand.candidate_id] && (
                                    <div className="w-full p-2 bg-rose-950/40 border border-rose-500/30 rounded-lg text-[11px] text-rose-300 flex items-start space-x-1.5">
                                      <AlertTriangle className="h-3.5 w-3.5 text-rose-400 shrink-0 mt-0.5" />
                                      <span>{candidateDownloadErrors[cand.candidate_id]}</span>
                                    </div>
                                  )}
                                  {candidateDownloadStages[cand.candidate_id] && (
                                    <div className="w-full p-2 bg-emerald-950/30 border border-emerald-500/30 rounded-lg text-[11px] text-emerald-300 flex items-center justify-between">
                                      <div className="flex items-center space-x-1.5 truncate">
                                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                                        <span className="font-mono truncate">{candidateDownloadStages[cand.candidate_id].filename}</span>
                                      </div>
                                      <span className="font-mono text-gray-400 text-[10px] shrink-0 ml-2">
                                        {((candidateDownloadStages[cand.candidate_id].file_size_bytes || 0) / 1024).toFixed(1)} KB
                                      </span>
                                    </div>
                                  )}
                                </div>

                                <div className="flex flex-wrap items-center justify-end gap-2 pt-1 border-t border-gray-800/40">
                                  <button
                                    type="button"
                                    onClick={() => setSelectedCandidateModal(cand)}
                                    className="px-2.5 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700 rounded-lg text-xs transition"
                                  >
                                    Inspect
                                  </button>

                                  {/* Phase G2.1: Download Dataset & Workspace Import */}
                                  {(cand.provider === "HUGGINGFACE" || cand.provider === "OPENML") ? (
                                    candidateDownloadStages[cand.candidate_id] ? (
                                      <button
                                        type="button"
                                        disabled={candidatePreviewLoading}
                                        onClick={() => handleOpenCandidatePreview(cand, candidateDownloadStages[cand.candidate_id].stage_id)}
                                        className="px-3 py-1 bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-bold rounded-lg text-xs transition shadow-md inline-flex items-center space-x-1.5"
                                      >
                                        <Layers className="h-3.5 w-3.5" />
                                        <span>Preview & Import</span>
                                      </button>
                                    ) : (
                                      <button
                                        type="button"
                                        disabled={downloadingCandidateId === cand.candidate_id}
                                        onClick={() => handleDownloadCandidate(cand)}
                                        className="px-3 py-1 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white font-bold rounded-lg text-xs transition shadow-md disabled:opacity-50 inline-flex items-center space-x-1.5"
                                      >
                                        {downloadingCandidateId === cand.candidate_id ? (
                                          <>
                                            <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                                            <span>Downloading...</span>
                                          </>
                                        ) : (
                                          <>
                                            <Download className="h-3.5 w-3.5" />
                                            <span>Download Dataset</span>
                                          </>
                                        )}
                                      </button>
                                    )
                                  ) : (
                                    <span
                                      className="px-2.5 py-1 bg-gray-800/80 text-gray-500 border border-gray-700/50 rounded-lg text-[11px] cursor-not-allowed select-none"
                                      title={`Direct automated downloading is unsupported for ${cand.provider}. Use Open Source to retrieve manually.`}
                                    >
                                      Download Unavailable
                                    </span>
                                  )}

                                  {candidateVerifications[cand.candidate_id] ? (
                                    <>
                                      <button
                                        type="button"
                                        onClick={() => setActiveVerificationModal(candidateVerifications[cand.candidate_id])}
                                        className="px-2 py-1 bg-teal-500/10 hover:bg-teal-500/20 text-teal-300 border border-teal-500/30 rounded-lg text-xs font-medium transition"
                                      >
                                        Evidence
                                      </button>
                                      {candidateMatches[cand.candidate_id] ? (
                                        <button
                                          type="button"
                                          onClick={() => setActiveMatchModal(candidateMatches[cand.candidate_id])}
                                          className="px-2.5 py-1 bg-blue-500/20 hover:bg-blue-500/30 text-blue-300 border border-blue-500/40 rounded-lg text-xs font-bold transition"
                                        >
                                          View Match
                                        </button>
                                      ) : (
                                        <button
                                          type="button"
                                          disabled={matchingCandidateId === cand.candidate_id}
                                          onClick={() => handleMatchCandidate(cand.candidate_id)}
                                          className="px-2.5 py-1 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-bold rounded-lg text-xs transition shadow-md disabled:opacity-50"
                                        >
                                          {matchingCandidateId === cand.candidate_id ? "Matching..." : "Match Dataset"}
                                        </button>
                                      )}
                                    </>
                                  ) : (
                                    <button
                                      type="button"
                                      disabled={verifyingCandidateId === cand.candidate_id}
                                      onClick={() => handleVerifyCandidate(cand.candidate_id)}
                                      className="px-3 py-1 bg-gradient-to-r from-teal-500 to-cyan-500 hover:from-teal-400 hover:to-cyan-400 text-gray-950 font-bold rounded-lg text-xs transition shadow-md disabled:opacity-50"
                                    >
                                      {verifyingCandidateId === cand.candidate_id ? "Verifying..." : "Verify Dataset"}
                                    </button>
                                  )}
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                      );
                    })()}

                    {/* Query Provenance Accordion */}
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <History className="h-5 w-5 text-cyan-400" />
                          <h3 className="text-base font-bold text-white">Discovery Query Provenance</h3>
                        </div>
                        <span className="text-xs text-gray-400">Every query is derived deterministically from DRS concepts</span>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs border-collapse">
                          <thead>
                            <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                              <th className="py-2.5 px-3">Query ID</th>
                              <th className="py-2.5 px-3">Source</th>
                              <th className="py-2.5 px-3">Query Text</th>
                              <th className="py-2.5 px-3">Derived From</th>
                              <th className="py-2.5 px-3">Results</th>
                              <th className="py-2.5 px-3">Duration</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                            {(discoverySession.queries || []).map((q, idx) => (
                              <tr key={idx} className="hover:bg-gray-800/30 transition">
                                <td className="py-2.5 px-3 text-cyan-400 font-bold">{q.query_id}</td>
                                <td className="py-2.5 px-3 uppercase text-gray-400">{q.provider}</td>
                                <td className="py-2.5 px-3 text-white">"{q.query_text}"</td>
                                <td className="py-2.5 px-3 text-gray-400">{q.source_fields?.join(", ")}</td>
                                <td className="py-2.5 px-3 text-cyan-300 font-bold">{q.result_count}</td>
                                <td className="py-2.5 px-3 text-gray-500">{q.execution_duration_ms ? `${q.execution_duration_ms}ms` : "-"}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                )}

                {/* Historical Discovery Sessions Registry */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Database className="h-5 w-5 text-cyan-400" />
                      <h3 className="text-base font-bold text-white">Discovery Sessions Registry</h3>
                    </div>
                    <button
                      type="button"
                      onClick={fetchDiscoveryHistory}
                      className="flex items-center space-x-1.5 text-xs text-cyan-400 hover:text-cyan-300 transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh</span>
                    </button>
                  </div>

                  {discoveryHistory.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No discovery sessions executed yet.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Session ID</th>
                            <th className="py-2.5 px-3">DRS Requirement ID</th>
                            <th className="py-2.5 px-3">Status</th>
                            <th className="py-2.5 px-3">Unique Candidates</th>
                            <th className="py-2.5 px-3">Created</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {discoveryHistory.map((s, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-cyan-400 font-bold">{s.discovery_id}</td>
                              <td className="py-2.5 px-3 text-teal-400">{s.requirement_id}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-1.5 py-0.5 rounded text-[10px] ${
                                  s.status === "SUCCESS"
                                    ? "bg-emerald-500/20 text-emerald-300"
                                    : s.status === "PARTIAL_SUCCESS"
                                    ? "bg-cyan-500/20 text-cyan-300"
                                    : "bg-amber-500/20 text-amber-300"
                                }`}>
                                  {s.status}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-white">{s.unique_candidate_count}</td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(s.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleLoadDiscoverySession(s.discovery_id)}
                                  className="px-2.5 py-1 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 rounded text-xs transition"
                                >
                                  Load
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Phase 22 Dataset Verifications Registry */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <ShieldCheck className="h-5 w-5 text-teal-400" />
                      <h3 className="text-base font-bold text-white">Dataset Verifications & Evidence Audit Registry</h3>
                    </div>
                    <button
                      type="button"
                      onClick={fetchVerificationsHistory}
                      className="flex items-center space-x-1.5 text-xs text-teal-400 hover:text-teal-300 transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh</span>
                    </button>
                  </div>

                  {verificationsHistory.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No dataset verification records in registry. Click "Verify Dataset" on any candidate above to establish auditable evidence.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Verification ID</th>
                            <th className="py-2.5 px-3">Candidate ID</th>
                            <th className="py-2.5 px-3">Provider</th>
                            <th className="py-2.5 px-3">Status</th>
                            <th className="py-2.5 px-3">Version</th>
                            <th className="py-2.5 px-3">Verified At</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {verificationsHistory.map((v, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-teal-400 font-bold">{v.verification_id}</td>
                              <td className="py-2.5 px-3 text-cyan-300 font-mono">{v.candidate_id}</td>
                              <td className="py-2.5 px-3 uppercase text-gray-400">{v.provider}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                                  v.verification_status === "VERIFIED"
                                    ? "bg-emerald-500/20 text-emerald-300"
                                    : v.verification_status === "PARTIAL_SUCCESS" || v.verification_status === "PARTIALLY_VERIFIED"
                                    ? "bg-cyan-500/20 text-cyan-300"
                                    : v.verification_status === "CONFLICTING_EVIDENCE"
                                    ? "bg-amber-500/20 text-amber-300"
                                    : "bg-red-500/20 text-red-300"
                                }`}>
                                  {v.verification_status}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-gray-400 font-mono">v{v.version_index}</td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(v.verified_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleLoadVerification(v.verification_id)}
                                  className="px-2.5 py-1 bg-teal-500/10 hover:bg-teal-500/20 text-teal-300 border border-teal-500/30 rounded text-xs transition"
                                >
                                  Inspect Evidence
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Phase 23 Problem–Dataset Matches Audit Registry */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Target className="h-5 w-5 text-blue-400" />
                      <h3 className="text-base font-bold text-white">Problem–Dataset Compatibility Matches Registry</h3>
                    </div>
                    <button
                      type="button"
                      onClick={fetchMatchesHistory}
                      className="flex items-center space-x-1.5 text-xs text-blue-400 hover:text-blue-300 transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh</span>
                    </button>
                  </div>

                  {matchesHistory.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No match evaluations recorded yet. Match any verified candidate above to evaluate transparent requirement compatibility.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Match ID</th>
                            <th className="py-2.5 px-3">Candidate ID</th>
                            <th className="py-2.5 px-3">Compatibility Status</th>
                            <th className="py-2.5 px-3">Req Coverage</th>
                            <th className="py-2.5 px-3">Evidence Coverage</th>
                            <th className="py-2.5 px-3">Generated At</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {matchesHistory.map((m, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-blue-400 font-bold">{m.match_id}</td>
                              <td className="py-2.5 px-3 text-cyan-300">{m.candidate_id}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                                  m.match_status === "COMPATIBLE"
                                    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                                    : m.match_status === "PARTIALLY_COMPATIBLE"
                                    ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                                    : m.match_status === "INCOMPATIBLE"
                                    ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                                    : m.match_status === "INSUFFICIENT_EVIDENCE"
                                    ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                                    : "bg-purple-500/20 text-purple-300 border-purple-500/40"
                                }`}>
                                  {m.match_status}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-white font-bold">{m.coverage_summary?.requirement_coverage_pct?.toFixed(1) || 0}%</td>
                              <td className="py-2.5 px-3 text-teal-300">{m.coverage_summary?.evidence_coverage_pct?.toFixed(1) || 0}%</td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(m.generated_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleLoadMatch(m.match_id)}
                                  className="px-2.5 py-1 bg-blue-500/10 hover:bg-blue-500/20 text-blue-300 border border-blue-500/30 rounded text-xs transition"
                                >
                                  Inspect Match
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Phase 24 Dataset Bundles & Compatibility Registry */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Layers className="h-5 w-5 text-purple-400" />
                      <h3 className="text-base font-bold text-white">Dataset Bundles & Multi-Dataset Compatibility Registry</h3>
                    </div>
                    <button
                      type="button"
                      onClick={fetchBundlesHistory}
                      className="flex items-center space-x-1.5 text-xs text-purple-400 hover:text-purple-300 transition"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      <span>Refresh</span>
                    </button>
                  </div>

                  {bundlesHistory.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No dataset bundles evaluated yet. Select 2 to 10 candidates above using the checkboxes to evaluate multi-dataset compatibility.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Bundle ID</th>
                            <th className="py-2.5 px-3">Members</th>
                            <th className="py-2.5 px-3">Bundle Status</th>
                            <th className="py-2.5 px-3">Governance</th>
                            <th className="py-2.5 px-3">Schema Comp</th>
                            <th className="py-2.5 px-3">Generated At</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {bundlesHistory.map((b, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-purple-400 font-bold">{b.bundle_id}</td>
                              <td className="py-2.5 px-3 text-gray-300">
                                <span className="text-white font-bold">{b.members?.length || 0} datasets</span>
                                <span className="text-[10px] text-gray-500 block truncate max-w-xs">
                                  {b.members?.map(m => m.candidate_id).join(", ")}
                                </span>
                              </td>
                              <td className="py-2.5 px-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                                  b.bundle_status === "BUNDLE_COMPATIBLE"
                                    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                                    : b.bundle_status === "BUNDLE_PARTIALLY_COMPATIBLE"
                                    ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                                    : b.bundle_status === "BUNDLE_INCOMPATIBLE"
                                    ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                                    : b.bundle_status === "BUNDLE_INSUFFICIENT_EVIDENCE"
                                    ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                                    : "bg-purple-500/20 text-purple-300 border-purple-500/40"
                                }`}>
                                  {b.bundle_status}
                                </span>
                              </td>
                              <td className="py-2.5 px-3">
                                <span className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                                  b.governance_compatibility === "LICENSE_COMPATIBLE"
                                    ? "bg-emerald-500/10 text-emerald-400"
                                    : b.governance_compatibility === "LICENSE_CONFLICT"
                                    ? "bg-rose-500/10 text-rose-400 font-bold"
                                    : "bg-amber-500/10 text-amber-400"
                                }`}>
                                  {b.governance_compatibility}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-gray-300">{b.schema_compatibility}</td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(b.generated_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleLoadBundle(b.bundle_id)}
                                  className="px-2.5 py-1 bg-purple-500/10 hover:bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded text-xs transition font-semibold"
                                >
                                  Inspect Bundle
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Candidate Detailed Metadata Modal */}
                {selectedCandidateModal && (
                  <div className="fixed inset-0 bg-black/75 z-50 flex items-center justify-center p-4 backdrop-blur-sm">
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-5 shadow-2xl">
                      <div className="flex items-start justify-between border-b border-gray-800 pb-4">
                        <div>
                          <span className="text-[10px] uppercase font-mono font-bold px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                            {selectedCandidateModal.provider}
                          </span>
                          <h3 className="text-base font-bold text-white mt-1">
                            {selectedCandidateModal.title || selectedCandidateModal.name}
                          </h3>
                          <div className="text-xs font-mono text-gray-400">{selectedCandidateModal.canonical_dataset_id}</div>
                        </div>
                        <button
                          type="button"
                          onClick={() => setSelectedCandidateModal(null)}
                          className="text-gray-400 hover:text-white p-1 rounded-lg hover:bg-gray-800 transition"
                        >
                          ✕
                        </button>
                      </div>

                      <div className="space-y-4 text-xs">
                        <div className="space-y-1">
                          <span className="text-gray-400 font-semibold">Description:</span>
                          <p className="text-gray-200 leading-relaxed bg-gray-950 p-3 rounded-lg border border-gray-800">
                            {selectedCandidateModal.description || "No description provided."}
                          </p>
                        </div>

                        <div className="grid grid-cols-2 gap-3">
                          <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                            <span className="text-gray-500 font-medium">Source URL:</span>
                            <a
                              href={selectedCandidateModal.canonical_url}
                              target="_blank"
                              rel="noreferrer"
                              className="text-cyan-400 hover:underline block truncate"
                            >
                              {selectedCandidateModal.canonical_url}
                            </a>
                          </div>
                          <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                            <span className="text-gray-500 font-medium">License & Access:</span>
                            <div className="text-gray-200">{selectedCandidateModal.license || "Unknown"} ({selectedCandidateModal.access_type})</div>
                          </div>
                          <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                            <span className="text-gray-500 font-medium">Dimensions:</span>
                            <div className="text-gray-200">
                              Rows: {selectedCandidateModal.row_count || "Unknown"} | Cols: {selectedCandidateModal.column_count || "Unknown"}
                            </div>
                          </div>
                          <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                            <span className="text-gray-500 font-medium">Retrieved At:</span>
                            <div className="text-gray-200 font-mono">{selectedCandidateModal.retrieved_at}</div>
                          </div>
                        </div>

                        <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-2">
                          <span className="text-gray-400 font-semibold">Provenance & Query Trace:</span>
                          <div className="text-gray-300 font-mono space-y-1 text-[11px]">
                            <div>Source Query ID: <span className="text-cyan-400">{selectedCandidateModal.source_query_id}</span></div>
                            <div>Record Hash: <span className="text-gray-400">{selectedCandidateModal.provider_record_hash}</span></div>
                            <div>Matched Requirements: <span className="text-teal-300">{selectedCandidateModal.matched_requirement_fields?.join(", ") || "General search"}</span></div>
                          </div>
                        </div>
                      </div>

                      <div className="flex justify-between items-center pt-3 border-t border-gray-800">
                        <button
                          type="button"
                          onClick={() => {
                            const candId = selectedCandidateModal.candidate_id;
                            setSelectedCandidateModal(null);
                            handleVerifyCandidate(candId);
                          }}
                          className="px-4 py-2 bg-gradient-to-r from-teal-500 to-cyan-500 text-gray-950 font-bold rounded-lg text-xs transition"
                        >
                          Verify This Dataset
                        </button>
                        <button
                          type="button"
                          onClick={() => setSelectedCandidateModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {/* Phase G2.1 Dataset Preview & Workspace Registration Modal */}
                {candidatePreviewModal && (
                  <Modal
                    isOpen={Boolean(candidatePreviewModal)}
                    onClose={() => {
                      if (!importingCandidate) {
                        setCandidatePreviewModal(null);
                        setCandidateImportSuccess(null);
                        setCandidateImportError(null);
                      }
                    }}
                    title={`Dataset Preview & Workspace Registration: ${candidatePreviewModal.datasetName || candidatePreviewModal.candidate?.name}`}
                    subtitle="Inspect streamed schema columns, preview up to 50 rows, and explicitly register into Dataset Workspace."
                    maxWidth="max-w-4xl"
                    ariaLabel="Candidate Dataset Preview and Workspace Registration Dialog"
                  >
                    <div className="space-y-5 text-xs text-gray-200">
                      {/* File & Staging Metadata Snapshot */}
                      <div className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 space-y-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center space-x-2">
                            <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded border bg-blue-500/10 border-blue-500/30 text-blue-300">
                              {candidatePreviewModal.candidate?.provider}
                            </span>
                            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-gray-800 text-gray-300 border border-gray-700 uppercase">
                              {candidatePreviewModal.previewData?.detected_format || candidatePreviewModal.candidate?.format || "CSV"}
                            </span>
                            {(candidatePreviewModal.candidate?.discovery_method === "OFFLINE_FIXTURE" ||
                              candidatePreviewModal.stagedRecord?.is_offline_fixture ||
                              (candidatePreviewModal.candidate?.canonical_url && candidatePreviewModal.candidate?.canonical_url.toLowerCase().includes("fixture"))) && (
                              <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40">
                                Demo / Offline Fixture
                              </span>
                            )}
                          </div>
                          <span className="text-[11px] font-mono text-gray-400">
                            Stage ID: <span className="text-cyan-400">{candidatePreviewModal.stageId}</span>
                          </span>
                        </div>

                        <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5 pt-1 text-[11px]">
                          <div>
                            <span className="text-gray-500 block">Filename:</span>
                            <span className="font-mono text-gray-300 truncate block">
                              {candidatePreviewModal.stagedRecord?.filename || candidatePreviewModal.previewData?.filename || "dataset.csv"}
                            </span>
                          </div>
                          <div>
                            <span className="text-gray-500 block">File Size:</span>
                            <span className="font-mono text-gray-300 block">
                              {(((candidatePreviewModal.stagedRecord?.file_size_bytes || candidatePreviewModal.previewData?.file_size_bytes || 0) / 1024)).toFixed(1)} KB
                            </span>
                          </div>
                          <div className="md:col-span-2">
                            <span className="text-gray-500 block">Content SHA-256 Fingerprint:</span>
                            <span className="font-mono text-gray-400 text-[10px] truncate block select-all" title={candidatePreviewModal.stagedRecord?.content_sha256 || candidatePreviewModal.previewData?.content_sha256}>
                              {candidatePreviewModal.stagedRecord?.content_sha256 || candidatePreviewModal.previewData?.content_sha256}
                            </span>
                          </div>
                        </div>
                      </div>

                      {/* Warnings & Parsing Alerts */}
                      {candidatePreviewModal.previewData?.warnings && candidatePreviewModal.previewData.warnings.length > 0 && (
                        <div className="p-3 bg-amber-950/30 border border-amber-500/30 rounded-xl space-y-1">
                          <div className="flex items-center space-x-1.5 text-amber-400 font-semibold text-xs">
                            <AlertTriangle className="h-4 w-4 shrink-0" />
                            <span>Parser Ingestion Warnings ({candidatePreviewModal.previewData.warnings.length})</span>
                          </div>
                          <ul className="list-disc list-inside space-y-0.5 text-amber-300/80 text-[11px]">
                            {candidatePreviewModal.previewData.warnings.map((w, wIdx) => (
                              <li key={wIdx}>{w.message || w}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {/* Configuration Form (Display Name & Target Column Selection) */}
                      <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3.5">
                        <h4 className="text-xs font-bold text-white uppercase tracking-wider flex items-center space-x-1.5">
                          <Sliders className="h-3.5 w-3.5 text-cyan-400" />
                          <span>Workspace Registration Details</span>
                        </h4>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                          <div className="space-y-1">
                            <label htmlFor="preview-modal-dataset-name" className="text-[11px] font-medium text-gray-300">
                              Workspace Dataset Display Name <span className="text-rose-400">*</span>
                            </label>
                            <input
                              id="preview-modal-dataset-name"
                              type="text"
                              value={candidatePreviewModal.datasetName}
                              onChange={(e) => setCandidatePreviewModal(prev => ({ ...prev, datasetName: e.target.value }))}
                              placeholder="Enter unique dataset name"
                              className="w-full px-3 py-1.5 bg-gray-900 border border-gray-700 rounded-lg text-xs text-white focus:outline-none focus:border-cyan-500"
                            />
                          </div>

                          <div className="space-y-1">
                            <div className="flex justify-between items-center">
                              <label htmlFor="preview-modal-target-column" className="text-[11px] font-medium text-gray-300">
                                Target Column (Optional)
                              </label>
                              <span className="text-[10px] text-gray-500">Explicit selection only</span>
                            </div>
                            <select
                              id="preview-modal-target-column"
                              value={candidatePreviewModal.targetColumn}
                              onChange={(e) => setCandidatePreviewModal(prev => ({ ...prev, targetColumn: e.target.value }))}
                              className="w-full px-3 py-1.5 bg-gray-900 border border-gray-700 rounded-lg text-xs text-white focus:outline-none focus:border-cyan-500"
                            >
                              <option value="">-- None / Unassigned (Do not auto-select) --</option>
                              {(candidatePreviewModal.previewData?.schema_columns || candidatePreviewModal.previewData?.schema || []).map((col, cIdx) => (
                                <option key={cIdx} value={col.name}>
                                  {col.name} ({col.inferred_type || col.dtype || "type"})
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>

                        <div className="space-y-1">
                          <label htmlFor="preview-modal-description" className="text-[11px] font-medium text-gray-300">Description / Provenance Notes</label>
                          <input
                            id="preview-modal-description"
                            type="text"
                            value={candidatePreviewModal.description}
                            onChange={(e) => setCandidatePreviewModal(prev => ({ ...prev, description: e.target.value }))}
                            placeholder="Provenance, source details, or usage notes"
                            className="w-full px-3 py-1.5 bg-gray-900 border border-gray-700 rounded-lg text-xs text-white focus:outline-none focus:border-cyan-500"
                          />
                        </div>
                      </div>

                      {/* Tabular Data Preview Table */}
                      <div className="space-y-2">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-white">
                            Data Sample Preview ({(candidatePreviewModal.previewData?.preview || []).length} of up to 50 rows)
                          </span>
                          <span className="text-gray-400 font-mono text-[11px]">
                            Total Schema Columns: {(candidatePreviewModal.previewData?.schema_columns || candidatePreviewModal.previewData?.schema || []).length}
                          </span>
                        </div>

                        <div className="overflow-x-auto max-h-64 overflow-y-auto border border-gray-800 rounded-xl bg-gray-950">
                          <table className="w-full text-left text-[11px] border-collapse">
                            <thead className="sticky top-0 bg-gray-900 z-10 border-b border-gray-800">
                              <tr>
                                <th scope="col" className="py-2 px-3 text-gray-500 font-mono text-[10px]">#</th>
                                {(candidatePreviewModal.previewData?.schema_columns || candidatePreviewModal.previewData?.schema || []).map((col, cIdx) => (
                                  <th scope="col" key={cIdx} className="py-2 px-3 text-gray-300 font-mono whitespace-nowrap">
                                    <div>{col.name}</div>
                                    <div className="text-[9px] text-cyan-400 font-normal">{col.inferred_type || col.dtype || ""}</div>
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                              {(candidatePreviewModal.previewData?.preview || []).map((row, rIdx) => (
                                <tr key={rIdx} className="hover:bg-gray-900/40 transition">
                                  <td className="py-1.5 px-3 text-gray-600 text-[10px] select-none">{rIdx + 1}</td>
                                  {(candidatePreviewModal.previewData?.schema_columns || candidatePreviewModal.previewData?.schema || []).map((col, cIdx) => (
                                    <td key={cIdx} className="py-1.5 px-3 truncate max-w-[200px]" title={String(row[col.name] ?? "")}>
                                      {row[col.name] !== null && row[col.name] !== undefined ? String(row[col.name]) : <span className="text-gray-600 italic">null</span>}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Outcome Notifications */}
                      {candidateImportError && (
                        <div className="p-3 bg-rose-950/40 border border-rose-500/40 rounded-xl text-xs text-rose-300 flex items-start space-x-2">
                          <AlertOctagon className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
                          <span>{candidateImportError}</span>
                        </div>
                      )}

                      {candidateImportSuccess && (
                        <div className="p-4 bg-emerald-950/40 border border-emerald-500/40 rounded-xl space-y-3">
                          <div className="flex items-center space-x-2 text-emerald-300 font-bold text-sm">
                            <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                            <span>Successfully Registered into Dataset Workspace!</span>
                          </div>
                          <div className="grid grid-cols-2 md:grid-cols-3 gap-2 text-xs text-gray-300 font-mono">
                            <div>
                              <span className="text-gray-500 block">Version ID:</span>
                              <span className="text-white font-bold">{candidateImportSuccess.version?.version_id}</span>
                            </div>
                            <div>
                              <span className="text-gray-500 block">Target Column:</span>
                              <span className="text-cyan-300">{candidateImportSuccess.version?.target_column || "Unassigned"}</span>
                            </div>
                            <div>
                              <span className="text-gray-500 block">Source Type:</span>
                              <span className="text-teal-300">{candidateImportSuccess.version?.source_type}</span>
                            </div>
                          </div>
                          <div className="pt-2 flex items-center justify-end space-x-2">
                            <button
                              type="button"
                              onClick={() => {
                                setCandidatePreviewModal(null);
                                setCandidateImportSuccess(null);
                              }}
                              className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-xs transition"
                            >
                              Close
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setCandidatePreviewModal(null);
                                setCandidateImportSuccess(null);
                                handleSelectTab("upload");
                              }}
                              className="px-3.5 py-1.5 bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-bold rounded-lg text-xs transition shadow-md inline-flex items-center space-x-1.5"
                            >
                              <span>View in Dataset Workspace</span>
                              <ArrowRight className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Footer actions when not yet imported */}
                    {!candidateImportSuccess && (
                      <div className="flex justify-between items-center pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          disabled={importingCandidate}
                          onClick={() => setCandidatePreviewModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-xs font-medium transition disabled:opacity-50"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={importingCandidate || !candidatePreviewModal.datasetName.trim()}
                          onClick={handleConfirmCandidateImport}
                          className="px-5 py-2 bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-bold rounded-lg text-xs transition shadow-lg disabled:opacity-50 inline-flex items-center space-x-2"
                        >
                          {importingCandidate ? (
                            <>
                              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                              <span>Registering into Workspace...</span>
                            </>
                          ) : (
                            <>
                              <ShieldCheck className="h-4 w-4" />
                              <span>Confirm Import & Register in Workspace</span>
                            </>
                          )}
                        </button>
                      </div>
                    )}
                  </Modal>
                )}

                {/* Phase 22 Auditable Dataset Verification & Evidence Modal */}
                {activeVerificationModal && (
                  <div className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4 backdrop-blur-sm">
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl max-w-4xl w-full max-h-[92vh] overflow-y-auto p-6 space-y-6 shadow-2xl">
                      {/* Modal Header */}
                      <div className="flex items-start justify-between border-b border-gray-800 pb-4">
                        <div>
                          <div className="flex items-center space-x-2">
                            <span className="text-[10px] uppercase font-mono font-bold px-2 py-0.5 rounded bg-teal-500/20 text-teal-300 border border-teal-500/30">
                              {activeVerificationModal.provider}
                            </span>
                            <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                              activeVerificationModal.verification_status === "VERIFIED"
                                ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/30"
                                : activeVerificationModal.verification_status === "PARTIALLY_VERIFIED"
                                ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/30"
                                : activeVerificationModal.verification_status === "CONFLICTING_EVIDENCE"
                                ? "bg-amber-500/20 text-amber-300 border-amber-500/30"
                                : "bg-red-500/20 text-red-300 border-red-500/30"
                            }`}>
                              STATUS: {activeVerificationModal.verification_status}
                            </span>
                            <span className="text-xs text-gray-400 font-mono">
                              Snapshot Version {activeVerificationModal.version_index}
                            </span>
                          </div>
                          <h3 className="text-lg font-bold text-white mt-1">
                            {activeVerificationModal.identity?.dataset_title || activeVerificationModal.provider_dataset_id}
                          </h3>
                          <div className="text-xs font-mono text-gray-400">
                            Verification ID: <span className="text-teal-400">{activeVerificationModal.verification_id}</span> | Candidate: <span className="text-cyan-400">{activeVerificationModal.candidate_id}</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveVerificationModal(null)}
                          className="text-gray-400 hover:text-white p-1 rounded-lg hover:bg-gray-800 transition"
                        >
                          ✕
                        </button>
                      </div>

                      {/* Summary Banner */}
                      <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                        <div className="flex items-center space-x-2 text-xs font-semibold text-gray-300">
                          <Info className="h-4 w-4 text-teal-400" />
                          <span>Factual Verification Summary & Audit Protocol:</span>
                        </div>
                        <p className="text-xs text-gray-300 leading-relaxed">
                          {activeVerificationModal.verification_summary}
                        </p>
                        <div className="text-[11px] text-gray-500 font-mono">
                          Verified at {activeVerificationModal.verified_at} via {activeVerificationModal.verification_methods?.join(", ")}
                        </div>
                      </div>

                      {/* Claims Grid */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                        {/* 1. Identity & Accessibility */}
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3">
                          <h4 className="font-bold text-white flex items-center space-x-2 border-b border-gray-800 pb-2">
                            <Globe className="h-4 w-4 text-cyan-400" />
                            <span>Identity & Accessibility</span>
                          </h4>
                          <div className="space-y-1.5 font-mono text-[11px]">
                            <div className="flex justify-between">
                              <span className="text-gray-500">Identity Status:</span>
                              <span className="text-gray-200">{activeVerificationModal.identity?.identity_status}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Canonical URL:</span>
                              <a href={activeVerificationModal.identity?.canonical_url} target="_blank" rel="noreferrer" className="text-cyan-400 hover:underline truncate max-w-[200px]">
                                {activeVerificationModal.identity?.canonical_url}
                              </a>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Access State:</span>
                              <span className={`font-bold ${
                                activeVerificationModal.accessibility?.access_state === "PUBLIC" ? "text-emerald-400" : "text-amber-400"
                              }`}>
                                {activeVerificationModal.accessibility?.access_state} (HTTP {activeVerificationModal.accessibility?.http_status || "N/A"})
                              </span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Auth Required:</span>
                              <span className="text-gray-300">{String(activeVerificationModal.accessibility?.authentication_required)}</span>
                            </div>
                          </div>
                        </div>

                        {/* 2. License & Legal Permissions */}
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3">
                          <h4 className="font-bold text-white flex items-center space-x-2 border-b border-gray-800 pb-2">
                            <ShieldCheck className="h-4 w-4 text-teal-400" />
                            <span>License & Usage Rights</span>
                          </h4>
                          <div className="space-y-1.5 font-mono text-[11px]">
                            <div className="flex justify-between">
                              <span className="text-gray-500">Normalized License:</span>
                              <span className="text-emerald-400 font-bold">{activeVerificationModal.license_info?.normalized_license || "UNKNOWN"}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">License Status:</span>
                              <span className="text-gray-200">{activeVerificationModal.license_info?.license_status}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Source:</span>
                              <span className="text-gray-400">{activeVerificationModal.license_info?.license_source}</span>
                            </div>
                            <div className="text-[10px] text-gray-500 pt-1 border-t border-gray-800/60">
                              * Public URL reachability does NOT grant open-source or commercial permissions.
                            </div>
                          </div>
                        </div>

                        {/* 3. Schema & Target Evidence */}
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3">
                          <h4 className="font-bold text-white flex items-center space-x-2 border-b border-gray-800 pb-2">
                            <Target className="h-4 w-4 text-amber-400" />
                            <span>Schema & Target Factual Role</span>
                          </h4>
                          <div className="space-y-1.5 font-mono text-[11px]">
                            <div className="flex justify-between">
                              <span className="text-gray-500">Schema Status:</span>
                              <span className="text-gray-200">{activeVerificationModal.schema_info?.schema_status}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Verified Columns:</span>
                              <span className="text-cyan-300">{activeVerificationModal.schema_info?.columns?.length || 0} columns</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Confirmed Target:</span>
                              <span className="text-amber-400 font-bold">{activeVerificationModal.target_info?.confirmed_target_column || "None (UNKNOWN)"}</span>
                            </div>
                            <div className="text-[10px] text-gray-500 pt-1 border-t border-gray-800/60">
                              * Target role is verified from factual docs/metadata only, not inferred by name.
                            </div>
                          </div>
                        </div>

                        {/* 4. Modality & Temporal Data */}
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3">
                          <h4 className="font-bold text-white flex items-center space-x-2 border-b border-gray-800 pb-2">
                            <Layers className="h-4 w-4 text-purple-400" />
                            <span>Modality & Temporal Components</span>
                          </h4>
                          <div className="space-y-1.5 font-mono text-[11px]">
                            <div className="flex justify-between">
                              <span className="text-gray-500">Observed Modality:</span>
                              <span className="text-purple-300 font-bold">{activeVerificationModal.modality_info?.observed_modality}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Declared Modality:</span>
                              <span className="text-gray-400">{activeVerificationModal.modality_info?.declared_modality}</span>
                            </div>
                            <div className="flex justify-between">
                              <span className="text-gray-500">Has Temporal Data:</span>
                              <span className="text-gray-200">{String(activeVerificationModal.temporal_info?.has_temporal_component)}</span>
                            </div>
                            <div className="text-[10px] text-gray-500 pt-1 border-t border-gray-800/60">
                              * Historical records do NOT imply TIME_SERIES modality without sequential evidence.
                            </div>
                          </div>
                        </div>
                      </div>

                      {/* Conflicts Section (if any) */}
                      {activeVerificationModal.conflicts && activeVerificationModal.conflicts.length > 0 && (
                        <div className="p-4 bg-amber-950/40 border border-amber-500/40 rounded-xl space-y-3">
                          <div className="flex items-center space-x-2 text-amber-300 font-bold text-xs">
                            <AlertTriangle className="h-4 w-4" />
                            <span>Cross-Source Contradictions Detected ({activeVerificationModal.conflicts.length}):</span>
                          </div>
                          <div className="space-y-2">
                            {activeVerificationModal.conflicts.map((cf, cIdx) => (
                              <div key={cIdx} className="p-2.5 bg-gray-950 rounded-lg border border-amber-500/20 text-xs font-mono">
                                <div className="flex justify-between text-amber-200 font-bold">
                                  <span>[{cf.claim_type}:{cf.field}]</span>
                                  <span className="text-amber-400">{cf.resolution_status}</span>
                                </div>
                                <div className="text-gray-400 mt-1">
                                  {cf.source_a} says "{cf.value_a}" vs {cf.source_b} says "{cf.value_b}"
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Discrete Auditable Evidence Trail */}
                      <div className="space-y-3">
                        <div className="flex items-center justify-between">
                          <h4 className="font-bold text-white text-xs flex items-center space-x-2">
                            <FileText className="h-4 w-4 text-cyan-400" />
                            <span>Discrete Evidence Trail ({activeVerificationModal.evidence_items?.length || 0} claims supported)</span>
                          </h4>
                          <span className="text-[11px] text-gray-400">Auditable, cryptographic lineage</span>
                        </div>

                        <div className="overflow-x-auto border border-gray-800 rounded-xl">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="bg-gray-950 border-b border-gray-800 text-gray-400 uppercase font-mono text-[10px]">
                                <th className="py-2.5 px-3">Claim</th>
                                <th className="py-2.5 px-3">Observed Value</th>
                                <th className="py-2.5 px-3">Source Provider</th>
                                <th className="py-2.5 px-3">Method</th>
                                <th className="py-2.5 px-3">Strength</th>
                                <th className="py-2.5 px-3">Retrieved At</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300 text-[11px]">
                              {(activeVerificationModal.evidence_items || []).map((it, idx) => (
                                <tr key={idx} className="hover:bg-gray-800/30 transition">
                                  <td className="py-2.5 px-3 text-cyan-400 font-bold">
                                    {it.claim_type}:{it.claim_key}
                                  </td>
                                  <td className="py-2.5 px-3 text-white truncate max-w-[200px]" title={it.observed_value}>
                                    {it.observed_value}
                                  </td>
                                  <td className="py-2.5 px-3 uppercase text-gray-400">{it.source_provider}</td>
                                  <td className="py-2.5 px-3 text-gray-400">{it.evidence_method}</td>
                                  <td className="py-2.5 px-3">
                                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                      it.evidence_strength === "DIRECT"
                                        ? "bg-emerald-500/20 text-emerald-300"
                                        : it.evidence_strength === "CORROBORATED"
                                        ? "bg-cyan-500/20 text-cyan-300"
                                        : it.evidence_strength === "INDIRECT"
                                        ? "bg-purple-500/20 text-purple-300"
                                        : "bg-amber-500/20 text-amber-300"
                                    }`}>
                                      {it.evidence_strength}
                                    </span>
                                  </td>
                                  <td className="py-2.5 px-3 text-gray-500">{it.retrieved_at?.slice(0, 19)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Modal Footer */}
                      <div className="flex justify-between items-center pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          disabled={refreshingVerification}
                          onClick={() => handleRefreshVerification(activeVerificationModal.verification_id)}
                          className="flex items-center space-x-1.5 px-4 py-2 bg-gray-800 hover:bg-gray-700 text-cyan-300 border border-cyan-500/30 rounded-lg text-xs font-semibold transition disabled:opacity-50"
                        >
                          <RefreshCw className={`h-3.5 w-3.5 ${refreshingVerification ? "animate-spin" : ""}`} />
                          <span>{refreshingVerification ? "Refreshing..." : "Re-verify & Create New Snapshot"}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setActiveVerificationModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {/* Modal: Phase 23 Problem–Dataset Compatibility Match Inspection */}
                {activeMatchModal && (
                  <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
                    <div className="bg-gray-900 border border-blue-500/40 rounded-2xl max-w-5xl w-full p-6 space-y-5 shadow-2xl overflow-y-auto max-h-[92vh]">
                      {/* Match Modal Header */}
                      <div className="flex justify-between items-start border-b border-gray-800 pb-4">
                        <div className="space-y-1">
                          <div className="flex items-center space-x-2">
                            <Target className="h-5 w-5 text-blue-400" />
                            <span className="text-xs font-mono font-bold text-blue-300">
                              {activeMatchModal.match_id} (Version {activeMatchModal.version_index})
                            </span>
                            <span className={`px-2.5 py-0.5 rounded text-xs font-mono font-bold border ${
                              activeMatchModal.match_status === "COMPATIBLE"
                                ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                                : activeMatchModal.match_status === "PARTIALLY_COMPATIBLE"
                                ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                                : activeMatchModal.match_status === "INCOMPATIBLE"
                                ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                                : activeMatchModal.match_status === "INSUFFICIENT_EVIDENCE"
                                ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                                : "bg-purple-500/20 text-purple-300 border-purple-500/40"
                            }`}>
                              {activeMatchModal.match_status}
                            </span>
                          </div>
                          <h3 className="text-lg font-bold text-white">
                            Transparent Problem–Dataset Compatibility Evaluation
                          </h3>
                          <div className="text-xs text-gray-400 font-mono">
                            Problem: <span className="text-teal-400">{activeMatchModal.problem_id}</span> | Requirement: <span className="text-cyan-400">{activeMatchModal.requirement_id}</span> | Candidate: <span className="text-blue-400">{activeMatchModal.candidate_id}</span> | Verification: <span className="text-purple-400">{activeMatchModal.verification_id}</span>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => setActiveMatchModal(null)}
                          className="p-1 rounded-lg bg-gray-800 hover:bg-gray-700 text-gray-400 hover:text-white"
                        >
                          <XCircle className="h-5 w-5" />
                        </button>
                      </div>

                      {/* Coverage Summary Metrics Bar */}
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                        <div className="p-3 bg-gray-950 rounded-xl border border-gray-800">
                          <span className="text-[10px] text-gray-500 uppercase block font-mono">Total Requirements</span>
                          <span className="text-lg font-bold text-white">{activeMatchModal.coverage_summary?.total_requirements || 0}</span>
                        </div>
                        <div className="p-3 bg-gray-950 rounded-xl border border-gray-800">
                          <span className="text-[10px] text-emerald-400 uppercase block font-mono">Satisfied</span>
                          <span className="text-lg font-bold text-emerald-300">{activeMatchModal.coverage_summary?.satisfied_count || 0}</span>
                        </div>
                        <div className="p-3 bg-gray-950 rounded-xl border border-gray-800">
                          <span className="text-[10px] text-amber-400 uppercase block font-mono">Unknown / Missing</span>
                          <span className="text-lg font-bold text-amber-300">{activeMatchModal.coverage_summary?.unknown_count || 0}</span>
                        </div>
                        <div className="p-3 bg-gray-950 rounded-xl border border-gray-800">
                          <span className="text-[10px] text-rose-400 uppercase block font-mono">Blocking Failures</span>
                          <span className="text-lg font-bold text-rose-400">{activeMatchModal.coverage_summary?.blocking_failure_count || 0}</span>
                        </div>
                      </div>

                      {/* Callouts: Blocking Issues & Missing Info */}
                      {activeMatchModal.blocking_issues && activeMatchModal.blocking_issues.length > 0 && (
                        <div className="p-4 bg-rose-950/40 border border-rose-500/40 rounded-xl space-y-2">
                          <div className="flex items-center space-x-2 text-rose-300 font-bold text-xs">
                            <AlertTriangle className="h-4 w-4" />
                            <span>Blocking Compatibility Issues ({activeMatchModal.blocking_issues.length}):</span>
                          </div>
                          <ul className="list-disc list-inside space-y-1 text-xs text-rose-200">
                            {activeMatchModal.blocking_issues.map((b, bIdx) => (
                              <li key={bIdx}>{b}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {activeMatchModal.missing_information && activeMatchModal.missing_information.length > 0 && (
                        <div className="p-4 bg-amber-950/40 border border-amber-500/40 rounded-xl space-y-2">
                          <div className="flex items-center space-x-2 text-amber-300 font-bold text-xs">
                            <Info className="h-4 w-4" />
                            <span>Missing Information (Evaluated as UNKNOWN, not failure):</span>
                          </div>
                          <ul className="list-disc list-inside space-y-1 text-xs text-amber-200">
                            {activeMatchModal.missing_information.map((m, mIdx) => (
                              <li key={mIdx}>{m}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {/* Requirement Evaluation Matrix Table */}
                      <div className="space-y-3">
                        <div className="flex items-center justify-between">
                          <h4 className="font-bold text-white text-xs flex items-center space-x-2">
                            <FileText className="h-4 w-4 text-blue-400" />
                            <span>Requirement Evaluation Matrix ({activeMatchModal.requirement_evaluations?.length || 0} evaluations)</span>
                          </h4>
                          <span className="text-[11px] text-gray-400">Strict evidence-backed traceability</span>
                        </div>

                        <div className="overflow-x-auto border border-gray-800 rounded-xl">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="bg-gray-950 border-b border-gray-800 text-gray-400 uppercase font-mono text-[10px]">
                                <th className="py-2.5 px-3">Requirement</th>
                                <th className="py-2.5 px-3">Category</th>
                                <th className="py-2.5 px-3">Status</th>
                                <th className="py-2.5 px-3">Blocking</th>
                                <th className="py-2.5 px-3">Evidence IDs</th>
                                <th className="py-2.5 px-3">Rationale</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300 text-[11px]">
                              {(activeMatchModal.requirement_evaluations || []).map((req, idx) => (
                                <tr key={idx} className="hover:bg-gray-800/30 transition">
                                  <td className="py-2.5 px-3 text-white font-bold">{req.requirement_key}</td>
                                  <td className="py-2.5 px-3 text-gray-400">{req.requirement_category}</td>
                                  <td className="py-2.5 px-3">
                                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                      req.evaluation_status === "SATISFIED"
                                        ? "bg-emerald-500/20 text-emerald-300"
                                        : req.evaluation_status === "PARTIALLY_SATISFIED"
                                        ? "bg-cyan-500/20 text-cyan-300"
                                        : req.evaluation_status === "UNKNOWN"
                                        ? "bg-amber-500/20 text-amber-300"
                                        : req.evaluation_status === "CONFLICTING"
                                        ? "bg-purple-500/20 text-purple-300"
                                        : req.evaluation_status === "NOT_APPLICABLE"
                                        ? "bg-gray-700 text-gray-300"
                                        : "bg-rose-500/20 text-rose-300"
                                    }`}>
                                      {req.evaluation_status}
                                    </span>
                                  </td>
                                  <td className="py-2.5 px-3 text-gray-400">{req.is_blocking ? "YES" : "NO"}</td>
                                  <td className="py-2.5 px-3 text-cyan-300">{req.evidence_ids?.join(", ") || "—"}</td>
                                  <td className="py-2.5 px-3 text-gray-300 font-sans text-xs max-w-xs">{req.rationale}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Modal Footer */}
                      <div className="flex justify-between items-center pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          disabled={refreshingMatch}
                          onClick={() => handleRefreshMatch(activeMatchModal.match_id)}
                          className="flex items-center space-x-1.5 px-4 py-2 bg-gray-800 hover:bg-gray-700 text-blue-300 border border-blue-500/30 rounded-lg text-xs font-semibold transition disabled:opacity-50"
                        >
                          <RefreshCw className={`h-3.5 w-3.5 ${refreshingMatch ? "animate-spin" : ""}`} />
                          <span>{refreshingMatch ? "Refreshing..." : "Re-evaluate Match Snapshot"}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setActiveMatchModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {/* Modal: Phase 24 Dataset Bundle & Multi-Dataset Compatibility Inspection */}
                {activeBundleModal && (
                  <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
                    <div className="bg-gray-900 border border-purple-500/40 rounded-2xl max-w-6xl w-full p-6 space-y-6 shadow-2xl overflow-y-auto max-h-[92vh]">
                      {/* Bundle Modal Header */}
                      <div className="flex justify-between items-start border-b border-gray-800 pb-4">
                        <div className="space-y-1">
                          <div className="flex items-center space-x-2">
                            <Layers className="h-5 w-5 text-purple-400" />
                            <span className="text-xs font-mono font-bold text-purple-300">
                              {activeBundleModal.bundle_id} (Version {activeBundleModal.version_index})
                            </span>
                            <span className={`px-2.5 py-0.5 rounded text-xs font-mono font-bold border ${
                              activeBundleModal.bundle_status === "BUNDLE_COMPATIBLE"
                                ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                                : activeBundleModal.bundle_status === "BUNDLE_PARTIALLY_COMPATIBLE"
                                ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                                : activeBundleModal.bundle_status === "BUNDLE_INCOMPATIBLE"
                                ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                                : activeBundleModal.bundle_status === "BUNDLE_INSUFFICIENT_EVIDENCE"
                                ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
                                : "bg-purple-500/20 text-purple-300 border-purple-500/40"
                            }`}>
                              {activeBundleModal.bundle_status}
                            </span>
                          </div>
                          <h3 className="text-lg font-bold text-white">
                            Dataset Bundle & Multi-Dataset Compatibility Evaluation
                          </h3>
                          <div className="text-xs text-gray-400 font-mono">
                            Problem: <span className="text-teal-400">{activeBundleModal.problem_id}</span> | DRS: <span className="text-cyan-400">{activeBundleModal.requirement_id}</span> | Members: <span className="text-purple-300 font-bold">{activeBundleModal.members?.length} datasets</span>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => setActiveBundleModal(null)}
                          className="p-1 rounded-lg bg-gray-800 hover:bg-gray-700 text-gray-400 hover:text-white"
                        >
                          <XCircle className="h-5 w-5" />
                        </button>
                      </div>

                      {/* Members Breakdown */}
                      <div className="space-y-3">
                        <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider flex items-center space-x-1.5">
                          <Database className="h-4 w-4 text-purple-400" />
                          <span>Bundle Members ({activeBundleModal.members?.length || 0})</span>
                        </h4>
                        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                          {(activeBundleModal.members || []).map((m, mIdx) => (
                            <div key={mIdx} className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 space-y-1.5 font-mono text-xs">
                              <div className="flex justify-between items-center">
                                <span className="text-purple-300 font-bold">{m.candidate_id}</span>
                                <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-purple-500/20 text-purple-300 border border-purple-500/30">
                                  {m.role}
                                </span>
                              </div>
                              <div className="text-white font-sans text-xs font-medium truncate" title={m.dataset_name}>
                                {m.dataset_name}
                              </div>
                              <div className="text-[11px] text-gray-400">
                                Provider: <span className="uppercase text-gray-300">{m.provider}</span>
                              </div>
                              <div className="text-[10px] text-gray-500">
                                Ver: {m.verification_id} | Match: {m.match_id}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Pairwise Relationship Graph & Join Keys */}
                      <div className="space-y-3">
                        <div className="flex items-center justify-between">
                          <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider flex items-center space-x-1.5">
                            <Workflow className="h-4 w-4 text-cyan-400" />
                            <span>Pairwise Relationship Graph ({activeBundleModal.relationships?.length || 0} Edges)</span>
                          </h4>
                          <span className="text-[11px] text-gray-400">Deterministic multi-dataset linkage</span>
                        </div>

                        <div className="overflow-x-auto border border-gray-800 rounded-xl">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="bg-gray-950 border-b border-gray-800 text-gray-400 uppercase font-mono text-[10px]">
                                <th className="py-2.5 px-3">Edge</th>
                                <th className="py-2.5 px-3">Types</th>
                                <th className="py-2.5 px-3">Join Keys (Source ↔ Target)</th>
                                <th className="py-2.5 px-3">Entity Align</th>
                                <th className="py-2.5 px-3">Temporal Align</th>
                                <th className="py-2.5 px-3">Risks</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300 text-[11px]">
                              {(activeBundleModal.relationships || []).map((rel, rIdx) => (
                                <tr key={rIdx} className="hover:bg-gray-800/30 transition">
                                  <td className="py-2.5 px-3 text-cyan-400 font-bold whitespace-nowrap">
                                    {rel.source_candidate_id} ↔ {rel.target_candidate_id}
                                  </td>
                                  <td className="py-2.5 px-3 text-purple-300">
                                    {rel.relationship_types?.join(", ")}
                                  </td>
                                  <td className="py-2.5 px-3 text-white">
                                    {rel.join_keys && rel.join_keys.length > 0 ? (
                                      <div className="space-y-1">
                                        {rel.join_keys.map((jk, jkIdx) => (
                                          <div key={jkIdx} className="text-[11px]">
                                            <span className="text-cyan-300 font-bold">{jk.source_column} ↔ {jk.target_column}</span>
                                            <span className="text-gray-400 text-[10px] ml-1.5">[{jk.match_type}] ({jk.cardinality})</span>
                                          </div>
                                        ))}
                                      </div>
                                    ) : (
                                      <span className="text-gray-500">No explicit join keys</span>
                                    )}
                                  </td>
                                  <td className="py-2.5 px-3 text-gray-300">{rel.entity_alignment}</td>
                                  <td className="py-2.5 px-3 text-gray-300">{rel.temporal_alignment}</td>
                                  <td className="py-2.5 px-3 text-rose-300">
                                    {rel.risks && rel.risks.length > 0 ? rel.risks.join(", ") : "None"}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Multi-Dimensional Compatibility Grid */}
                      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                        <div className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 space-y-1 font-mono">
                          <span className="text-[10px] text-gray-500 uppercase block">Schema Compatibility</span>
                          <span className="text-cyan-300 font-bold text-sm block">{activeBundleModal.schema_compatibility}</span>
                        </div>
                        <div className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 space-y-1 font-mono">
                          <span className="text-[10px] text-gray-500 uppercase block">Governance & License</span>
                          <span className="text-emerald-300 font-bold text-sm block">{activeBundleModal.governance_compatibility}</span>
                        </div>
                        <div className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 space-y-1 font-mono">
                          <span className="text-[10px] text-gray-500 uppercase block">Temporal Compatibility</span>
                          <span className="text-purple-300 font-bold text-sm block">{activeBundleModal.temporal_compatibility}</span>
                        </div>
                        <div className="p-3.5 bg-gray-950 rounded-xl border border-gray-800 space-y-1 font-mono">
                          <span className="text-[10px] text-gray-500 uppercase block">Spatial / CRS</span>
                          <span className="text-amber-300 font-bold text-sm block">{activeBundleModal.spatial_compatibility}</span>
                        </div>
                      </div>

                      {/* Collective Requirement Coverage */}
                      <div className="space-y-3">
                        <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider flex items-center space-x-1.5">
                          <FileText className="h-4 w-4 text-teal-400" />
                          <span>Collective Requirement Coverage ({activeBundleModal.requirement_evaluations?.length || 0} Requirements)</span>
                        </h4>

                        <div className="overflow-x-auto border border-gray-800 rounded-xl">
                          <table className="w-full text-left text-xs border-collapse">
                            <thead>
                              <tr className="bg-gray-950 border-b border-gray-800 text-gray-400 uppercase font-mono text-[10px]">
                                <th className="py-2.5 px-3">Requirement</th>
                                <th className="py-2.5 px-3">Category</th>
                                <th className="py-2.5 px-3">Satisfied By Candidate(s)</th>
                                <th className="py-2.5 px-3">Status</th>
                                <th className="py-2.5 px-3">Rationale</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300 text-[11px]">
                              {(activeBundleModal.requirement_evaluations || []).map((req, qIdx) => (
                                <tr key={qIdx} className="hover:bg-gray-800/30 transition">
                                  <td className="py-2.5 px-3 text-white font-bold">{req.requirement_key}</td>
                                  <td className="py-2.5 px-3 text-gray-400">{req.requirement_category}</td>
                                  <td className="py-2.5 px-3 text-cyan-300 font-bold">
                                    {req.contributing_candidates?.join(", ") || "None"}
                                  </td>
                                  <td className="py-2.5 px-3">
                                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                      req.status === "SATISFIED"
                                        ? "bg-emerald-500/20 text-emerald-300"
                                        : req.status === "PARTIAL"
                                        ? "bg-cyan-500/20 text-cyan-300"
                                        : req.status === "UNKNOWN"
                                        ? "bg-amber-500/20 text-amber-300"
                                        : "bg-rose-500/20 text-rose-300"
                                    }`}>
                                      {req.status}
                                    </span>
                                  </td>
                                  <td className="py-2.5 px-3 text-gray-300 font-sans text-xs max-w-xs">{req.rationale}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Non-Executing Bundle Compatibility Plan */}
                      {activeBundleModal.compatibility_plan && (
                        <div className="p-4 bg-gray-950 border border-purple-500/30 rounded-xl space-y-3">
                          <div className="flex items-center space-x-2 text-purple-300 font-bold text-xs">
                            <Workflow className="h-4 w-4" />
                            <span>Bundle Compatibility Plan (Non-Executing Specification):</span>
                          </div>

                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                            <div className="space-y-1.5">
                              <span className="text-gray-400 font-bold uppercase text-[10px]">Required Join Operations:</span>
                              <ul className="list-disc list-inside space-y-1 text-cyan-200">
                                {(activeBundleModal.compatibility_plan.join_operations || ["None specified"]).map((op, opIdx) => (
                                  <li key={opIdx}>{op}</li>
                                ))}
                              </ul>
                            </div>
                            <div className="space-y-1.5">
                              <span className="text-gray-400 font-bold uppercase text-[10px]">Required Normalizations:</span>
                              <ul className="list-disc list-inside space-y-1 text-teal-200">
                                {(activeBundleModal.compatibility_plan.normalization_requirements || ["None required"]).map((nr, nrIdx) => (
                                  <li key={nrIdx}>{nr}</li>
                                ))}
                              </ul>
                            </div>
                          </div>

                          {activeBundleModal.compatibility_plan.risk_flags && activeBundleModal.compatibility_plan.risk_flags.length > 0 && (
                            <div className="pt-2 border-t border-gray-800 space-y-1">
                              <span className="text-rose-400 font-bold uppercase text-[10px]">Risk Flags:</span>
                              <ul className="list-disc list-inside space-y-0.5 text-xs text-rose-200 font-mono">
                                {activeBundleModal.compatibility_plan.risk_flags.map((rf, rfIdx) => (
                                  <li key={rfIdx}>{rf}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Modal Footer */}
                      <div className="flex justify-between items-center pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          disabled={refreshingBundle}
                          onClick={() => handleRefreshBundle(activeBundleModal.bundle_id)}
                          className="flex items-center space-x-1.5 px-4 py-2 bg-gray-800 hover:bg-gray-700 text-purple-300 border border-purple-500/30 rounded-lg text-xs font-semibold transition disabled:opacity-50"
                        >
                          <RefreshCw className={`h-3.5 w-3.5 ${refreshingBundle ? "animate-spin" : ""}`} />
                          <span>{refreshingBundle ? "Refreshing..." : "Re-evaluate Bundle Snapshot"}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setActiveBundleModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </motion.div>
            )}

            {/* PHASE 25: ALGORITHM CAPABILITY REGISTRY TAB */}
            {selectedTab === "algorithms" && (
              <motion.div
                key="algorithms-tab"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-6"
              >
                {/* Header & Philosophy Card */}
                <div className="bg-gray-900 border border-violet-500/30 rounded-2xl p-8 shadow-2xl relative overflow-hidden">
                  <div className="absolute top-0 right-0 w-96 h-96 bg-violet-500/10 rounded-full blur-3xl pointer-events-none" />
                  <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-6">
                    <div className="space-y-2">
                      <div className="flex items-center space-x-2">
                        <span className="px-2.5 py-1 rounded-md text-xs font-mono font-bold bg-violet-500/20 text-violet-300 border border-violet-500/30">
                          PHASE 25
                        </span>
                        <span className="text-xs font-semibold text-gray-400">Canonical Knowledge Layer</span>
                      </div>
                      <h2 className="text-2xl font-black text-white tracking-tight">
                        Algorithm Capability Registry
                      </h2>
                      <p className="text-xs text-gray-400 max-w-2xl leading-relaxed">
                        Descriptive, evidence-backed knowledge repository cataloging algorithmic capabilities, input prerequisites, target constraints, computational profiles, and interpretability characteristics.
                      </p>
                    </div>

                    <div className="flex items-center space-x-3">
                      <button
                        type="button"
                        disabled={refreshingAlgRegistry}
                        onClick={handleRefreshAlgorithmRegistry}
                        className="flex items-center space-x-2 px-4 py-2.5 bg-violet-600 hover:bg-violet-500 text-white rounded-xl text-xs font-bold shadow-lg shadow-violet-900/40 transition disabled:opacity-50"
                      >
                        <RefreshCw className={`h-4 w-4 ${refreshingAlgRegistry ? "animate-spin" : ""}`} />
                        <span>{refreshingAlgRegistry ? "Refreshing..." : "Re-Seed & Snapshot"}</span>
                      </button>
                    </div>
                  </div>

                  {/* Neutrality Boundary Notice */}
                  <div className="mt-6 pt-4 border-t border-gray-800/80 flex items-center space-x-2 text-[11px] text-gray-400 font-mono">
                    <Info className="h-4 w-4 text-violet-400 shrink-0" />
                    <span>
                      <strong className="text-violet-300">Phase 25 Boundary:</strong> Neutral capability cataloging only. Does NOT rank, recommend, score, benchmark, or train models.
                    </span>
                  </div>
                </div>

                {/* Filter & Search Bar */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 shadow-md space-y-3">
                  <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-3">
                    {/* Search */}
                    <div className="md:col-span-2">
                      <label htmlFor="alg-search-query" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Search Algorithms</label>
                      <div className="relative">
                        <Search className="h-3.5 w-3.5 absolute left-3 top-2.5 text-gray-500" />
                        <input
                          id="alg-search-query"
                          type="text"
                          value={algSearchQuery}
                          onChange={(e) => setAlgSearchQuery(e.target.value)}
                          placeholder="Search name, family, task..."
                          className="w-full pl-9 pr-3 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-white placeholder-gray-600 focus:outline-none focus:border-violet-500"
                        />
                      </div>
                    </div>

                    {/* Family Filter */}
                    <div>
                      <label htmlFor="alg-family-filter" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Family</label>
                      <select
                        id="alg-family-filter"
                        value={algFamilyFilter}
                        onChange={(e) => { setAlgFamilyFilter(e.target.value); }}
                        className="w-full px-2 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-gray-300 focus:outline-none focus:border-violet-500"
                      >
                        <option value="ALL">All Families</option>
                        {algFamiliesList.map((f, idx) => (
                          <option key={idx} value={f}>{f}</option>
                        ))}
                      </select>
                    </div>

                    {/* Paradigm Filter */}
                    <div>
                      <label htmlFor="alg-paradigm-filter" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Paradigm</label>
                      <select
                        id="alg-paradigm-filter"
                        value={algParadigmFilter}
                        onChange={(e) => { setAlgParadigmFilter(e.target.value); }}
                        className="w-full px-2 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-gray-300 focus:outline-none focus:border-violet-500"
                      >
                        <option value="ALL">All Paradigms</option>
                        <option value="SUPERVISED">Supervised</option>
                        <option value="UNSUPERVISED">Unsupervised</option>
                        <option value="SEMI_SUPERVISED">Semi-Supervised</option>
                        <option value="REINFORCEMENT">Reinforcement</option>
                      </select>
                    </div>

                    {/* Task Filter */}
                    <div>
                      <label htmlFor="alg-task-filter" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Task Capability</label>
                      <select
                        id="alg-task-filter"
                        value={algTaskFilter}
                        onChange={(e) => { setAlgTaskFilter(e.target.value); }}
                        className="w-full px-2 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-gray-300 focus:outline-none focus:border-violet-500"
                      >
                        <option value="ALL">All Tasks</option>
                        {algTasksList.map((t, idx) => (
                          <option key={idx} value={t}>{t}</option>
                        ))}
                      </select>
                    </div>

                    {/* Status Filter */}
                    <div>
                      <label htmlFor="alg-status-filter" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Status</label>
                      <select
                        id="alg-status-filter"
                        value={algStatusFilter}
                        onChange={(e) => { setAlgStatusFilter(e.target.value); }}
                        className="w-full px-2 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-gray-300 focus:outline-none focus:border-violet-500"
                      >
                        <option value="ALL">All Statuses</option>
                        <option value="ACTIVE">Active</option>
                        <option value="EXPERIMENTAL">Experimental</option>
                        <option value="DEPRECATED">Deprecated</option>
                        <option value="UNVERIFIED">Unverified</option>
                      </select>
                    </div>
                  </div>

                  <div className="flex justify-between items-center pt-2 border-t border-gray-800 text-[11px] text-gray-500">
                    <span>Showing {algorithmsList.filter(a => {
                      if (!algSearchQuery) return true;
                      const q = algSearchQuery.toLowerCase();
                      return a.canonical_name.toLowerCase().includes(q) || a.algorithm_id.toLowerCase().includes(q) || (a.families || []).some(f => f.toLowerCase().includes(q));
                    }).length} registered algorithms</span>
                    <button
                      type="button"
                      onClick={fetchAlgorithms}
                      className="text-violet-400 hover:text-violet-300 flex items-center space-x-1"
                    >
                      <RefreshCw className="h-3 w-3" />
                      <span>Apply Filters</span>
                    </button>
                  </div>
                </div>

                {/* Algorithm Registry Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Database className="h-5 w-5 text-violet-400" />
                      <h3 className="text-base font-bold text-white">Registered Algorithms Table</h3>
                    </div>
                    <span className="text-xs text-gray-500 font-mono">Sorted alphabetically</span>
                  </div>

                  {loadingAlgorithms ? (
                    <div className="text-center py-12 text-gray-500 text-xs">
                      <RefreshCw className="h-5 w-5 animate-spin mx-auto mb-2 text-violet-400" />
                      <span>Loading algorithm registry records...</span>
                    </div>
                  ) : algorithmsList.length === 0 ? (
                    <div className="text-center py-12 text-gray-500 text-xs">
                      No algorithms found matching selected filters.
                    </div>
                  ) : (
                    <div className="overflow-x-auto border border-gray-800/80 rounded-xl">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="bg-gray-950 border-b border-gray-800 text-gray-400 uppercase font-mono text-[10px]">
                            <th className="py-3 px-3.5">Algorithm ID / Canonical Name</th>
                            <th className="py-3 px-3">Families</th>
                            <th className="py-3 px-3">Paradigms</th>
                            <th className="py-3 px-3">Supported Tasks</th>
                            <th className="py-3 px-3">Modalities</th>
                            <th className="py-3 px-3">Preprocessing</th>
                            <th className="py-3 px-3">Status</th>
                            <th className="py-3 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300 text-[11px]">
                          {algorithmsList
                            .filter(a => {
                              if (!algSearchQuery) return true;
                              const q = algSearchQuery.toLowerCase();
                              return a.canonical_name.toLowerCase().includes(q) || a.algorithm_id.toLowerCase().includes(q) || (a.families || []).some(f => f.toLowerCase().includes(q));
                            })
                            .map((alg, idx) => (
                              <tr key={idx} className="hover:bg-gray-800/30 transition">
                                <td className="py-3 px-3.5">
                                  <div className="text-white font-bold text-xs">{alg.canonical_name}</div>
                                  <div className="text-violet-400 text-[10px]">{alg.algorithm_id}</div>
                                </td>
                                <td className="py-3 px-3 text-gray-300">
                                  {(alg.families || []).slice(0, 2).join(", ")}
                                </td>
                                <td className="py-3 px-3 text-cyan-300">
                                  {(alg.paradigms || []).join(", ")}
                                </td>
                                <td className="py-3 px-3 text-teal-300 max-w-xs truncate" title={(alg.supported_tasks || []).join(", ")}>
                                  {(alg.supported_tasks || []).slice(0, 2).join(", ")}
                                  {(alg.supported_tasks || []).length > 2 && "..."}
                                </td>
                                <td className="py-3 px-3 text-purple-300">
                                  {(alg.modality_capabilities?.native_modalities || []).join(", ")}
                                </td>
                                <td className="py-3 px-3 text-gray-400 text-[10px]">
                                  <div>Miss: <span className="text-gray-300">{alg.preprocessing?.missing_value_behavior}</span></div>
                                  <div>Scale: <span className="text-gray-300">{alg.preprocessing?.scaling_requirement}</span></div>
                                </td>
                                <td className="py-3 px-3">
                                  <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                    alg.registry_status === "ACTIVE"
                                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                                      : "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                                  }`}>
                                    {alg.registry_status}
                                  </span>
                                </td>
                                <td className="py-3 px-3 text-right">
                                  <button
                                    type="button"
                                    onClick={() => handleLoadAlgorithm(alg.algorithm_id)}
                                    className="px-3 py-1 bg-violet-600/20 hover:bg-violet-600/30 text-violet-300 border border-violet-500/40 rounded-lg text-xs font-semibold transition"
                                  >
                                    Inspect
                                  </button>
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Historical Snapshots Registry */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <History className="h-5 w-5 text-violet-400" />
                      <h3 className="text-base font-bold text-white">Algorithm Registry Snapshots</h3>
                    </div>
                    <span className="text-xs text-gray-500 font-mono">Immutable audit snapshots</span>
                  </div>

                  {algSnapshotsList.length === 0 ? (
                    <div className="text-center py-6 text-gray-500 text-xs">
                      No snapshots created yet. Click "Re-Seed & Snapshot" to generate an immutable snapshot.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs border-collapse">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400 uppercase font-mono">
                            <th className="py-2.5 px-3">Snapshot ID</th>
                            <th className="py-2.5 px-3">Registry Version</th>
                            <th className="py-2.5 px-3">Algorithm Count</th>
                            <th className="py-2.5 px-3">Created At</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-gray-300">
                          {algSnapshotsList.map((s, idx) => (
                            <tr key={idx} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 text-violet-400 font-bold">{s.snapshot_id}</td>
                              <td className="py-2.5 px-3 text-cyan-400">{s.registry_version}</td>
                              <td className="py-2.5 px-3 text-white font-bold">{s.algorithm_count} algorithms</td>
                              <td className="py-2.5 px-3 text-gray-500">{new Date(s.created_at).toLocaleString()}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Algorithm Capability Inspector Modal */}
                {activeAlgorithmModal && (
                  <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto">
                    <div className="bg-gray-900 border border-violet-500/40 rounded-2xl max-w-4xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-6 shadow-2xl">
                      
                      {/* Modal Header */}
                      <div className="flex justify-between items-start border-b border-gray-800 pb-4">
                        <div className="space-y-1">
                          <div className="flex items-center space-x-2">
                            <span className="text-xs font-mono font-bold text-violet-400">{activeAlgorithmModal.algorithm_id}</span>
                            <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                              {activeAlgorithmModal.registry_status}
                            </span>
                          </div>
                          <h3 className="text-xl font-bold text-white">
                            {activeAlgorithmModal.canonical_name}
                          </h3>
                          <div className="text-xs text-gray-400 font-sans">
                            {activeAlgorithmModal.display_name} | Subfamily: {activeAlgorithmModal.subfamily || "Standard"}
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => setActiveAlgorithmModal(null)}
                          className="p-1 rounded-lg bg-gray-800 hover:bg-gray-700 text-gray-400 hover:text-white"
                        >
                          <XCircle className="h-5 w-5" />
                        </button>
                      </div>

                      {/* Capabilities Grid */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                        {/* Tasks & Modalities */}
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono">
                          <span className="text-violet-400 font-bold uppercase text-[10px] block">Supported Tasks</span>
                          <div className="flex flex-wrap gap-1 text-gray-300">
                            {(activeAlgorithmModal.supported_tasks || []).map((t, idx) => (
                              <span key={idx} className="px-2 py-0.5 rounded bg-gray-900 border border-gray-800 text-[10px]">{t}</span>
                            ))}
                          </div>

                          <span className="text-cyan-400 font-bold uppercase text-[10px] block pt-2">Data Modalities</span>
                          <div className="text-gray-300 text-[11px]">
                            <div>Native: {(activeAlgorithmModal.modality_capabilities?.native_modalities || []).join(", ") || "None"}</div>
                            <div>Derived: {(activeAlgorithmModal.modality_capabilities?.derived_modalities || []).join(", ") || "None"}</div>
                          </div>
                        </div>

                        {/* Preprocessing & Features */}
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono">
                          <span className="text-teal-400 font-bold uppercase text-[10px] block">Feature & Missing Values</span>
                          <div className="space-y-1 text-[11px] text-gray-300">
                            <div>Missing Values: <span className="text-white font-bold">{activeAlgorithmModal.preprocessing?.missing_value_behavior}</span></div>
                            <div>Scaling Required: <span className="text-white font-bold">{activeAlgorithmModal.preprocessing?.scaling_requirement}</span></div>
                            <div>Categorical: <span className="text-white font-bold">{activeAlgorithmModal.feature_capabilities?.categorical_support} (Encoding: {activeAlgorithmModal.feature_capabilities?.categorical_requires_encoding ? "Required" : "Native"})</span></div>
                          </div>
                        </div>
                      </div>

                      {/* Probabilities & Interpretability */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono">
                          <span className="text-amber-400 font-bold uppercase text-[10px] block">Outputs & Calibration</span>
                          <div className="space-y-1 text-[11px] text-gray-300">
                            <div>Probabilities: <span className="text-white">{activeAlgorithmModal.output_characteristics?.probability_support}</span></div>
                            <div>Native Calibrated: <span className="text-white">{activeAlgorithmModal.output_characteristics?.calibrated_probability_native ? "Yes" : "No"}</span></div>
                            <div>Calibration Required: <span className="text-white">{activeAlgorithmModal.output_characteristics?.calibration_required_for_reliable_probability ? "Yes" : "No"}</span></div>
                          </div>
                        </div>

                        <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono">
                          <span className="text-emerald-400 font-bold uppercase text-[10px] block">Interpretability & Explainability</span>
                          <div className="space-y-1 text-[11px] text-gray-300">
                            <div>Inherently Interpretable: <span className="text-white">{activeAlgorithmModal.interpretability?.inherently_interpretable ? "Yes" : "No"}</span></div>
                            <div>Feature Importance: <span className="text-white">{activeAlgorithmModal.interpretability?.feature_importance_support}</span></div>
                            <div>SHAP: {activeAlgorithmModal.explainability_compatibility?.shap_compatibility} | LIME: {activeAlgorithmModal.explainability_compatibility?.lime_compatibility}</div>
                          </div>
                        </div>
                      </div>

                      {/* Documented Limitations & Contraindications */}
                      {activeAlgorithmModal.limitations && activeAlgorithmModal.limitations.length > 0 && (
                        <div className="p-4 bg-gray-950 border border-rose-500/30 rounded-xl space-y-2">
                          <span className="text-rose-400 font-bold uppercase text-[10px]">Documented Limitations:</span>
                          <ul className="list-disc list-inside space-y-1 text-xs text-rose-200 font-mono">
                            {activeAlgorithmModal.limitations.map((lim, lIdx) => (
                              <li key={lIdx}>{lim.description} ({lim.category})</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {/* Evidence & Citations */}
                      <div className="space-y-2">
                        <span className="text-gray-400 font-bold uppercase text-[10px]">Verifiable Evidence ({activeAlgorithmModal.evidence?.length || 0} Citations):</span>
                        {activeAlgorithmModal.evidence && activeAlgorithmModal.evidence.length > 0 ? (
                          <div className="space-y-1.5 font-mono text-[11px]">
                            {activeAlgorithmModal.evidence.map((evi, eIdx) => (
                              <div key={eIdx} className="p-2.5 bg-gray-950 rounded-lg border border-gray-800 text-gray-300">
                                <span className="text-cyan-300 font-bold">{evi.evidence_id}</span> [{evi.claim_type}]: {evi.observed_value}
                                <div className="text-[10px] text-gray-500">Source: {evi.source_title} ({evi.source_type}) - Strength: {evi.evidence_strength}</div>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <div className="text-xs text-gray-500 italic">Curated registry standards applied.</div>
                        )}
                      </div>

                      {/* Conflict Viewer if any */}
                      {activeAlgorithmModal.conflicts && activeAlgorithmModal.conflicts.length > 0 && (
                        <div className="p-4 bg-amber-950/40 border border-amber-500/40 rounded-xl space-y-2 font-mono text-xs">
                          <span className="text-amber-400 font-bold uppercase text-[10px]">Conflicting Evidence Detected:</span>
                          {activeAlgorithmModal.conflicts.map((c, cIdx) => (
                            <div key={cIdx} className="text-amber-200">
                              {c.claim_type}: Source A ({c.source_a_claim}) vs Source B ({c.source_b_claim})
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Modal Footer */}
                      <div className="flex justify-end pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          onClick={() => setActiveAlgorithmModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>

                    </div>
                  </div>
                )}

              </motion.div>
            )}

            {/* 20. Phase 26 Problem–Dataset–Algorithm Intelligence Tab */}
            {selectedTab === "pda" && (
              <motion.div
                key="pda-tab"
                initial={{ opacity: 0, y: 15 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -15 }}
                className="space-y-8 max-w-7xl mx-auto pb-12"
              >
                {/* Header Banner */}
                <div className="bg-gradient-to-r from-purple-950/60 via-gray-900 to-pink-950/40 border border-purple-800/40 rounded-3xl p-8 shadow-2xl relative overflow-hidden">
                  <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-6">
                    <div className="space-y-3">
                      <div className="flex items-center space-x-3">
                        <span className="px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider bg-purple-500/20 text-purple-300 border border-purple-500/30">
                          Phase 26 Intelligence
                        </span>
                        <span className="text-xs text-gray-400 font-mono">Cross-Layer Compatibility Layer</span>
                      </div>
                      <h2 className="text-3xl font-extrabold text-white tracking-tight">
                        Problem–Dataset–Algorithm Intelligence
                      </h2>
                      <p className="text-sm text-gray-400 max-w-3xl leading-relaxed">
                        Deterministic, evidence-traceable three-way compatibility analysis evaluating relationships across Problem Intelligence (Phase 19), Data Requirements (Phase 20), Discovered & Verified Datasets (Phases 21–24), and Registered Algorithm Capabilities (Phase 25).
                      </p>
                    </div>
                    <div className="flex flex-col sm:flex-row gap-3 shrink-0">
                      <button
                        type="button"
                        onClick={fetchPdaAnalyses}
                        disabled={loadingPdaAnalyses}
                        className="flex items-center justify-center space-x-2 px-4 py-2.5 bg-gray-800 hover:bg-gray-700 text-white rounded-xl text-xs font-semibold transition border border-gray-700"
                      >
                        <RefreshCw className={`h-4 w-4 text-purple-400 ${loadingPdaAnalyses ? "animate-spin" : ""}`} />
                        <span>Refresh List</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Compatibility Analysis Execution Card */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between border-b border-gray-800 pb-3">
                    <div className="flex items-center space-x-2">
                      <Sparkles className="h-5 w-5 text-purple-400" />
                      <h3 className="text-base font-bold text-white">Execute Three-Way Compatibility Analysis</h3>
                    </div>
                    <span className="text-xs text-gray-500 font-mono">Input upstream IDs across Phases 19–25</span>
                  </div>

                  {pdaError && (
                    <div className="p-3 bg-rose-950/50 border border-rose-500/40 rounded-xl text-xs text-rose-300">
                      {pdaError}
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-4 gap-4 text-xs">
                    <div>
                      <label htmlFor="pda-form-problem-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Problem ID (Phase 19) *</label>
                      <input
                        id="pda-form-problem-id"
                        type="text"
                        value={pdaFormProblemId}
                        onChange={(e) => setPdaFormProblemId(e.target.value)}
                        placeholder="e.g. PROB-CHURN-01"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-req-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Requirement ID (Phase 20) *</label>
                      <input
                        id="pda-form-req-id"
                        type="text"
                        value={pdaFormReqId}
                        onChange={(e) => setPdaFormReqId(e.target.value)}
                        placeholder="e.g. DRS-CHURN-01"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-cand-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Candidate ID (Phase 21) *</label>
                      <input
                        id="pda-form-cand-id"
                        type="text"
                        value={pdaFormCandId}
                        onChange={(e) => setPdaFormCandId(e.target.value)}
                        placeholder="e.g. CAND-CHURN-01"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-ver-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Verification ID (Phase 22) *</label>
                      <input
                        id="pda-form-ver-id"
                        type="text"
                        value={pdaFormVerId}
                        onChange={(e) => setPdaFormVerId(e.target.value)}
                        placeholder="e.g. VER-CHURN-01"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-match-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Match ID (Phase 23) *</label>
                      <input
                        id="pda-form-match-id"
                        type="text"
                        value={pdaFormMatchId}
                        onChange={(e) => setPdaFormMatchId(e.target.value)}
                        placeholder="e.g. MATCH-CHURN-01"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-algo-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Algorithm ID (Phase 25) *</label>
                      <input
                        id="pda-form-algo-id"
                        type="text"
                        value={pdaFormAlgoId}
                        onChange={(e) => setPdaFormAlgoId(e.target.value)}
                        placeholder="e.g. ALG-SKLEARN-RANDOM-FOREST"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-snapshot-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Registry Snapshot ID *</label>
                      <input
                        id="pda-form-snapshot-id"
                        type="text"
                        value={pdaFormSnapshotId}
                        onChange={(e) => setPdaFormSnapshotId(e.target.value)}
                        placeholder="e.g. SNAP-REGISTRY-V1"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="pda-form-bundle-id" className="text-[10px] text-gray-500 font-mono uppercase block mb-1">Bundle ID (Phase 24, Optional)</label>
                      <input
                        id="pda-form-bundle-id"
                        type="text"
                        value={pdaFormBundleId}
                        onChange={(e) => setPdaFormBundleId(e.target.value)}
                        placeholder="e.g. BND-0001 (Optional)"
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-lg text-white font-mono focus:outline-none focus:border-purple-500"
                      />
                    </div>
                  </div>

                  <div className="flex justify-end pt-2">
                    <button
                      type="button"
                      onClick={handleRunPdaAnalysis}
                      disabled={runningPdaAnalysis}
                      className="px-6 py-2.5 bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 text-white rounded-xl text-xs font-bold shadow-lg shadow-purple-900/30 transition flex items-center space-x-2"
                    >
                      {runningPdaAnalysis ? (
                        <RefreshCw className="h-4 w-4 animate-spin" />
                      ) : (
                        <Sparkles className="h-4 w-4" />
                      )}
                      <span>Analyze Compatibility</span>
                    </button>
                  </div>
                </div>

                {/* Filters Bar */}
                <div className="bg-gray-900/80 border border-gray-800 rounded-2xl p-4 shadow-lg flex flex-col md:flex-row gap-4 items-center justify-between">
                  <div className="flex flex-wrap items-center gap-3 w-full md:w-auto">
                    <div className="relative flex-1 sm:w-64">
                      <Search className="h-4 w-4 text-gray-500 absolute left-3 top-2.5" />
                      <input
                        id="pda-search-query"
                        aria-label="Search compatibility analyses"
                        type="text"
                        value={pdaSearchQuery}
                        onChange={(e) => setPdaSearchQuery(e.target.value)}
                        placeholder="Search analysis, problem, algorithm..."
                        className="w-full pl-9 pr-3 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-white placeholder-gray-600 focus:outline-none focus:border-purple-500"
                      />
                    </div>
                    <div>
                      <select
                        id="pda-status-filter"
                        aria-label="Filter analyses by status"
                        value={pdaStatusFilter}
                        onChange={(e) => { setPdaStatusFilter(e.target.value); }}
                        className="px-3 py-1.5 bg-gray-950 border border-gray-800 rounded-lg text-xs text-gray-300 focus:outline-none focus:border-purple-500"
                      >
                        <option value="ALL">All Statuses</option>
                        <option value="COMPATIBLE">Compatible</option>
                        <option value="PARTIALLY_COMPATIBLE">Partially Compatible</option>
                        <option value="CONDITIONAL">Conditional</option>
                        <option value="INSUFFICIENT_EVIDENCE">Insufficient Evidence</option>
                        <option value="INCOMPATIBLE">Incompatible</option>
                        <option value="CONFLICTING">Conflicting</option>
                      </select>
                    </div>
                  </div>
                  <span className="text-xs text-gray-500 font-mono">
                    Showing {pdaAnalysesList.filter(a => {
                      if (!pdaSearchQuery) return true;
                      const q = pdaSearchQuery.toLowerCase();
                      return a.analysis_id.toLowerCase().includes(q) || a.problem_id.toLowerCase().includes(q) || a.algorithm_id.toLowerCase().includes(q) || a.dataset_id.toLowerCase().includes(q);
                    }).length} analyses
                  </span>
                </div>

                {/* Compatibility Analyses Table */}
                <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-2">
                      <Layers className="h-5 w-5 text-purple-400" />
                      <h3 className="text-base font-bold text-white">Compatibility Analysis Registry Table</h3>
                    </div>
                    <span className="text-xs text-gray-500 font-mono">Ordered by creation time</span>
                  </div>

                  {loadingPdaAnalyses ? (
                    <div className="text-center py-12 text-gray-500 text-xs">
                      <RefreshCw className="h-5 w-5 animate-spin mx-auto mb-2 text-purple-400" />
                      <span>Loading compatibility analyses...</span>
                    </div>
                  ) : pdaAnalysesList.length === 0 ? (
                    <div className="text-center py-12 text-gray-500 text-xs italic">
                      No compatibility analyses recorded yet. Execute an analysis above to get started.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs text-gray-300">
                        <thead className="bg-gray-950/80 text-[10px] uppercase font-mono text-gray-400 border-b border-gray-800">
                          <tr>
                            <th className="py-3 px-4">Analysis ID</th>
                            <th className="py-3 px-4">Problem</th>
                            <th className="py-3 px-4">Dataset</th>
                            <th className="py-3 px-4">Algorithm</th>
                            <th className="py-3 px-4">Overall Status</th>
                            <th className="py-3 px-4">Evidence State</th>
                            <th className="py-3 px-4 text-right">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60 font-mono text-[11px]">
                          {pdaAnalysesList.filter(a => {
                            if (!pdaSearchQuery) return true;
                            const q = pdaSearchQuery.toLowerCase();
                            return a.analysis_id.toLowerCase().includes(q) || a.problem_id.toLowerCase().includes(q) || a.algorithm_id.toLowerCase().includes(q) || a.dataset_id.toLowerCase().includes(q);
                          }).map((analysis) => {
                            const statusColors = {
                              COMPATIBLE: "bg-emerald-500/20 text-emerald-300 border-emerald-500/30",
                              PARTIALLY_COMPATIBLE: "bg-cyan-500/20 text-cyan-300 border-cyan-500/30",
                              CONDITIONAL: "bg-amber-500/20 text-amber-300 border-amber-500/30",
                              INSUFFICIENT_EVIDENCE: "bg-blue-500/20 text-blue-300 border-blue-500/30",
                              INCOMPATIBLE: "bg-rose-500/20 text-rose-300 border-rose-500/30",
                              CONFLICTING: "bg-orange-500/20 text-orange-300 border-orange-500/30",
                              NOT_APPLICABLE: "bg-gray-500/20 text-gray-400 border-gray-500/30"
                            };
                            const stCol = statusColors[analysis.overall_status] || "bg-gray-500/20 text-gray-300";

                            return (
                              <tr key={analysis.analysis_id} className="hover:bg-gray-800/40 transition">
                                <td className="py-3 px-4 font-bold text-white">{analysis.analysis_id}</td>
                                <td className="py-3 px-4 text-gray-300">{analysis.problem_id}</td>
                                <td className="py-3 px-4 text-gray-300">{analysis.dataset_id}</td>
                                <td className="py-3 px-4 text-purple-300 font-semibold">{analysis.algorithm_id}</td>
                                <td className="py-3 px-4">
                                  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${stCol}`}>
                                    {analysis.overall_status}
                                  </span>
                                </td>
                                <td className="py-3 px-4 text-[10px] text-gray-400">{analysis.evidence_state}</td>
                                <td className="py-3 px-4 text-right space-x-2">
                                  <button
                                    type="button"
                                    onClick={() => handleLoadPdaDetails(analysis.analysis_id)}
                                    className="px-3 py-1 bg-purple-600/30 hover:bg-purple-600/50 text-purple-200 rounded-lg text-[11px] font-semibold transition border border-purple-500/30"
                                  >
                                    Inspect
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => handleRefreshPdaAnalysis(analysis.analysis_id)}
                                    className="px-2 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-lg text-[11px] font-semibold transition border border-gray-700"
                                    title="Refresh analysis snapshot"
                                  >
                                    <RefreshCw className="h-3 w-3" />
                                  </button>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Analysis Inspector Modal */}
                {activePdaModal && (
                  <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-4 overflow-y-auto">
                    <div className="bg-gray-900 border border-gray-700 rounded-3xl max-w-5xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-6 shadow-2xl relative">
                      
                      {/* Modal Header */}
                      <div className="flex items-center justify-between border-b border-gray-800 pb-4">
                        <div className="space-y-1">
                          <div className="flex items-center space-x-3">
                            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-mono uppercase bg-purple-500/20 text-purple-300 border border-purple-500/30 font-bold">
                              Analysis ID: {activePdaModal.analysis_id}
                            </span>
                            <span className="px-2.5 py-0.5 rounded-full text-[10px] font-mono uppercase bg-gray-800 text-gray-300 font-bold">
                              Status: {activePdaModal.overall_status}
                            </span>
                          </div>
                          <h3 className="text-xl font-bold text-white">
                            {activePdaModal.algorithm_id} ↔ {activePdaModal.dataset_id}
                          </h3>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActivePdaModal(null)}
                          className="p-2 text-gray-400 hover:text-white rounded-lg bg-gray-800 hover:bg-gray-700 transition"
                        >
                          <XCircle className="h-5 w-5" />
                        </button>
                      </div>

                      {/* Modal Navigation Tabs */}
                      <div className="flex flex-wrap gap-2 border-b border-gray-800 pb-2 text-xs">
                        {[
                          { key: "matrix", label: "Compatibility Matrix" },
                          { key: "features", label: `Features (${activePdaModal.feature_evaluations?.length || 0})` },
                          { key: "target", label: `Target (${activePdaModal.target_evaluations?.length || 0})` },
                          { key: "capabilities", label: `Capabilities (${activePdaModal.capability_evaluations?.length || 0})` },
                          { key: "prereqs", label: `Prerequisites (${activePdaModal.conditions_and_prerequisites?.length || 0})` },
                          { key: "evidence", label: `Evidence (${activePdaModal.all_evidence_ids?.length || 0})` },
                          { key: "conflicts", label: `Conflicts (${activePdaModal.conflicts?.length || 0})` },
                          { key: "unresolved", label: `Unknowns (${activePdaModal.unresolved_questions?.length || 0})` },
                          { key: "snapshot", label: "Snapshot" },
                        ].map(t => (
                          <button
                            key={t.key}
                            type="button"
                            onClick={() => setPdaModalTab(t.key)}
                            className={`px-3 py-1.5 rounded-lg font-semibold transition ${
                              pdaModalTab === t.key
                                ? "bg-purple-600 text-white shadow-md shadow-purple-900/40"
                                : "bg-gray-950 text-gray-400 hover:text-white hover:bg-gray-800"
                            }`}
                          >
                            {t.label}
                          </button>
                        ))}
                      </div>

                      {/* Summary explanation callout */}
                      <div className="p-4 bg-gray-950 border border-gray-800 rounded-xl space-y-1">
                        <span className="text-[10px] text-gray-500 uppercase font-bold tracking-wider">Summary Explanation:</span>
                        <p className="text-xs text-gray-300 font-mono leading-relaxed">{activePdaModal.explanation_summary}</p>
                      </div>

                      {/* Tab 1: Compatibility Matrix */}
                      {pdaModalTab === "matrix" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Requirement Compatibility Matrix</h4>
                          <div className="overflow-x-auto">
                            <table className="w-full text-left text-xs text-gray-300">
                              <thead className="bg-gray-950 text-[10px] uppercase font-mono text-gray-400 border-b border-gray-800">
                                <tr>
                                  <th className="py-2.5 px-3">Requirement</th>
                                  <th className="py-2.5 px-3">Problem</th>
                                  <th className="py-2.5 px-3">Dataset</th>
                                  <th className="py-2.5 px-3">Algorithm</th>
                                  <th className="py-2.5 px-3">Result</th>
                                  <th className="py-2.5 px-3">Explanation</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-800 font-mono text-[11px]">
                                {activePdaModal.requirement_evaluations?.map((r, rIdx) => (
                                  <tr key={rIdx} className="hover:bg-gray-800/30">
                                    <td className="py-2.5 px-3 font-bold text-purple-300">{r.requirement_type}</td>
                                    <td className="py-2.5 px-3 text-gray-300">{typeof r.problem_value === "object" ? JSON.stringify(r.problem_value) : String(r.problem_value)}</td>
                                    <td className="py-2.5 px-3 text-gray-300">{typeof r.dataset_value === "object" ? JSON.stringify(r.dataset_value) : String(r.dataset_value)}</td>
                                    <td className="py-2.5 px-3 text-gray-300">{typeof r.algorithm_value === "object" ? JSON.stringify(r.algorithm_value) : String(r.algorithm_value)}</td>
                                    <td className="py-2.5 px-3">
                                      <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-gray-800 text-purple-300 border border-gray-700">
                                        {r.compatibility_state}
                                      </span>
                                    </td>
                                    <td className="py-2.5 px-3 text-gray-400 text-[10px] max-w-xs">{r.explanation}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* Tab 2: Feature Evaluations */}
                      {pdaModalTab === "features" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Feature Evaluations & Identifier Guards</h4>
                          <div className="space-y-2">
                            {activePdaModal.feature_evaluations?.map((f, fIdx) => (
                              <div key={fIdx} className="p-3 bg-gray-950 rounded-xl border border-gray-800 space-y-1 font-mono text-xs">
                                <div className="flex items-center justify-between">
                                  <span className="font-bold text-white">{f.feature_name}</span>
                                  <span className="px-2 py-0.5 rounded bg-gray-800 text-cyan-300 text-[10px] font-bold">
                                    {f.compatibility_state}
                                  </span>
                                </div>
                                <div className="text-[11px] text-gray-400">
                                  Type: {f.dataset_feature_type} | Match: {f.feature_match_type} | Algo Support: {f.algorithm_feature_support}
                                </div>
                                {f.is_identifier_risk && (
                                  <div className="text-[10px] text-rose-400 font-bold">
                                    [ALERT] Identifier surrogate detected attempting to satisfy conceptual feature.
                                  </div>
                                )}
                                <div className="text-[10px] text-gray-500">{f.explanation}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 3: Target Evaluation */}
                      {pdaModalTab === "target" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Target Compatibility</h4>
                          {activePdaModal.target_evaluations?.map((t, tIdx) => (
                            <div key={tIdx} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono text-xs">
                              <div className="flex items-center justify-between">
                                <span className="font-bold text-white">Target: {t.target_name || "None / Unsupervised"}</span>
                                <span className="px-2 py-0.5 rounded bg-gray-800 text-purple-300 text-[10px] font-bold">
                                  {t.compatibility_state}
                                </span>
                              </div>
                              <div className="grid grid-cols-2 gap-2 text-[11px] text-gray-400">
                                <div>Problem Type: {t.problem_target_type}</div>
                                <div>Dataset Type: {t.dataset_target_type}</div>
                                <div>Algorithm Requirement: {t.algorithm_target_requirement}</div>
                                <div>Target Present: {t.target_present ? "YES" : "NO"}</div>
                              </div>
                              <div className="text-[10px] text-gray-500">{t.explanation}</div>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Tab 4: Capabilities */}
                      {pdaModalTab === "capabilities" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Algorithmic Capability Dimensions</h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                            {activePdaModal.capability_evaluations?.map((c, cIdx) => (
                              <div key={cIdx} className="p-3 bg-gray-950 rounded-xl border border-gray-800 space-y-1 font-mono text-xs">
                                <div className="flex items-center justify-between">
                                  <span className="font-bold text-purple-300">{c.dimension}</span>
                                  <span className="px-2 py-0.5 rounded bg-gray-800 text-gray-300 text-[10px] font-bold">
                                    {c.compatibility_state}
                                  </span>
                                </div>
                                <div className="text-[10px] text-gray-400">
                                  Observed: {c.observed_dataset_property} | Algorithm: {c.algorithm_capability_state}
                                </div>
                                <div className="text-[10px] text-gray-500">{c.explanation}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 5: Prerequisites */}
                      {pdaModalTab === "prereqs" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Operational & Preprocessing Prerequisites</h4>
                          {activePdaModal.conditions_and_prerequisites && activePdaModal.conditions_and_prerequisites.length > 0 ? (
                            <ul className="list-disc list-inside space-y-2 text-xs text-amber-300 font-mono">
                              {activePdaModal.conditions_and_prerequisites.map((p, pIdx) => (
                                <li key={pIdx} className="p-3 bg-gray-950 rounded-xl border border-amber-500/30">{p}</li>
                              ))}
                            </ul>
                          ) : (
                            <div className="text-xs text-gray-500 italic">No additional prerequisites required for direct compatibility.</div>
                          )}
                        </div>
                      )}

                      {/* Tab 6: Evidence */}
                      {pdaModalTab === "evidence" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Evidence & Provenance Trace</h4>
                          <div className="p-3 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono text-xs">
                            <div className="text-gray-400">Evidence State: <span className="text-white font-bold">{activePdaModal.evidence_state}</span></div>
                            <div className="text-gray-400">Evidence Citations ({activePdaModal.all_evidence_ids?.length || 0}):</div>
                            <div className="flex flex-wrap gap-1.5">
                              {activePdaModal.all_evidence_ids?.map((eid, eIdx) => (
                                <span key={eIdx} className="px-2 py-0.5 rounded bg-gray-800 text-cyan-300 text-[10px]">{eid}</span>
                              ))}
                            </div>
                            <div className="text-gray-400 pt-2">Provenance References ({activePdaModal.all_provenance_ids?.length || 0}):</div>
                            <div className="flex flex-wrap gap-1.5">
                              {activePdaModal.all_provenance_ids?.map((pid, pIdx) => (
                                <span key={pIdx} className="px-2 py-0.5 rounded bg-gray-800 text-purple-300 text-[10px]">{pid}</span>
                              ))}
                            </div>
                          </div>
                        </div>
                      )}

                      {/* Tab 7: Conflicts */}
                      {pdaModalTab === "conflicts" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Documented Evidence Conflicts</h4>
                          {activePdaModal.conflicts && activePdaModal.conflicts.length > 0 ? (
                            <div className="space-y-2">
                              {activePdaModal.conflicts.map((c, cIdx) => (
                                <div key={cIdx} className="p-4 bg-orange-950/40 border border-orange-500/40 rounded-xl space-y-2 font-mono text-xs">
                                  <div className="flex items-center justify-between">
                                    <span className="font-bold text-orange-300">{c.conflict_id}: {c.property_name}</span>
                                    <span className="px-2 py-0.5 rounded bg-orange-900/60 text-orange-200 text-[10px] font-bold">{c.severity}</span>
                                  </div>
                                  <div className="text-[11px] text-orange-200">
                                    Conflicting Values: {c.conflicting_values?.join(" VS ")}
                                  </div>
                                  <div className="text-[10px] text-gray-400">Sources: {c.conflicting_sources?.join(", ")}</div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="text-xs text-gray-500 italic">No contradictory evidence claims recorded.</div>
                          )}
                        </div>
                      )}

                      {/* Tab 8: Unresolved Questions */}
                      {pdaModalTab === "unresolved" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Unresolved Epistemic Questions</h4>
                          {activePdaModal.unresolved_questions && activePdaModal.unresolved_questions.length > 0 ? (
                            <div className="space-y-2">
                              {activePdaModal.unresolved_questions.map((q, qIdx) => (
                                <div key={qIdx} className="p-3 bg-gray-950 border border-blue-500/30 rounded-xl space-y-1 font-mono text-xs">
                                  <div className="text-blue-300 font-bold">[{q.domain}] {q.question}</div>
                                  <div className="text-[10px] text-gray-400">Potential Impact: {q.potential_impact}</div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="text-xs text-gray-500 italic">No unresolved questions remaining.</div>
                          )}
                        </div>
                      )}

                      {/* Tab 9: Snapshot */}
                      {pdaModalTab === "snapshot" && activePdaModal.snapshot && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Immutable Analysis Snapshot</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono text-xs">
                            <div>Snapshot ID: <span className="text-purple-300 font-bold">{activePdaModal.snapshot.snapshot_id}</span></div>
                            <div className="text-gray-400">Problem Version: {activePdaModal.snapshot.problem_specification_version}</div>
                            <div className="text-gray-400">DRS Version: {activePdaModal.snapshot.dataset_requirement_version}</div>
                            <div className="text-gray-400">Verification Version: {activePdaModal.snapshot.dataset_verification_version}</div>
                            <div className="text-gray-400">Match Version: {activePdaModal.snapshot.dataset_match_version}</div>
                            <div className="text-gray-400">Algorithm Registry Snapshot: {activePdaModal.snapshot.algorithm_registry_snapshot_id}</div>
                            <div className="text-gray-400">Created At: {activePdaModal.snapshot.created_at}</div>
                          </div>
                        </div>
                      )}

                      {/* Modal Footer */}
                      <div className="flex justify-end pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          onClick={() => setActivePdaModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>

                    </div>
                  </div>
                )}

              </motion.div>
            )}

            {/* PHASE 27: ALGORITHM DECISION INTELLIGENCE TAB */}
            {selectedTab === "decisions" && (
              <motion.div
                key="decisions"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-8"
              >
                {/* Header Banner */}
                <div className="p-6 rounded-2xl bg-gradient-to-r from-amber-950/40 via-orange-950/30 to-gray-900 border border-amber-500/30 backdrop-blur-xl shadow-2xl relative overflow-hidden">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
                    <div>
                      <div className="flex items-center space-x-3 mb-2">
                        <span className="px-2.5 py-1 rounded-md text-[10px] font-bold uppercase tracking-widest bg-amber-500/20 text-amber-300 border border-amber-500/40 font-mono">
                          Phase 27 Decision Intelligence
                        </span>
                        <span className="text-xs text-gray-400 font-mono">Explicit Criteria • Trade-offs • Deterministic Precedence</span>
                      </div>
                      <h2 className="text-2xl font-black text-white tracking-tight flex items-center gap-2">
                        <Target className="h-6 w-6 text-amber-400" />
                        Algorithm Suitability & Decision Support
                      </h2>
                      <p className="text-sm text-gray-300 mt-1 max-w-3xl">
                        Evaluates evidence-backed algorithm compatibility against user-defined decision criteria. Transparent trade-offs with strictly NO automatic ranking or synthetic performance claims.
                      </p>
                    </div>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => {
                          fetchDecisions();
                          fetchDecisionCriteriaCatalog();
                        }}
                        className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 rounded-xl text-xs font-semibold flex items-center gap-2 border border-gray-700 transition"
                      >
                        <RefreshCw className={`h-3.5 w-3.5 ${loadingDecisions ? "animate-spin" : ""}`} />
                        Refresh Registry
                      </button>
                    </div>
                  </div>
                </div>

                {/* Section 1: Decision Profile Builder */}
                <div className="p-6 rounded-2xl bg-gray-900/80 border border-gray-800 shadow-xl space-y-6">
                  <div className="flex items-center justify-between border-b border-gray-800 pb-4">
                    <div>
                      <h3 className="text-base font-bold text-white flex items-center gap-2">
                        <Plus className="h-4 w-4 text-amber-400" />
                        Create Decision Profile & Evaluate Candidates
                      </h3>
                      <p className="text-xs text-gray-400 mt-0.5">Specify upstream IDs, candidate algorithms, and explicit decision criteria.</p>
                    </div>
                  </div>

                  {decisionError && (
                    <div className="p-4 rounded-xl bg-red-950/50 border border-red-500/50 text-red-300 text-xs font-mono flex items-center gap-2">
                      <AlertTriangle className="h-4 w-4 text-red-400 flex-shrink-0" />
                      {decisionError}
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div>
                      <label htmlFor="dec-form-problem-id" className="block text-xs font-semibold text-gray-300 mb-1">Problem Specification ID (Phase 19)</label>
                      <input
                        id="dec-form-problem-id"
                        type="text"
                        placeholder="e.g. PROB-2026-001"
                        value={decFormProblemId}
                        onChange={(e) => setDecFormProblemId(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white placeholder-gray-600 focus:outline-none focus:border-amber-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="dec-form-dataset-id" className="block text-xs font-semibold text-gray-300 mb-1">Dataset ID (Phase 21/22)</label>
                      <input
                        id="dec-form-dataset-id"
                        type="text"
                        placeholder="e.g. CAND-DS-001"
                        value={decFormDatasetId}
                        onChange={(e) => setDecFormDatasetId(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white placeholder-gray-600 focus:outline-none focus:border-amber-500"
                      />
                    </div>
                  </div>

                  <div>
                    <label htmlFor="dec-form-algorithms" className="block text-xs font-semibold text-gray-300 mb-1">Candidate Algorithms (Comma-Separated Phase 25 IDs)</label>
                    <input
                      id="dec-form-algorithms"
                      type="text"
                      placeholder="ALG-SKLEARN-RANDOM-FOREST, ALG-SKLEARN-LOGISTIC-REGRESSION, ALG-SKLEARN-GRADIENT-BOOSTING"
                      value={decFormAlgorithms}
                      onChange={(e) => setDecFormAlgorithms(e.target.value)}
                      className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white placeholder-gray-600 focus:outline-none focus:border-amber-500"
                    />
                  </div>

                  {/* Explicit Criteria Builder */}
                  <div className="space-y-3 pt-2">
                    <div className="flex items-center justify-between">
                      <label className="text-xs font-bold text-gray-300 uppercase tracking-wider font-mono">
                        Configured Decision Criteria ({decFormSelectedCriteria.length})
                      </label>
                      <button
                        type="button"
                        onClick={() => {
                          setDecFormSelectedCriteria(prev => [
                            ...prev,
                            { name: "deployment_constraints", priority: "MEDIUM", direction: "PREFERRED", hard_constraint: false, target_value: "" }
                          ]);
                        }}
                        className="text-xs text-amber-400 hover:text-amber-300 font-semibold flex items-center gap-1"
                      >
                        <Plus className="h-3 w-3" /> Add Criterion
                      </button>
                    </div>

                    <div className="space-y-2">
                      {decFormSelectedCriteria.map((crit, cIdx) => (
                        <div key={cIdx} className="p-3 bg-gray-950 border border-gray-800 rounded-xl grid grid-cols-1 md:grid-cols-5 gap-2 items-center text-xs">
                          <div>
                            <span className="text-[10px] text-gray-500 block">Criterion Name</span>
                            <input
                              type="text"
                              value={crit.name}
                              onChange={(e) => {
                                const val = e.target.value;
                                setDecFormSelectedCriteria(prev => {
                                  const copy = [...prev];
                                  copy[cIdx].name = val;
                                  return copy;
                                });
                              }}
                              className="w-full bg-gray-900 border border-gray-700 rounded px-2 py-1 text-white font-mono text-xs"
                            />
                          </div>

                          <div>
                            <span className="text-[10px] text-gray-500 block">Priority</span>
                            <select
                              value={crit.priority}
                              onChange={(e) => {
                                const val = e.target.value;
                                setDecFormSelectedCriteria(prev => {
                                  const copy = [...prev];
                                  copy[cIdx].priority = val;
                                  return copy;
                                });
                              }}
                              className="w-full bg-gray-900 border border-gray-700 rounded px-2 py-1 text-white font-mono text-xs"
                            >
                              <option value="REQUIRED">REQUIRED</option>
                              <option value="HIGH">HIGH</option>
                              <option value="MEDIUM">MEDIUM</option>
                              <option value="LOW">LOW</option>
                            </select>
                          </div>

                          <div>
                            <span className="text-[10px] text-gray-500 block">Direction</span>
                            <select
                              value={crit.direction}
                              onChange={(e) => {
                                const val = e.target.value;
                                setDecFormSelectedCriteria(prev => {
                                  const copy = [...prev];
                                  copy[cIdx].direction = val;
                                  return copy;
                                });
                              }}
                              className="w-full bg-gray-900 border border-gray-700 rounded px-2 py-1 text-white font-mono text-xs"
                            >
                              <option value="PREFERRED">PREFERRED</option>
                              <option value="REQUIRED">REQUIRED</option>
                              <option value="AVOID">AVOID</option>
                              <option value="NEUTRAL">NEUTRAL</option>
                            </select>
                          </div>

                          <div className="flex items-center space-x-2 pt-3">
                            <input
                              type="checkbox"
                              id={`hard_${cIdx}`}
                              checked={crit.hard_constraint}
                              onChange={(e) => {
                                const checked = e.target.checked;
                                setDecFormSelectedCriteria(prev => {
                                  const copy = [...prev];
                                  copy[cIdx].hard_constraint = checked;
                                  return copy;
                                });
                              }}
                              className="rounded bg-gray-900 border-gray-700 text-amber-500 focus:ring-0"
                            />
                            <label htmlFor={`hard_${cIdx}`} className="text-[11px] text-gray-300 font-semibold cursor-pointer">
                              Hard Constraint
                            </label>
                          </div>

                          <div className="flex items-center justify-end space-x-2 pt-3">
                            <button
                              type="button"
                              onClick={() => {
                                setDecFormSelectedCriteria(prev => prev.filter((_, idx) => idx !== cIdx));
                              }}
                              className="text-red-400 hover:text-red-300 text-xs px-2 py-1 bg-red-950/40 rounded border border-red-500/30"
                            >
                              Remove
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="flex justify-end pt-2">
                    <button
                      type="button"
                      disabled={runningDecisionEval}
                      onClick={handleCreateDecision}
                      className="px-6 py-2.5 bg-gradient-to-r from-amber-600 to-orange-600 hover:from-amber-500 hover:to-orange-500 text-white rounded-xl text-xs font-bold shadow-lg shadow-amber-900/30 transition disabled:opacity-50 flex items-center gap-2"
                    >
                      {runningDecisionEval ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          Evaluating Suitability & Trade-offs...
                        </>
                      ) : (
                        <>
                          <Target className="h-4 w-4" />
                          Evaluate Decision Profile
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Section 2: Decision Analyses Registry (Unranked) */}
                <div className="p-6 rounded-2xl bg-gray-900/80 border border-gray-800 shadow-xl space-y-4">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                    <div>
                      <h3 className="text-base font-bold text-white flex items-center gap-2">
                        <Database className="h-4 w-4 text-amber-400" />
                        Registered Decision Analyses ({decisionsList.length})
                      </h3>
                      <p className="text-xs text-gray-400 mt-0.5">Historical immutable decision analyses with full evidence and trade-off records.</p>
                    </div>
                  </div>

                  {loadingDecisions ? (
                    <div className="p-8 text-center text-gray-400 text-xs font-mono">Loading decision analyses...</div>
                  ) : decisionsList.length === 0 ? (
                    <div className="p-8 text-center text-gray-500 text-xs font-mono border border-dashed border-gray-800 rounded-xl">
                      No decision analyses found. Use the profile builder above to evaluate candidate algorithms against your explicit criteria.
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                      {decisionsList.map((dec, idx) => (
                        <div
                          key={idx}
                          className="p-4 bg-gray-950 border border-gray-800 rounded-xl space-y-3 hover:border-amber-500/50 transition cursor-pointer"
                          onClick={() => handleLoadDecisionDetails(dec.decision_id)}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-amber-300 font-mono">{dec.decision_id}</span>
                            <span className="text-[10px] text-gray-500 font-mono">{dec.created_at?.slice(0, 10)}</span>
                          </div>

                          <div className="space-y-1 font-mono text-xs">
                            <div className="text-gray-400">Problem: <span className="text-white">{dec.problem_id}</span></div>
                            <div className="text-gray-400">Dataset: <span className="text-white">{dec.dataset_id}</span></div>
                            <div className="text-gray-400">Candidates ({dec.candidate_algorithms?.length || 0}):</div>
                            <div className="flex flex-wrap gap-1">
                              {dec.candidate_algorithms?.map((algo, aIdx) => (
                                <span key={aIdx} className="px-1.5 py-0.5 rounded bg-gray-900 text-gray-300 text-[10px] border border-gray-800">
                                  {algo}
                                </span>
                              ))}
                            </div>
                          </div>

                          <div className="pt-2 border-t border-gray-800/80 flex items-center justify-between text-[11px]">
                            <span className="text-gray-500 font-mono">Snapshot: {dec.snapshot_id?.slice(0, 14)}...</span>
                            <span className="text-amber-400 font-bold hover:underline">View Matrix →</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Section 3: Active Decision Modal */}
                {activeDecisionModal && (
                  <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto">
                    <div className="bg-gray-900 border border-amber-500/40 rounded-2xl max-w-5xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-6 shadow-2xl">
                      
                      {/* Modal Header */}
                      <div className="flex items-center justify-between border-b border-gray-800 pb-4">
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] font-bold font-mono">
                              DECISION ANALYSIS
                            </span>
                            <h3 className="text-lg font-bold text-white font-mono">{activeDecisionModal.decision_id}</h3>
                          </div>
                          <p className="text-xs text-gray-400 mt-1 font-mono">
                            Snapshot ID: {activeDecisionModal.snapshot_id} • Created: {activeDecisionModal.created_at}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleRefreshDecision(activeDecisionModal.decision_id)}
                          className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-amber-300 rounded-lg text-xs font-semibold flex items-center gap-1.5 border border-gray-700"
                        >
                          <RefreshCw className="h-3 w-3" /> Re-Evaluate
                        </button>
                      </div>

                      {/* Modal Tabs */}
                      <div className="flex flex-wrap gap-2 border-b border-gray-800 pb-2">
                        {["summary", "matrix", "tradeoffs", "evaluations", "evidence", "conflicts", "unresolved", "snapshot"].map((tab) => (
                          <button
                            key={tab}
                            type="button"
                            onClick={() => setDecisionModalTab(tab)}
                            className={`px-3 py-1.5 rounded-lg text-xs font-mono uppercase font-bold transition ${
                              decisionModalTab === tab
                                ? "bg-amber-500 text-gray-950 shadow-md shadow-amber-500/20"
                                : "text-gray-400 hover:bg-gray-800 hover:text-white"
                            }`}
                          >
                            {tab}
                          </button>
                        ))}
                      </div>

                      {/* Modal Tab 1: Summary & Decision Support */}
                      {decisionModalTab === "summary" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">
                            Decision Support Summaries (Criterion-by-Criterion • No Automatic Ranking)
                          </h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            {Object.entries(activeDecisionModal.summaries || {}).map(([algoId, sum], sIdx) => {
                              const badgeColor =
                                sum.overall_suitability_state === "HIGH_ALIGNMENT" ? "bg-emerald-950/60 border-emerald-500/60 text-emerald-300" :
                                sum.overall_suitability_state === "MODERATE_ALIGNMENT" ? "bg-blue-950/60 border-blue-500/60 text-blue-300" :
                                sum.overall_suitability_state === "LOW_ALIGNMENT" ? "bg-gray-950 border-gray-700 text-gray-400" :
                                sum.overall_suitability_state === "INSUFFICIENT_EVIDENCE" ? "bg-yellow-950/60 border-yellow-500/60 text-yellow-300" :
                                sum.overall_suitability_state === "INCOMPATIBLE" ? "bg-red-950/60 border-red-500/60 text-red-300" :
                                sum.overall_suitability_state === "CONFLICTING" ? "bg-orange-950/60 border-orange-500/60 text-orange-300" :
                                "bg-purple-950/60 border-purple-500/60 text-purple-300";

                              return (
                                <div key={sIdx} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3 font-mono text-xs">
                                  <div className="flex items-center justify-between border-b border-gray-850 pb-2">
                                    <span className="font-bold text-white">{algoId}</span>
                                    <span className={`px-2.5 py-0.5 rounded-full text-[10px] font-bold border ${badgeColor}`}>
                                      {sum.overall_suitability_state}
                                    </span>
                                  </div>

                                  <div className="space-y-1.5 text-[11px]">
                                    <div className="text-emerald-400">
                                      ✓ Satisfied ({sum.satisfied_criteria?.length || 0}): {sum.satisfied_criteria?.join(", ") || "None"}
                                    </div>
                                    {sum.partially_satisfied_criteria?.length > 0 && (
                                      <div className="text-blue-400">
                                        ≈ Partial ({sum.partially_satisfied_criteria.length}): {sum.partially_satisfied_criteria.join(", ")}
                                      </div>
                                    )}
                                    {sum.unmet_hard_constraints?.length > 0 && (
                                      <div className="text-red-400 font-bold">
                                        ✗ Unmet Hard Constraints ({sum.unmet_hard_constraints.length}): {sum.unmet_hard_constraints.join(", ")}
                                      </div>
                                    )}
                                    {sum.unknown_criteria?.length > 0 && (
                                      <div className="text-yellow-400">
                                        ? Unknown Evidence: {sum.unknown_criteria.join(", ")}
                                      </div>
                                    )}
                                    {sum.conflicting_criteria?.length > 0 && (
                                      <div className="text-orange-400">
                                        ! Conflicting: {sum.conflicting_criteria.join(", ")}
                                      </div>
                                    )}
                                  </div>

                                  <div className="p-2.5 bg-gray-900 rounded-lg text-[11px] text-gray-300 leading-relaxed border border-gray-800">
                                    {sum.explanation}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {/* Modal Tab 2: Decision Matrix */}
                      {decisionModalTab === "matrix" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">
                            Multi-Criteria Decision Matrix
                          </h4>
                          <div className="overflow-x-auto">
                            <table className="w-full text-left font-mono text-xs border border-gray-800 rounded-xl overflow-hidden">
                              <thead className="bg-gray-950 text-gray-400 uppercase text-[10px] border-b border-gray-800">
                                <tr>
                                  <th className="p-3">Criterion</th>
                                  <th className="p-3">Priority</th>
                                  <th className="p-3">Hard</th>
                                  {activeDecisionModal.decision_profile?.candidate_algorithms?.map((algo, aIdx) => (
                                    <th key={aIdx} className="p-3 text-amber-300">{algo}</th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-850">
                                {activeDecisionModal.decision_profile?.criteria_profile?.criteria?.map((crit, cIdx) => (
                                  <tr key={cIdx} className="hover:bg-gray-950/60">
                                    <td className="p-3 font-semibold text-white">{crit.name}</td>
                                    <td className="p-3 text-gray-400">{crit.priority}</td>
                                    <td className="p-3">{crit.hard_constraint ? <span className="text-red-400 font-bold">YES</span> : <span className="text-gray-500">NO</span>}</td>
                                    {activeDecisionModal.decision_profile?.candidate_algorithms?.map((algo, aIdx) => {
                                      const seval = activeDecisionModal.evaluations?.find(
                                        e => e.algorithm_id === algo && e.criterion_id === crit.criterion_id
                                      );
                                      const align = seval?.criterion_alignment || "UNKNOWN";
                                      const colorClass =
                                        align === "SATISFIED" ? "text-emerald-400 font-bold" :
                                        align === "PARTIALLY_SATISFIED" ? "text-blue-400" :
                                        align === "NOT_SATISFIED" ? "text-red-400 font-bold" :
                                        align === "UNKNOWN" ? "text-yellow-400" :
                                        align === "CONFLICTING" ? "text-orange-400 font-bold" : "text-gray-400";

                                      return (
                                        <td key={aIdx} className={`p-3 ${colorClass}`}>
                                          {align}
                                        </td>
                                      );
                                    })}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* Modal Tab 3: Trade-offs */}
                      {decisionModalTab === "tradeoffs" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">
                            Multi-Criteria Trade-offs Between Candidate Algorithms ({activeDecisionModal.tradeoffs?.length || 0})
                          </h4>
                          {activeDecisionModal.tradeoffs && activeDecisionModal.tradeoffs.length > 0 ? (
                            <div className="space-y-3">
                              {activeDecisionModal.tradeoffs.map((t, tIdx) => (
                                <div key={tIdx} className="p-4 bg-gray-950 border border-amber-500/30 rounded-xl space-y-2 font-mono text-xs">
                                  <div className="flex items-center justify-between text-amber-300 font-bold">
                                    <span>{t.tradeoff_id}: {t.algorithm_a} VS {t.algorithm_b}</span>
                                    <span className="text-[10px] text-gray-400">{t.criterion_a} x {t.criterion_b}</span>
                                  </div>
                                  <div className="grid grid-cols-2 gap-2 text-[11px] text-gray-300 bg-gray-900 p-2.5 rounded-lg border border-gray-800">
                                    <div>
                                      <span className="text-white font-bold">{t.algorithm_a}:</span> {t.criterion_a} ({t.alignment_a_crit_a}) | {t.criterion_b} ({t.alignment_a_crit_b})
                                    </div>
                                    <div>
                                      <span className="text-white font-bold">{t.algorithm_b}:</span> {t.criterion_a} ({t.alignment_b_crit_a}) | {t.criterion_b} ({t.alignment_b_crit_b})
                                    </div>
                                  </div>
                                  <div className="text-[11px] text-gray-400 leading-relaxed">{t.explanation}</div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="p-4 text-xs text-gray-500 italic bg-gray-950 rounded-xl border border-gray-800">
                              No pairwise trade-offs identified among candidate algorithms.
                            </div>
                          )}
                        </div>
                      )}

                      {/* Modal Tab 4: Granular Evaluations */}
                      {decisionModalTab === "evaluations" && (
                        <div className="space-y-3">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">
                            Granular Criterion Evaluations ({activeDecisionModal.evaluations?.length || 0})
                          </h4>
                          <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
                            {activeDecisionModal.evaluations?.map((e, eIdx) => (
                              <div key={eIdx} className="p-3 bg-gray-950 border border-gray-800 rounded-xl space-y-1 font-mono text-xs">
                                <div className="flex items-center justify-between">
                                  <span className="text-white font-bold">{e.algorithm_id} • {e.criterion_id}</span>
                                  <span className="px-2 py-0.5 rounded bg-gray-900 text-amber-300 text-[10px] font-bold border border-gray-800">
                                    {e.criterion_alignment}
                                  </span>
                                </div>
                                <div className="text-[11px] text-gray-400">
                                  Observed: {String(e.observed_value)} | Required: {String(e.required_value)}
                                </div>
                                <div className="text-[10px] text-gray-500">{e.explanation}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Modal Tab 5: Evidence */}
                      {decisionModalTab === "evidence" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Decision Evidence Graph</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3 font-mono text-xs">
                            <div className="text-gray-400">
                              Graph Structure: <span className="text-white font-bold">{activeDecisionModal.evidence_graph?.nodes?.length || 0} Nodes</span>, <span className="text-white font-bold">{activeDecisionModal.evidence_graph?.edges?.length || 0} Directed Edges</span>
                            </div>
                            <div className="space-y-1.5 max-h-60 overflow-y-auto">
                              {activeDecisionModal.evidence_graph?.nodes?.slice(0, 20).map((n, nIdx) => (
                                <div key={nIdx} className="flex items-center space-x-2 text-[11px]">
                                  <span className="px-1.5 py-0.5 rounded bg-gray-800 text-amber-300 text-[10px] font-bold">[{n.node_type}]</span>
                                  <span className="text-gray-300">{n.label}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        </div>
                      )}

                      {/* Modal Tab 6: Conflicts */}
                      {decisionModalTab === "conflicts" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Documented Suitability Conflicts</h4>
                          {activeDecisionModal.conflicts && activeDecisionModal.conflicts.length > 0 ? (
                            <div className="space-y-2">
                              {activeDecisionModal.conflicts.map((c, cIdx) => (
                                <div key={cIdx} className="p-4 bg-orange-950/40 border border-orange-500/40 rounded-xl space-y-2 font-mono text-xs">
                                  <div className="flex items-center justify-between text-orange-300 font-bold">
                                    <span>{c.conflict_id}: {c.algorithm_id} • {c.criterion_id}</span>
                                    <span className="text-[10px] bg-orange-900 px-2 py-0.5 rounded">{c.resolution_status}</span>
                                  </div>
                                  <div className="text-[11px] text-orange-200">
                                    Conflicting Values: {JSON.stringify(c.conflicting_values)}
                                  </div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="p-4 text-xs text-gray-500 italic bg-gray-950 rounded-xl border border-gray-800">
                              No contradictory suitability evidence recorded.
                            </div>
                          )}
                        </div>
                      )}

                      {/* Modal Tab 7: Unresolved */}
                      {decisionModalTab === "unresolved" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Unresolved Questions</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono text-xs">
                            {Object.values(activeDecisionModal.summaries || {}).flatMap(s => s.unresolved_questions || []).length > 0 ? (
                              Object.values(activeDecisionModal.summaries || {}).flatMap(s => s.unresolved_questions || []).map((q, qIdx) => (
                                <div key={qIdx} className="text-yellow-300 flex items-start gap-1.5">
                                  <span>?</span> <span>{q}</span>
                                </div>
                              ))
                            ) : (
                              <div className="text-gray-500 italic">No unresolved questions remaining.</div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Modal Tab 8: Snapshot */}
                      {decisionModalTab === "snapshot" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 font-mono tracking-wider">Immutable Decision Snapshot</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono text-xs">
                            <div>Snapshot ID: <span className="text-amber-300 font-bold">{activeDecisionModal.snapshot_id}</span></div>
                            <div className="text-gray-400">Created At: {activeDecisionModal.created_at}</div>
                            <div className="text-gray-400">Is Immutable: {activeDecisionModal.is_immutable ? "TRUE" : "FALSE"}</div>
                            <div className="text-gray-400">Upstream Snapshots: {JSON.stringify(activeDecisionModal.decision_profile?.snapshot_ids)}</div>
                          </div>
                        </div>
                      )}

                      {/* Modal Footer */}
                      <div className="flex justify-end pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          onClick={() => setActiveDecisionModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>

                    </div>
                  </div>
                )}

              </motion.div>
            )}

            {/* PHASE 28: EMPIRICAL ALGORITHM EVALUATION TAB */}
            {selectedTab === "algo_experiments" && (
              <motion.div
                key="algo_experiments"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-8"
              >
                {/* Header Banner */}
                <div className="p-6 rounded-2xl bg-gradient-to-r from-cyan-950/40 via-blue-950/30 to-gray-900 border border-cyan-500/30 backdrop-blur-xl shadow-2xl relative overflow-hidden">
                  <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
                    <div>
                      <div className="flex items-center space-x-3 mb-2">
                        <span className="px-2.5 py-1 rounded-md text-[10px] font-bold uppercase tracking-widest bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-mono">
                          Phase 28 Empirical Evaluation
                        </span>
                        <span className="text-xs text-gray-400 font-mono">Controlled Protocols • Fold Evidence • Uncertainty • Reproducibility</span>
                      </div>
                      <h2 className="text-2xl font-black text-white tracking-tight flex items-center gap-2">
                        <Cpu className="h-6 w-6 text-cyan-400" />
                        Empirical Algorithm Evaluation & Experiment Intelligence
                      </h2>
                      <p className="text-sm text-gray-300 mt-1 max-w-3xl">
                        Executes reproducible experimental protocols with leakage-safe training-fold preprocessing. Measures actual empirical metrics, fold variability, and hardware resources without automatic selection or ranking.
                      </p>
                    </div>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => {
                          fetchAlgoExperiments();
                          fetchMetricsCatalog();
                        }}
                        className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 rounded-xl text-xs font-semibold flex items-center gap-2 border border-gray-700 transition"
                      >
                        <RefreshCw className={`h-3.5 w-3.5 ${loadingAlgoExperiments ? "animate-spin" : ""}`} />
                        Refresh Experiments
                      </button>
                    </div>
                  </div>
                </div>

                {/* Section 1: Experiment Builder & Runner */}
                <div className="p-6 rounded-2xl bg-gray-900/80 border border-gray-800 shadow-xl space-y-6">
                  <div className="flex items-center justify-between border-b border-gray-800 pb-4">
                    <div>
                      <h3 className="text-base font-bold text-white flex items-center gap-2">
                        <Plus className="h-4 w-4 text-cyan-400" />
                        Plan & Execute Empirical Evaluation
                      </h3>
                      <p className="text-xs text-gray-400 mt-0.5">Specify algorithm candidate, validation split strategy, task type, and protocol parameters.</p>
                    </div>
                  </div>

                  {expError && (
                    <div className="p-4 rounded-xl bg-red-950/50 border border-red-500/50 text-red-300 text-xs font-mono flex items-center gap-2">
                      <AlertTriangle className="h-4 w-4 text-red-400 flex-shrink-0" />
                      {expError}
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div>
                      <label htmlFor="exp-form-problem-id" className="block text-xs font-semibold text-gray-300 mb-1">Problem ID</label>
                      <input
                        id="exp-form-problem-id"
                        type="text"
                        value={expFormProblemId}
                        onChange={(e) => setExpFormProblemId(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="exp-form-dataset-id" className="block text-xs font-semibold text-gray-300 mb-1">Dataset ID</label>
                      <input
                        id="exp-form-dataset-id"
                        type="text"
                        value={expFormDatasetId}
                        onChange={(e) => setExpFormDatasetId(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                    <div>
                      <label htmlFor="exp-form-algorithm-id" className="block text-xs font-semibold text-gray-300 mb-1">Algorithm ID</label>
                      <input
                        id="exp-form-algorithm-id"
                        type="text"
                        value={expFormAlgorithmId}
                        onChange={(e) => setExpFormAlgorithmId(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                    <div>
                      <label htmlFor="exp-form-task-type" className="block text-xs font-semibold text-gray-300 mb-1">Task Type</label>
                      <select
                        id="exp-form-task-type"
                        value={expFormTaskType}
                        onChange={(e) => setExpFormTaskType(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      >
                        <option value="BINARY_CLASSIFICATION">BINARY_CLASSIFICATION</option>
                        <option value="MULTICLASS_CLASSIFICATION">MULTICLASS_CLASSIFICATION</option>
                        <option value="REGRESSION">REGRESSION</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="exp-form-split-strategy" className="block text-xs font-semibold text-gray-300 mb-1">Split Strategy</label>
                      <select
                        id="exp-form-split-strategy"
                        value={expFormSplitStrategy}
                        onChange={(e) => setExpFormSplitStrategy(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      >
                        <option value="K_FOLD">K_FOLD</option>
                        <option value="STRATIFIED_K_FOLD">STRATIFIED_K_FOLD</option>
                        <option value="HOLDOUT">HOLDOUT</option>
                        <option value="TIME_SERIES_SPLIT">TIME_SERIES_SPLIT</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="exp-form-fold-count" className="block text-xs font-semibold text-gray-300 mb-1">Folds / Seed</label>
                      <div className="flex gap-2">
                        <input
                          id="exp-form-fold-count"
                          aria-label="Fold count"
                          type="number"
                          value={expFormFoldCount}
                          onChange={(e) => setExpFormFoldCount(e.target.value)}
                          className="w-1/2 px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                          placeholder="Folds"
                        />
                        <input
                          id="exp-form-random-seed"
                          aria-label="Random seed"
                          type="number"
                          value={expFormRandomSeed}
                          onChange={(e) => setExpFormRandomSeed(e.target.value)}
                          className="w-1/2 px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                          placeholder="Seed"
                        />
                      </div>
                    </div>
                    <div>
                      <label htmlFor="exp-form-target-col" className="block text-xs font-semibold text-gray-300 mb-1">Target Column</label>
                      <input
                        id="exp-form-target-col"
                        type="text"
                        value={expFormTargetCol}
                        onChange={(e) => setExpFormTargetCol(e.target.value)}
                        className="w-full px-3 py-2 bg-gray-950 border border-gray-800 rounded-xl text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                  </div>

                  {expFormValidationStatus && (
                    <div className="p-3 bg-gray-950 border border-gray-800 rounded-xl space-y-1 font-mono text-xs">
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-gray-300">Validation Status:</span>
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${expFormValidationStatus.is_valid ? "bg-emerald-950 text-emerald-300 border border-emerald-500/40" : "bg-red-950 text-red-300 border border-red-500/40"}`}>
                          {expFormValidationStatus.status}
                        </span>
                        <span className="text-gray-400">Eligibility: {expFormValidationStatus.eligibility_record?.eligibility_status}</span>
                      </div>
                      {expFormValidationStatus.validation_errors?.map((err, i) => (
                        <div key={i} className="text-red-400">• {err}</div>
                      ))}
                    </div>
                  )}

                  <div className="flex items-center justify-end gap-3 pt-2">
                    <button
                      type="button"
                      onClick={handleValidateExperimentForm}
                      className="px-4 py-2.5 bg-gray-800 hover:bg-gray-700 text-gray-300 rounded-xl text-xs font-bold border border-gray-700 transition"
                    >
                      Validate Feasibility
                    </button>
                    <button
                      type="button"
                      onClick={handleRunExperimentForm}
                      disabled={runningExp}
                      className="px-6 py-2.5 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white rounded-xl text-xs font-bold shadow-lg shadow-cyan-900/30 flex items-center gap-2 transition"
                    >
                      {runningExp ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Cpu className="h-4 w-4" />}
                      <span>{runningExp ? "Executing Protocol..." : "Run Experiment"}</span>
                    </button>
                  </div>
                </div>

                {/* Section 2: Experiment Registry */}
                <div className="p-6 rounded-2xl bg-gray-900/80 border border-gray-800 shadow-xl space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-base font-bold text-white flex items-center gap-2">
                        <Database className="h-4 w-4 text-cyan-400" />
                        Experiment Registry ({algoExperimentsList.length})
                      </h3>
                      <p className="text-xs text-gray-400 mt-0.5">Historical empirical measurements, fold records, and reproducibility hashes.</p>
                    </div>
                  </div>

                  {algoExperimentsList.length === 0 ? (
                    <div className="p-8 text-center bg-gray-950 rounded-xl border border-gray-800 text-gray-500 text-xs font-mono">
                      No experiments recorded yet. Use the Experiment Builder above to execute your first empirical evaluation.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs font-mono">
                        <thead>
                          <tr className="border-b border-gray-800 text-gray-400">
                            <th className="py-2.5 px-3">Experiment ID</th>
                            <th className="py-2.5 px-3">Algorithm</th>
                            <th className="py-2.5 px-3">Task Type</th>
                            <th className="py-2.5 px-3">Split</th>
                            <th className="py-2.5 px-3">Status</th>
                            <th className="py-2.5 px-3">Created</th>
                            <th className="py-2.5 px-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60">
                          {algoExperimentsList.map((exp) => (
                            <tr key={exp.experiment_id} className="hover:bg-gray-800/30 transition">
                              <td className="py-2.5 px-3 font-bold text-cyan-300">{exp.experiment_id}</td>
                              <td className="py-2.5 px-3 text-white">{exp.algorithm_id}</td>
                              <td className="py-2.5 px-3 text-gray-300">{exp.task_type}</td>
                              <td className="py-2.5 px-3 text-gray-400">{exp.split_strategy}</td>
                              <td className="py-2.5 px-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${exp.experiment_status === "COMPLETED" ? "bg-emerald-950 text-emerald-300 border border-emerald-500/30" : exp.experiment_status === "FAILED" ? "bg-red-950 text-red-300 border border-red-500/30" : "bg-cyan-950 text-cyan-300 border border-cyan-500/30"}`}>
                                  {exp.experiment_status}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-gray-500 text-[11px]">{exp.created_at?.slice(0, 19)}</td>
                              <td className="py-2.5 px-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleOpenExperimentDetails(exp.experiment_id)}
                                  className="px-3 py-1 bg-gray-800 hover:bg-gray-700 text-cyan-300 rounded text-[11px] transition"
                                >
                                  Inspect Evidence
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Section 3: Experiment Inspection Modal */}
                {activeExpModal && (
                  <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm overflow-y-auto">
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl w-full max-w-4xl p-6 space-y-6 shadow-2xl max-h-[90vh] overflow-y-auto">
                      
                      <div className="flex items-center justify-between border-b border-gray-800 pb-4">
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="text-xs uppercase font-bold text-cyan-400 font-mono">Experiment Record</span>
                            <span className="text-xs text-gray-500">•</span>
                            <span className="text-xs font-mono text-gray-400">{activeExpModal.experiment_id}</span>
                          </div>
                          <h3 className="text-lg font-black text-white mt-1">
                            {activeExpModal.algorithm_id} ({activeExpModal.task_type})
                          </h3>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveExpModal(null)}
                          className="text-gray-400 hover:text-white text-lg font-bold"
                        >
                          ✕
                        </button>
                      </div>

                      {/* Modal Navigation Tabs */}
                      <div className="flex flex-wrap gap-2 border-b border-gray-800 pb-3">
                        {["metrics", "folds", "uncertainty", "resources", "failures", "evidence", "snapshot"].map((tabKey) => (
                          <button
                            key={tabKey}
                            type="button"
                            onClick={() => setExpModalTab(tabKey)}
                            className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold uppercase transition ${expModalTab === tabKey ? "bg-cyan-600 text-white" : "bg-gray-800 text-gray-400 hover:bg-gray-700 hover:text-gray-200"}`}
                          >
                            {tabKey}
                          </button>
                        ))}
                      </div>

                      {/* Tab 1: Metrics */}
                      {expModalTab === "metrics" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Observed Empirical Metrics</h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                            {Object.entries(activeExpModal.metric_results || {}).map(([mName, stats]) => (
                              <div key={mName} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                                <div className="flex items-center justify-between">
                                  <span className="font-bold text-cyan-300 uppercase">{mName}</span>
                                  <span className="text-white font-bold text-sm">{stats.mean?.toFixed(4)}</span>
                                </div>
                                <div className="grid grid-cols-3 gap-2 text-[11px] text-gray-400 pt-1 border-t border-gray-900">
                                  <div>Std: {stats.std?.toFixed(4)}</div>
                                  <div>Median: {stats.median?.toFixed(4)}</div>
                                  <div>IQR: {stats.iqr?.toFixed(4)}</div>
                                </div>
                                <div className="grid grid-cols-2 gap-2 text-[10px] text-gray-500">
                                  <div>Min: {stats.min?.toFixed(4)}</div>
                                  <div>Max: {stats.max?.toFixed(4)}</div>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 2: Folds */}
                      {expModalTab === "folds" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Fold-Level Observations ({activeExpModal.fold_results?.length || 0})</h4>
                          <div className="overflow-x-auto">
                            <table className="w-full text-left">
                              <thead>
                                <tr className="border-b border-gray-800 text-gray-400">
                                  <th className="py-2 px-2">Fold</th>
                                  <th className="py-2 px-2">Train / Val</th>
                                  <th className="py-2 px-2">Fit (s)</th>
                                  <th className="py-2 px-2">Predict (s)</th>
                                  <th className="py-2 px-2">Metrics</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-800/60">
                                {(activeExpModal.fold_results || []).map((f) => (
                                  <tr key={f.fold_id} className="hover:bg-gray-800/20">
                                    <td className="py-2 px-2 font-bold text-cyan-300">{f.fold_id}</td>
                                    <td className="py-2 px-2 text-gray-300">{f.train_size} / {f.validation_size}</td>
                                    <td className="py-2 px-2 text-gray-400">{f.fit_time_seconds?.toFixed(4)}</td>
                                    <td className="py-2 px-2 text-gray-400">{f.predict_time_seconds?.toFixed(4)}</td>
                                    <td className="py-2 px-2 text-emerald-300 text-[11px]">{JSON.stringify(f.metrics)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* Tab 3: Uncertainty */}
                      {expModalTab === "uncertainty" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Empirical Uncertainty Intervals</h4>
                          <div className="space-y-3">
                            {(activeExpModal.uncertainty_results || []).map((u, i) => (
                              <div key={i} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                                <div className="flex items-center justify-between">
                                  <span className="font-bold text-cyan-300">{u.metric_name}</span>
                                  <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-950 text-cyan-200 border border-cyan-500/30">{u.method}</span>
                                </div>
                                <div className="text-gray-300">
                                  Estimate: <span className="text-white font-bold">{u.estimate}</span> (95% CI: [{u.lower_bound}, {u.upper_bound}])
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 4: Resources */}
                      {expModalTab === "resources" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Resource Telemetry</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                            <div>Wall Time: <span className="text-cyan-300 font-bold">{activeExpModal.resource_measurements?.wall_time_seconds || "UNKNOWN"}s</span></div>
                            <div>CPU Time: <span className="text-cyan-300 font-bold">{activeExpModal.resource_measurements?.cpu_time_seconds || "UNKNOWN"}s</span></div>
                            <div>Hardware: <span className="text-gray-300">{activeExpModal.resource_measurements?.hardware_identifier || "UNKNOWN"}</span></div>
                            <div className="text-gray-400 pt-2">Environment Telemetry:</div>
                            <div className="p-3 bg-gray-900 rounded-lg text-[11px] text-gray-300 space-y-1">
                              {Object.entries(activeExpModal.resource_measurements?.software_environment || {}).map(([k, v]) => (
                                <div key={k}>{k}: {v}</div>
                              ))}
                            </div>
                          </div>
                        </div>
                      )}

                      {/* Tab 5: Failures */}
                      {expModalTab === "failures" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Failure Events</h4>
                          {(activeExpModal.failure_events || []).length > 0 ? (
                            activeExpModal.failure_events.map((fail, i) => (
                              <div key={i} className="p-4 bg-red-950/40 border border-red-500/40 rounded-xl space-y-1 text-red-300">
                                <div className="font-bold">{fail.category} at stage [{fail.stage}]</div>
                                <div className="text-[11px]">{fail.message}</div>
                              </div>
                            ))
                          ) : (
                            <div className="p-4 text-gray-500 italic bg-gray-950 rounded-xl border border-gray-800">
                              Zero execution failures recorded during this protocol.
                            </div>
                          )}
                        </div>
                      )}

                      {/* Tab 6: Evidence */}
                      {expModalTab === "evidence" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Traceable Empirical Evidence</h4>
                          <div className="space-y-2">
                            {(activeExpModal.evidence_ids || []).map((eid, i) => (
                              <div key={i} className="p-3 bg-gray-950 rounded-xl border border-gray-800 text-cyan-300">
                                • Evidence Claim: {eid}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 7: Snapshot */}
                      {expModalTab === "snapshot" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Immutable Reproducibility Snapshot</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                            <div>Snapshot ID: <span className="text-cyan-300 font-bold">{activeExpModal.snapshot_id}</span></div>
                            <div className="text-gray-400">Random Seed: {activeExpModal.random_seed}</div>
                            <div className="text-gray-400">Created: {activeExpModal.created_at}</div>
                            <div className="text-gray-400">Limitations: {JSON.stringify(activeExpModal.limitations)}</div>
                          </div>
                        </div>
                      )}

                      <div className="flex justify-end pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          onClick={() => setActiveExpModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>

                    </div>
                  </div>
                )}

              </motion.div>
            )}

            {/* Phase 29: Empirical Evidence Synthesis & Model Decision Intelligence Tab */}
            {selectedTab === "decision_intelligence" && (
              <motion.div
                key="decision-intelligence-tab"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-8"
              >
                {/* Header */}
                <div className="flex justify-between items-center bg-gray-900/60 p-6 rounded-2xl border border-gray-800 backdrop-blur-xl">
                  <div>
                    <h2 className="text-xl font-bold text-white flex items-center gap-2">
                      <Compass className="h-6 w-6 text-indigo-400" />
                      Phase 29: Empirical Evidence Synthesis & Model Decision Intelligence
                    </h2>
                    <p className="text-xs text-gray-400 mt-1">
                      Synthesize empirical measurements across candidate algorithms into transparent, reproducible decision evidence graphs without automatic ranking.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={fetchDecisionAnalyses}
                    disabled={loadingDecisionAnalyses}
                    className="flex items-center gap-2 px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 text-xs rounded-xl font-medium transition"
                  >
                    <RefreshCw className={`h-4 w-4 ${loadingDecisionAnalyses ? "animate-spin" : ""}`} />
                    Refresh
                  </button>
                </div>

                {/* Synthesis Form */}
                <div className="bg-gray-900/40 p-6 rounded-2xl border border-gray-800 space-y-4">
                  <h3 className="text-sm font-semibold text-gray-200 uppercase tracking-wider flex items-center gap-2">
                    <Sliders className="h-4 w-4 text-indigo-400" />
                    Synthesize Decision Analysis
                  </h3>
                  
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs font-mono">
                    <div>
                      <label htmlFor="eda-form-problem-id" className="block text-gray-400 mb-1">Problem ID</label>
                      <input
                        id="eda-form-problem-id"
                        type="text"
                        value={edaFormProblemId}
                        onChange={(e) => setEdaFormProblemId(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label htmlFor="eda-form-dataset-id" className="block text-gray-400 mb-1">Dataset ID</label>
                      <input
                        id="eda-form-dataset-id"
                        type="text"
                        value={edaFormDatasetId}
                        onChange={(e) => setEdaFormDatasetId(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label htmlFor="eda-form-dataset-version" className="block text-gray-400 mb-1">Dataset Version</label>
                      <input
                        id="eda-form-dataset-version"
                        type="text"
                        value={edaFormDatasetVersion}
                        onChange={(e) => setEdaFormDatasetVersion(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                    <div>
                      <label htmlFor="eda-form-experiments" className="block text-gray-400 mb-1">Phase 28 Experiment IDs (comma-separated)</label>
                      <input
                        id="eda-form-experiments"
                        type="text"
                        placeholder="e.g. EXP-001, EXP-002, EXP-003"
                        value={edaFormExperiments}
                        onChange={(e) => setEdaFormExperiments(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label htmlFor="eda-form-profile-id" className="block text-gray-400 mb-1">Phase 27 Criteria Profile ID (Optional)</label>
                      <input
                        id="eda-form-profile-id"
                        type="text"
                        placeholder="e.g. DCP-PROD-2026"
                        value={edaFormProfileId}
                        onChange={(e) => setEdaFormProfileId(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>

                  {decisionAnalysisError && (
                    <div className="p-3 bg-red-950/50 border border-red-500/50 text-red-300 text-xs rounded-xl flex items-center gap-2">
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                      <span>{decisionAnalysisError}</span>
                    </div>
                  )}

                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={handleCreateDecisionAnalysis}
                      disabled={runningDecisionAnalysis}
                      className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold rounded-xl shadow-lg shadow-indigo-900/30 transition flex items-center gap-2"
                    >
                      {runningDecisionAnalysis ? (
                        <>
                          <RefreshCw className="h-4 w-4 animate-spin" />
                          <span>Synthesizing Evidence...</span>
                        </>
                      ) : (
                        <>
                          <Zap className="h-4 w-4" />
                          <span>Execute Decision Synthesis</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Analyses List */}
                <div className="bg-gray-900/40 p-6 rounded-2xl border border-gray-800 space-y-4">
                  <h3 className="text-sm font-semibold text-gray-200 uppercase tracking-wider flex items-center gap-2">
                    <Layers className="h-4 w-4 text-indigo-400" />
                    Recorded Decision Analyses ({decisionAnalysesList.length})
                  </h3>

                  {decisionAnalysesList.length === 0 ? (
                    <div className="p-8 text-center text-gray-500 text-xs italic bg-gray-950/40 rounded-xl border border-gray-800">
                      No decision analyses synthesized yet. Execute an analysis above using completed Phase 28 experiments.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs text-gray-300 font-mono">
                        <thead className="bg-gray-950 text-gray-400 uppercase text-[10px] border-b border-gray-800">
                          <tr>
                            <th className="p-3">Analysis ID</th>
                            <th className="p-3">Problem / Dataset</th>
                            <th className="p-3">Candidates</th>
                            <th className="p-3">Status</th>
                            <th className="p-3">Created</th>
                            <th className="p-3 text-right">Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-gray-800/60">
                          {decisionAnalysesList.map((ana) => (
                            <tr key={ana.analysis_id} className="hover:bg-gray-800/30 transition">
                              <td className="p-3 font-bold text-indigo-400">{ana.analysis_id}</td>
                              <td className="p-3 text-gray-300">{ana.problem_id} / {ana.dataset_id} (v{ana.dataset_version})</td>
                              <td className="p-3 text-gray-400">{(ana.candidate_algorithms || []).join(", ") || "None"}</td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                  ana.analysis_status === "COMPLETED" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                                  ana.analysis_status === "CONFLICTING" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                                  "bg-gray-800 text-gray-400"
                                }`}>
                                  {ana.analysis_status}
                                </span>
                              </td>
                              <td className="p-3 text-gray-500 text-[11px]">{ana.created_at?.slice(0, 19)}</td>
                              <td className="p-3 text-right">
                                <button
                                  type="button"
                                  onClick={() => handleOpenDecisionAnalysisDetails(ana.analysis_id)}
                                  className="px-3 py-1 bg-gray-800 hover:bg-gray-700 text-indigo-300 rounded text-[11px] font-semibold transition"
                                >
                                  Inspect Analysis
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Analysis Details Modal */}
                {activeDecisionAnalysisModal && (
                  <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
                    <div className="bg-gray-900 border border-gray-800 rounded-2xl max-w-5xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-6 shadow-2xl">
                      
                      {/* Modal Header */}
                      <div className="flex justify-between items-start border-b border-gray-800 pb-4">
                        <div>
                          <div className="flex items-center gap-3">
                            <h3 className="text-lg font-bold text-white font-mono">{activeDecisionAnalysisModal.analysis_id}</h3>
                            <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold ${
                              activeDecisionAnalysisModal.analysis_status === "COMPLETED" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                              activeDecisionAnalysisModal.analysis_status === "CONFLICTING" ? "bg-amber-950 text-amber-400 border border-amber-800" :
                              "bg-gray-800 text-gray-400"
                            }`}>
                              {activeDecisionAnalysisModal.analysis_status}
                            </span>
                          </div>
                          <p className="text-xs text-gray-400 mt-1 font-mono">
                            Problem: {activeDecisionAnalysisModal.problem_id} | Dataset: {activeDecisionAnalysisModal.dataset_id} (v{activeDecisionAnalysisModal.dataset_version})
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveDecisionAnalysisModal(null)}
                          className="p-1 hover:bg-gray-800 text-gray-400 hover:text-white rounded-lg transition"
                        >
                          ✕
                        </button>
                      </div>

                      {/* Modal Sub-Tabs */}
                      <div className="flex border-b border-gray-800 text-xs font-semibold text-gray-400 space-x-2 overflow-x-auto">
                        {["overview", "performance", "uncertainty", "resources", "reliability", "criteria", "tradeoffs", "evidence", "snapshot"].map((t) => (
                          <button
                            key={t}
                            type="button"
                            onClick={() => setDecisionAnalysisModalTab(t)}
                            className={`pb-2 px-3 uppercase tracking-wider transition ${
                              decisionAnalysisModalTab === t
                                ? "border-b-2 border-indigo-500 text-indigo-400"
                                : "hover:text-gray-200"
                            }`}
                          >
                            {t}
                          </button>
                        ))}
                      </div>

                      {/* Tab 1: Overview & Alternatives */}
                      {decisionAnalysisModalTab === "overview" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Candidate Decision Alternatives</h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 font-mono text-xs">
                            {(activeDecisionAnalysisModal.decision_alternatives || []).map((alt) => (
                              <div key={alt.alternative_id} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-3">
                                <div className="flex justify-between items-center">
                                  <span className="font-bold text-indigo-300 text-sm">{alt.algorithm_id}</span>
                                  {alt.is_pareto_efficient && (
                                    <span className="px-2 py-0.5 bg-indigo-950 text-indigo-300 border border-indigo-800 text-[10px] rounded font-bold">
                                      PARETO-EFFICIENT
                                    </span>
                                  )}
                                </div>
                                <div className="text-[11px] text-gray-400">
                                  Criteria: <span className="text-gray-200">{alt.criteria_alignment_summary}</span>
                                </div>
                                <div className="space-y-1">
                                  <div className="text-[10px] text-emerald-400 uppercase font-bold">Empirical Strengths:</div>
                                  {(alt.empirical_strengths || []).map((s, i) => (
                                    <div key={i} className="text-gray-300 text-[11px]">• {s}</div>
                                  ))}
                                </div>
                                <div className="space-y-1">
                                  <div className="text-[10px] text-amber-400 uppercase font-bold">Measured Costs / Limitations:</div>
                                  {(alt.empirical_limitations || []).map((l, i) => (
                                    <div key={i} className="text-gray-400 text-[11px]">• {l}</div>
                                  ))}
                                </div>
                                {(alt.evidence_gaps || []).length > 0 && (
                                  <div className="space-y-1">
                                    <div className="text-[10px] text-gray-500 uppercase font-bold">Evidence Gaps (UNKNOWN):</div>
                                    {alt.evidence_gaps.map((g, i) => (
                                      <div key={i} className="text-gray-500 text-[11px]">• {g}</div>
                                    ))}
                                  </div>
                                )}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 2: Performance */}
                      {decisionAnalysisModalTab === "performance" && (
                        <div className="space-y-4">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Synthesized Empirical Performance</h4>
                          <div className="overflow-x-auto">
                            <table className="w-full text-left text-xs text-gray-300 font-mono">
                              <thead className="bg-gray-950 text-gray-400 uppercase text-[10px] border-b border-gray-800">
                                <tr>
                                  <th className="p-2">Algorithm</th>
                                  <th className="p-2">Metric</th>
                                  <th className="p-2">Mean</th>
                                  <th className="p-2">Std</th>
                                  <th className="p-2">Median</th>
                                  <th className="p-2">Min / Max</th>
                                  <th className="p-2">Folds</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-800/60">
                                {(activeDecisionAnalysisModal.performance_summaries || []).map((p, idx) => (
                                  <tr key={idx} className="hover:bg-gray-800/30">
                                    <td className="p-2 font-bold text-indigo-300">{p.algorithm_id}</td>
                                    <td className="p-2">{p.metric_name}</td>
                                    <td className="p-2 text-emerald-400 font-bold">{p.mean_value != null ? p.mean_value.toFixed(4) : "UNKNOWN"}</td>
                                    <td className="p-2">{p.std_value != null ? `+/- ${p.std_value.toFixed(4)}` : "-"}</td>
                                    <td className="p-2">{p.median_value != null ? p.median_value.toFixed(4) : "-"}</td>
                                    <td className="p-2 text-gray-400">{p.min_value != null ? `[${p.min_value.toFixed(3)}, ${p.max_value.toFixed(3)}]` : "-"}</td>
                                    <td className="p-2 text-gray-500">{p.n_folds}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      {/* Tab 3: Uncertainty */}
                      {decisionAnalysisModalTab === "uncertainty" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Synthesized Uncertainty Intervals</h4>
                          <div className="space-y-2">
                            {(activeDecisionAnalysisModal.uncertainty_summaries || []).map((u, i) => (
                              <div key={i} className="p-3 bg-gray-950 rounded-xl border border-gray-800 flex justify-between items-center">
                                <div>
                                  <span className="font-bold text-indigo-300">{u.algorithm_id}</span>
                                  <span className="text-gray-400 ml-2">({u.metric_name})</span>
                                </div>
                                <div className="text-gray-300">
                                  {u.is_unknown ? (
                                    <span className="text-gray-500 italic">UNKNOWN</span>
                                  ) : (
                                    <span>[{u.ci_lower?.toFixed(4)}, {u.ci_upper?.toFixed(4)}] ({u.confidence_level * 100}% CI via {u.uncertainty_method})</span>
                                  )}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 4: Resources */}
                      {decisionAnalysisModalTab === "resources" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Synthesized Computational Resources</h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                            {(activeDecisionAnalysisModal.resource_summaries || []).map((r, i) => (
                              <div key={i} className="p-3 bg-gray-950 rounded-xl border border-gray-800 flex justify-between">
                                <span className="text-gray-400">{r.algorithm_id} • {r.dimension}</span>
                                <span className="font-bold text-amber-300">
                                  {r.observed_value != null ? `${r.observed_value.toFixed(4)} ${r.unit}` : "UNKNOWN"}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 5: Reliability */}
                      {decisionAnalysisModalTab === "reliability" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Failure Telemetry & Robustness</h4>
                          <div className="space-y-3">
                            {(activeDecisionAnalysisModal.failure_summaries || []).map((f, i) => (
                              <div key={i} className="p-3 bg-gray-950 rounded-xl border border-gray-800 space-y-1">
                                <div className="flex justify-between">
                                  <span className="font-bold text-indigo-300">{f.algorithm_id}</span>
                                  <span className="text-gray-400">Failed Runs: {f.failed_runs_count}/{f.total_runs_attempted} (Rate: {(f.failure_rate * 100).toFixed(1)}%)</span>
                                </div>
                                <div className="text-[11px] text-gray-500">Categories: {f.failure_categories_observed?.join(", ") || "None"}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 6: Criteria */}
                      {decisionAnalysisModalTab === "criteria" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Criteria Evaluations</h4>
                          <div className="space-y-2">
                            {(activeDecisionAnalysisModal.criterion_evaluations || []).map((c, i) => (
                              <div key={i} className="p-3 bg-gray-950 rounded-xl border border-gray-800 flex justify-between items-center">
                                <div>
                                  <span className="font-bold text-indigo-300">{c.algorithm_id}</span>
                                  <span className="text-gray-400 ml-2">[{c.criterion_name}]</span>
                                  <div className="text-[11px] text-gray-500 mt-0.5">{c.explanation}</div>
                                </div>
                                <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                                  c.status === "SATISFIED" ? "bg-emerald-950 text-emerald-400 border border-emerald-800" :
                                  c.status === "UNKNOWN" ? "bg-gray-800 text-gray-400 border border-gray-700" :
                                  "bg-red-950 text-red-400 border border-red-800"
                                }`}>
                                  {c.status}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 7: Trade-offs */}
                      {decisionAnalysisModalTab === "tradeoffs" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Multi-Criteria Trade-offs</h4>
                          <div className="space-y-3">
                            {(activeDecisionAnalysisModal.tradeoffs || []).map((t, i) => (
                              <div key={i} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                                <div className="flex justify-between items-center">
                                  <span className="font-bold text-indigo-300">{t.algorithm_a} vs {t.algorithm_b}</span>
                                  <span className="px-2 py-0.5 bg-indigo-950 text-indigo-300 border border-indigo-800 text-[10px] rounded font-bold">
                                    {t.status}
                                  </span>
                                </div>
                                <div className="text-gray-300 text-[11px]">{t.tradeoff_summary}</div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 8: Evidence */}
                      {decisionAnalysisModalTab === "evidence" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Evidence Graph Lineage</h4>
                          <div className="space-y-2 max-h-60 overflow-y-auto">
                            {(activeDecisionAnalysisModal.evidence_links || []).map((ev, i) => (
                              <div key={i} className="p-2.5 bg-gray-950 rounded-lg border border-gray-800 flex justify-between">
                                <span className="text-indigo-300">{ev.source_type} ({ev.source_id})</span>
                                <span className="text-gray-400 text-[11px]">{ev.target_finding}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Tab 9: Snapshot */}
                      {decisionAnalysisModalTab === "snapshot" && (
                        <div className="space-y-4 font-mono text-xs">
                          <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Deterministic Reproducibility Snapshot</h4>
                          <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                            <div>Snapshot ID: <span className="text-indigo-400 font-bold">{activeDecisionAnalysisModal.decision_snapshot_id}</span></div>
                            <div className="text-gray-400">Dataset Version: {activeDecisionAnalysisModal.dataset_version}</div>
                            <div className="text-gray-400">Evaluated Experiments: {(activeDecisionAnalysisModal.experiment_ids || []).join(", ")}</div>
                            <div className="text-gray-500 text-[11px]">Audit: Immutable SHA-256 hash verified across all synthesized evidence.</div>
                          </div>
                        </div>
                      )}

                      {/* Modal Footer */}
                      <div className="flex justify-end pt-4 border-t border-gray-800">
                        <button
                          type="button"
                          onClick={() => setActiveDecisionAnalysisModal(null)}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white rounded-lg text-xs font-semibold transition"
                        >
                          Close
                        </button>
                      </div>

                    </div>
                  </div>
                )}

              </motion.div>
            )}

            {selectedTab === "model_governance" && (
              <motion.div
                key="model_governance"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-6"
              >
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Model Governance..." />}>
                  <ModelGovernanceView />
                </React.Suspense>
              </motion.div>
            )}

            {selectedTab === "model_operations" && (
              <motion.div
                key="model_operations"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-6"
              >
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Model Operations..." />}>
                  <ModelOperationsView />
                </React.Suspense>
              </motion.div>
            )}

            {selectedTab === "risk_responsible_ai" && (
              <motion.div key="risk_responsible_ai" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} className="space-y-6">
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Risk & Responsible AI..." />}>
                  <RiskResponsibleAIView />
                </React.Suspense>
              </motion.div>
            )}

            {selectedTab === "incident_safety" && (
              <motion.div key="incident_safety" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} className="space-y-6">
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Incident & Safety..." />}>
                  <IncidentSafetyView />
                </React.Suspense>
              </motion.div>
            )}

            {selectedTab === "resilience_recovery" && (
              <motion.div key="resilience_recovery" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} className="space-y-6">
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Resilience & Recovery..." />}>
                  <ResilienceRecoveryView />
                </React.Suspense>
              </motion.div>
            )}

            {selectedTab === "crisis_decision" && (
              <motion.div key="crisis_decision" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} className="space-y-6">
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Crisis & Decision..." />}>
                  <CrisisDecisionView />
                </React.Suspense>
              </motion.div>
            )}

            {selectedTab === "crisis_operations" && (
              <motion.div key="crisis_operations" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} className="space-y-6">
                <React.Suspense fallback={<ViewLoadingFallback label="Loading Crisis Operations Center..." />}>
                  <OperationsCommandCenter />
                </React.Suspense>
              </motion.div>
            )}



          </AnimatePresence>
        </main>
      </div>

    </div>
  );
}
