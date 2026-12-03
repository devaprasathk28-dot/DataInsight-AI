import React, { useState, useEffect } from "react";
import { 
  Database, 
  UploadCloud, 
  FileText, 
  CheckCircle2, 
  AlertTriangle, 
  AlertOctagon, 
  XCircle, 
  RefreshCw, 
  Layers, 
  GitBranch, 
  History, 
  Copy, 
  Check, 
  Search, 
  Filter, 
  ExternalLink, 
  Info, 
  ArrowRight, 
  Sliders, 
  Sparkles,
  ShieldCheck,
  Tag,
  Lock,
  ChevronRight,
  Eye,
  Plus
} from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import Modal from "./ui/Modal";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";
import Input from "./ui/Input";
import Select from "./ui/Select";
import EmptyState from "./ui/EmptyState";

const BACKEND_URL = "http://localhost:8000";

export default function DatasetWorkspaceView({ onNotify, onSelectDatasetForAnalysis }) {
  // Navigation tabs within workspace
  const [workspaceTab, setWorkspaceTab] = useState("preview"); // preview | registry | compare | capabilities

  // Capabilities state
  const [capabilities, setCapabilities] = useState(null);
  const [loadingCapabilities, setLoadingCapabilities] = useState(false);

  // Upload & Assessment state
  const [file, setFile] = useState(null);
  const [assessing, setAssessing] = useState(false);
  const [assessmentResult, setAssessmentResult] = useState(null);
  const [assessmentError, setAssessmentError] = useState(null);

  // Configuration overrides for assessment
  const [selectedSheet, setSelectedSheet] = useState("");
  const [jsonPath, setJsonPath] = useState("");
  const [customDelimiter, setCustomDelimiter] = useState("");
  const [maxPreviewRows, setMaxPreviewRows] = useState(10);

  // Explicit Registration Form & Modal
  const [showRegisterModal, setShowRegisterModal] = useState(false);
  const [datasetDisplayName, setDatasetDisplayName] = useState("");
  const [datasetDescription, setDatasetDescription] = useState("");
  const [datasetTags, setDatasetTags] = useState("");
  const [selectedTargetColumn, setSelectedTargetColumn] = useState("");
  const [selectedSourceType, setSelectedSourceType] = useState("USER_UPLOADED");
  const [selectedParentVersionId, setSelectedParentVersionId] = useState("");
  const [registering, setRegistering] = useState(false);
  const [registrationSuccess, setRegistrationSuccess] = useState(null);

  // Registry List & Details
  const [registryList, setRegistryList] = useState([]);
  const [loadingRegistry, setLoadingRegistry] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [filterSourceType, setFilterSourceType] = useState("");
  const [filterLifecycleState, setFilterLifecycleState] = useState("");
  const [selectedVersionDetail, setSelectedVersionDetail] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  // Comparison State
  const [compareVersionA, setCompareVersionA] = useState("");
  const [compareVersionB, setCompareVersionB] = useState("");
  const [comparisonResult, setComparisonResult] = useState(null);
  const [comparing, setComparing] = useState(false);

  // UI helpers
  const [copiedHash, setCopiedHash] = useState(false);

  // Load capabilities & registry on mount
  useEffect(() => {
    fetchCapabilities();
    fetchRegistry();
  }, []);

  const fetchCapabilities = async () => {
    setLoadingCapabilities(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/ingest/capabilities`);
      if (res.ok) {
        const data = await res.json();
        setCapabilities(data);
      }
    } catch (err) {
      console.error("Failed to load capabilities:", err);
    } finally {
      setLoadingCapabilities(false);
    }
  };

  const fetchRegistry = async () => {
    setLoadingRegistry(true);
    try {
      const params = new URLSearchParams();
      if (filterSourceType) params.append("source_type", filterSourceType);
      if (filterLifecycleState) params.append("lifecycle_state", filterLifecycleState);
      if (searchQuery) params.append("search_query", searchQuery);

      const res = await fetch(`${BACKEND_URL}/api/datasets/versions?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        setRegistryList(data);
      }
    } catch (err) {
      console.error("Failed to load dataset registry:", err);
    } finally {
      setLoadingRegistry(false);
    }
  };

  const handleFileDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectFile(e.target.files[0]);
    }
  };

  const handleSelectFile = (selectedFile) => {
    setFile(selectedFile);
    setAssessmentResult(null);
    setAssessmentError(null);
    setRegistrationSuccess(null);
    setSelectedSheet("");
    setJsonPath("");
    setDatasetDisplayName(selectedFile.name.replace(/\.[^/.]+$/, ""));
    setSelectedTargetColumn("");
    // Automatically trigger assessment for smooth UX
    runAssessment(selectedFile);
  };

  const runAssessment = async (fileToAssess, overrides = {}) => {
    const targetFile = fileToAssess || file;
    if (!targetFile) return;

    setAssessing(true);
    setAssessmentError(null);

    const formData = new FormData();
    formData.append("file", targetFile);
    formData.append("max_preview_rows", maxPreviewRows.toString());

    if (overrides.sheet_name || selectedSheet) {
      formData.append("sheet_name", overrides.sheet_name || selectedSheet);
    }
    if (overrides.json_records_path || jsonPath) {
      formData.append("json_records_path", overrides.json_records_path || jsonPath);
    }
    if (overrides.delimiter || customDelimiter) {
      formData.append("delimiter", overrides.delimiter || customDelimiter);
    }

    try {
      const res = await fetch(`${BACKEND_URL}/api/ingest/assess`, {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (!res.ok) {
        setAssessmentError(data.detail || "Failed to assess dataset file.");
      } else {
        setAssessmentResult(data);
        if (data.required_configuration?.available_sheets?.length > 0 && !selectedSheet) {
          setSelectedSheet(data.required_configuration.available_sheets[0]);
        }
      }
    } catch (err) {
      setAssessmentError(`Network error while assessing file: ${err.message}`);
    } finally {
      setAssessing(false);
    }
  };

  const handleExplicitRegistration = async () => {
    if (!file || !assessmentResult) return;

    setRegistering(true);
    setAssessmentError(null);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("expected_sha256", assessmentResult.content_sha256);
    formData.append("assessment_id", assessmentResult.ingestion_id);
    formData.append("dataset_name", datasetDisplayName || file.name);
    formData.append("description", datasetDescription);
    formData.append("tags", datasetTags);
    if (selectedTargetColumn) {
      formData.append("target_column", selectedTargetColumn);
    }
    if (selectedSheet) formData.append("sheet_name", selectedSheet);
    if (jsonPath) formData.append("json_records_path", jsonPath);
    if (customDelimiter) formData.append("delimiter", customDelimiter);
    if (selectedParentVersionId) formData.append("parent_version_id", selectedParentVersionId);
    formData.append("source_type", selectedSourceType);

    try {
      const res = await fetch(`${BACKEND_URL}/api/datasets/register`, {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (!res.ok) {
        setAssessmentError(data.detail || "Registration failed.");
      } else {
        setRegistrationSuccess(data);
        setShowRegisterModal(false);
        fetchRegistry();
        if (onNotify) {
          onNotify(`Dataset version registered successfully as ${data.version.version_id}`);
        }
      }
    } catch (err) {
      setAssessmentError(`Network error during registration: ${err.message}`);
    } finally {
      setRegistering(false);
    }
  };

  const loadVersionDetail = async (versionId) => {
    setLoadingDetail(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/datasets/versions/${versionId}`);
      if (res.ok) {
        const data = await res.json();
        setSelectedVersionDetail(data);
      }
    } catch (err) {
      console.error("Failed to load version detail:", err);
    } finally {
      setLoadingDetail(false);
    }
  };

  const handleCompare = async () => {
    if (!compareVersionA || !compareVersionB) return;
    setComparing(true);
    setComparisonResult(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/datasets/compare?version_a=${compareVersionA}&version_b=${compareVersionB}`);
      const data = await res.json();
      if (res.ok) {
        setComparisonResult(data);
      } else {
        alert(data.detail || "Failed to compare versions.");
      }
    } catch (err) {
      alert(`Comparison network error: ${err.message}`);
    } finally {
      setComparing(false);
    }
  };

  const copyToClipboard = (text) => {
    navigator.clipboard.writeText(text);
    setCopiedHash(true);
    setTimeout(() => setCopiedHash(false), 2000);
  };

  return (
    <div className="space-y-6 text-gray-100">
      {/* Top Header */}
      <PageHeader
        category="Overview & Data Workspace"
        title="Dataset Management & Workspace"
        subtitle="Multi-format ingestion assessment, bounded schema inspection, explicit version registration & provenance."
        badge={<Badge variant="primary" size="sm">Phase D</Badge>}
        actions={
          <div className="flex items-center gap-2 bg-slate-900 p-1.5 rounded-lg border border-slate-800" role="tablist" aria-label="Workspace tabs">
            <button
              type="button"
              role="tab"
              aria-selected={workspaceTab === "preview"}
              onClick={() => setWorkspaceTab("preview")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition flex items-center gap-1.5 ${
                workspaceTab === "preview"
                  ? "bg-blue-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <UploadCloud className="w-3.5 h-3.5" aria-hidden="true" />
              Ingest & Preview
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={workspaceTab === "registry"}
              onClick={() => {
                setWorkspaceTab("registry");
                fetchRegistry();
              }}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition flex items-center gap-1.5 ${
                workspaceTab === "registry"
                  ? "bg-blue-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <History className="w-3.5 h-3.5" aria-hidden="true" />
              Registry ({registryList.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={workspaceTab === "compare"}
              onClick={() => setWorkspaceTab("compare")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition flex items-center gap-1.5 ${
                workspaceTab === "compare"
                  ? "bg-blue-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <GitBranch className="w-3.5 h-3.5" aria-hidden="true" />
              Schema Evolution
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={workspaceTab === "capabilities"}
              onClick={() => setWorkspaceTab("capabilities")}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition flex items-center gap-1.5 ${
                workspaceTab === "capabilities"
                  ? "bg-blue-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
              Engine Limits
            </button>
          </div>
        }
      />

      {/* ========================================================================= */}
      {/* TAB 1: Ingest & Preview Workspace                                         */}
      {/* ========================================================================= */}
      {workspaceTab === "preview" && (
        <div className="space-y-6">
          {/* Format Capabilities Banner */}
          <div className="bg-gray-900/60 border border-gray-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 text-gray-400">
              <span className="font-semibold text-gray-300">Supported Formats:</span>
              <span className="px-2 py-0.5 bg-blue-500/10 text-blue-400 border border-blue-500/20 rounded font-mono font-bold">CSV</span>
              <span className="px-2 py-0.5 bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 rounded font-mono font-bold">TSV</span>
              <span className="px-2 py-0.5 bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 rounded font-mono font-bold">XLSX</span>
              <span className="px-2 py-0.5 bg-purple-500/10 text-purple-400 border border-purple-500/20 rounded font-mono font-bold">PARQUET</span>
              <span className="px-2 py-0.5 bg-amber-500/10 text-amber-400 border border-amber-500/20 rounded font-mono font-bold">JSON</span>
              <span className="px-2 py-0.5 bg-orange-500/10 text-orange-400 border border-orange-500/20 rounded font-mono font-bold">JSONL</span>
            </div>
            <div className="text-gray-500 text-[11px] flex items-center gap-1.5">
              <Lock className="w-3 h-3 text-emerald-400" />
              <span>Zero automatic registration • Client hash re-verification</span>
            </div>
          </div>

          {/* Success Banner if recently registered */}
          {registrationSuccess && (
            <motion.div
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              className="bg-emerald-950/40 border border-emerald-800/60 rounded-xl p-4 flex items-center justify-between gap-4"
            >
              <div className="flex items-center gap-3">
                <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
                <div>
                  <p className="text-xs font-bold text-emerald-300">
                    {registrationSuccess.message} — ID: {registrationSuccess.version.version_id}
                  </p>
                  <p className="text-[11px] text-emerald-400/80">
                    Immutable dataset record created with SHA-256: {registrationSuccess.content_sha256.substring(0, 16)}...
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    setWorkspaceTab("registry");
                    loadVersionDetail(registrationSuccess.version.version_id);
                  }}
                  className="px-3 py-1.5 bg-emerald-700 hover:bg-emerald-600 text-white text-xs font-semibold rounded-lg transition"
                >
                  View in Registry
                </button>
                {onSelectDatasetForAnalysis && (
                  <button
                    onClick={() => onSelectDatasetForAnalysis(registrationSuccess.version)}
                    className="px-3 py-1.5 bg-gray-800 hover:bg-gray-700 text-gray-200 text-xs font-semibold rounded-lg transition"
                  >
                    Run Downstream ML
                  </button>
                )}
              </div>
            </motion.div>
          )}

          {/* Dropzone Card */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleFileDrop}
            className="border-2 border-dashed border-gray-800 hover:border-blue-500 rounded-2xl p-8 bg-gray-900/40 hover:bg-gray-900/70 transition-all flex flex-col items-center justify-center text-center space-y-4 cursor-pointer"
          >
            <div className="p-4 bg-blue-500/10 rounded-2xl text-blue-400 border border-blue-500/20">
              <UploadCloud className="w-8 h-8" />
            </div>
            <div>
              <p className="text-sm font-semibold text-gray-200">
                Drag & drop dataset file here, or click Browse
              </p>
              <p className="text-xs text-gray-500 mt-1">
                Supported: CSV, TSV, XLSX, Parquet, JSON, JSONL (Up to 50MB)
              </p>
            </div>
            <label className="px-4 py-2 bg-gray-800 hover:bg-gray-700 text-white text-xs font-semibold rounded-lg cursor-pointer border border-gray-700 transition shadow-sm">
              Browse File
              <input
                type="file"
                accept=".csv,.tsv,.xlsx,.parquet,.json,.jsonl"
                onChange={handleFileSelect}
                className="hidden"
              />
            </label>
          </div>

          {/* Assessment Loading State */}
          {assessing && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 text-center space-y-3">
              <RefreshCw className="w-6 h-6 text-blue-400 animate-spin mx-auto" />
              <p className="text-xs font-semibold text-gray-300">
                Parsing format, inspecting schema & bounding preview...
              </p>
              <p className="text-[11px] text-gray-500">
                Computing deterministic SHA-256 fingerprint & validating structural limits.
              </p>
            </div>
          )}

          {/* Assessment Error Message */}
          {assessmentError && (
            <div className="bg-red-950/40 border border-red-800/60 rounded-xl p-4 flex items-center gap-3 text-red-400 text-xs">
              <AlertOctagon className="w-5 h-5 shrink-0" />
              <div className="flex-1">
                <p className="font-bold">Assessment Failed</p>
                <p className="text-[11px] text-red-300/80">{assessmentError}</p>
              </div>
            </div>
          )}

          {/* Assessment Results & Preview Section */}
          {assessmentResult && !assessing && (
            <div className="space-y-6">
              {/* File Facts Summary Card */}
              <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-gray-800">
                  <div className="flex items-center gap-3">
                    <div className="p-2 bg-blue-500/10 text-blue-400 rounded-lg font-mono text-xs font-bold uppercase">
                      {assessmentResult.detected_format}
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-white flex items-center gap-2">
                        {assessmentResult.filename}
                        <span className="text-xs font-normal text-gray-400">
                          ({(assessmentResult.file_size_bytes / 1024).toFixed(1)} KB)
                        </span>
                      </h3>
                      <div className="flex items-center gap-2 text-[11px] text-gray-400 font-mono mt-0.5">
                        <span>SHA-256: {assessmentResult.content_sha256}</span>
                        <button
                          onClick={() => copyToClipboard(assessmentResult.content_sha256)}
                          className="hover:text-blue-400 transition"
                          title="Copy SHA-256 Hash"
                        >
                          {copiedHash ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Actions & Status Pill */}
                  <div className="flex items-center gap-3">
                    <span
                      className={`px-3 py-1 rounded-full text-xs font-semibold flex items-center gap-1.5 ${
                        assessmentResult.status === "COMPLETED"
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                          : assessmentResult.status === "COMPLETED_WITH_WARNINGS"
                          ? "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                          : assessmentResult.status === "REQUIRES_CONFIGURATION"
                          ? "bg-purple-500/10 text-purple-400 border border-purple-500/20"
                          : "bg-red-500/10 text-red-400 border border-red-500/20"
                      }`}
                    >
                      {assessmentResult.status === "COMPLETED" ? <CheckCircle2 className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
                      {assessmentResult.status}
                    </span>

                    <button
                      onClick={() => setShowRegisterModal(true)}
                      disabled={assessmentResult.status === "REQUIRES_CONFIGURATION" || assessmentResult.status === "FAILED"}
                      className="px-4 py-2 bg-blue-600 hover:bg-blue-500 disabled:bg-gray-800 disabled:text-gray-600 text-white text-xs font-semibold rounded-lg transition shadow-lg shadow-blue-600/20 flex items-center gap-2"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      Register Dataset
                    </button>
                  </div>
                </div>

                {/* Multi-Sheet or JSON Path Configuration Panel if required */}
                {assessmentResult.status === "REQUIRES_CONFIGURATION" && (
                  <div className="bg-purple-950/30 border border-purple-800/50 rounded-xl p-4 space-y-3">
                    <div className="flex items-center gap-2 text-purple-300 text-xs font-bold">
                      <Sliders className="w-4 h-4" />
                      <span>Configuration Required to Parse Dataset</span>
                    </div>

                    {assessmentResult.required_configuration?.available_sheets && (
                      <div className="flex items-center gap-3">
                        <label className="text-xs text-gray-300">Select Worksheet:</label>
                        <select
                          value={selectedSheet}
                          onChange={(e) => setSelectedSheet(e.target.value)}
                          className="bg-gray-950 border border-gray-800 rounded-lg px-3 py-1.5 text-xs text-white"
                        >
                          {assessmentResult.required_configuration.available_sheets.map((s) => (
                            <option key={s} value={s}>
                              {s}
                            </option>
                          ))}
                        </select>
                        <button
                          onClick={() => runAssessment(file, { sheet_name: selectedSheet })}
                          className="px-3 py-1.5 bg-purple-600 hover:bg-purple-500 text-white text-xs font-semibold rounded-lg transition"
                        >
                          Reassess Sheet
                        </button>
                      </div>
                    )}

                    {assessmentResult.required_configuration?.suggested_paths && (
                      <div className="flex items-center gap-3">
                        <label className="text-xs text-gray-300">Record Array Path:</label>
                        <input
                          type="text"
                          value={jsonPath}
                          onChange={(e) => setJsonPath(e.target.value)}
                          placeholder="e.g. data.items"
                          className="bg-gray-950 border border-gray-800 rounded-lg px-3 py-1.5 text-xs text-white"
                        />
                        <button
                          onClick={() => runAssessment(file, { json_records_path: jsonPath })}
                          className="px-3 py-1.5 bg-purple-600 hover:bg-purple-500 text-white text-xs font-semibold rounded-lg transition"
                        >
                          Apply Path
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {/* Structural Stats Metrics */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
                  <div className="bg-gray-950/60 p-3 rounded-xl border border-gray-800/80">
                    <span className="text-gray-500 block text-[11px]">Total Rows</span>
                    <span className="text-sm font-bold text-white font-mono">{assessmentResult.row_count ?? "Unknown"}</span>
                  </div>
                  <div className="bg-gray-950/60 p-3 rounded-xl border border-gray-800/80">
                    <span className="text-gray-500 block text-[11px]">Total Columns</span>
                    <span className="text-sm font-bold text-white font-mono">{assessmentResult.column_count ?? "Unknown"}</span>
                  </div>
                  <div className="bg-gray-950/60 p-3 rounded-xl border border-gray-800/80">
                    <span className="text-gray-500 block text-[11px]">Preview Sample</span>
                    <span className="text-sm font-bold text-blue-400 font-mono">
                      {assessmentResult.preview?.length || 0} rows
                    </span>
                  </div>
                  <div className="bg-gray-950/60 p-3 rounded-xl border border-gray-800/80">
                    <span className="text-gray-500 block text-[11px]">Warnings Count</span>
                    <span className={`text-sm font-bold font-mono ${assessmentResult.warnings?.length > 0 ? "text-amber-400" : "text-gray-400"}`}>
                      {assessmentResult.warnings?.length || 0}
                    </span>
                  </div>
                </div>

                {/* Warnings List */}
                {assessmentResult.warnings?.length > 0 && (
                  <div className="space-y-2 pt-2">
                    <p className="text-[11px] font-bold text-amber-400 uppercase tracking-wider">Assessment Findings & Notes</p>
                    <div className="space-y-1.5">
                      {assessmentResult.warnings.map((w, idx) => (
                        <div key={idx} className="bg-amber-950/20 border border-amber-800/40 rounded-lg p-2.5 text-xs text-amber-300 flex items-start gap-2">
                          <AlertTriangle className="w-3.5 h-3.5 text-amber-400 mt-0.5 shrink-0" />
                          <div>
                            <span className="font-semibold">{w.code}: </span>
                            <span>{w.message}</span>
                            {w.remediation && <p className="text-[11px] text-amber-400/70 mt-0.5">{w.remediation}</p>}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Bounded Data Preview Table */}
              <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Eye className="w-4 h-4 text-blue-400" />
                    <h3 className="text-sm font-bold text-white">Bounded Data Preview</h3>
                    <span className="text-xs text-gray-500">(Showing first {assessmentResult.preview?.length} rows)</span>
                  </div>
                </div>

                <div className="overflow-x-auto border border-gray-800 rounded-xl max-h-96">
                  <table className="w-full text-left text-xs border-collapse font-mono">
                    <thead className="bg-gray-950 text-gray-400 sticky top-0 border-b border-gray-800">
                      <tr>
                        <th className="p-3 border-r border-gray-800 text-[11px] text-gray-600">#</th>
                        {assessmentResult.schema_columns?.map((c) => (
                          <th key={c.name} className="p-3 border-r border-gray-800 last:border-r-0 whitespace-nowrap">
                            <div className="font-bold text-gray-200">{c.name}</div>
                            <div className="text-[10px] text-blue-400 font-normal">{c.inferred_type}</div>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-800/60 text-gray-300">
                      {assessmentResult.preview?.map((row, rowIdx) => (
                        <tr key={rowIdx} className="hover:bg-gray-800/40 transition">
                          <td className="p-2.5 border-r border-gray-800 text-gray-600 text-center select-none">{rowIdx + 1}</td>
                          {assessmentResult.schema_columns?.map((c) => {
                            const val = row[c.name];
                            return (
                              <td key={c.name} className="p-2.5 border-r border-gray-800 last:border-r-0 whitespace-nowrap">
                                {val === null || val === undefined ? (
                                  <span className="px-1.5 py-0.5 text-[10px] font-mono bg-gray-800 text-gray-500 rounded">
                                    NULL
                                  </span>
                                ) : typeof val === "object" ? (
                                  <span className="text-purple-400 text-[11px]">{JSON.stringify(val)}</span>
                                ) : typeof val === "boolean" ? (
                                  <span className={`px-1.5 py-0.5 text-[10px] rounded ${val ? "bg-emerald-950 text-emerald-400" : "bg-red-950 text-red-400"}`}>
                                    {val.toString()}
                                  </span>
                                ) : (
                                  <span>{String(val)}</span>
                                )}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Inferred Schema Columns Table */}
              <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <Layers className="w-4 h-4 text-purple-400" />
                      Inferred Column Schemas & Missingness Metrics
                    </h3>
                    <p className="text-xs text-gray-500">
                      Types and cardinalities inferred via statistical sampling. Registering commits the schema baseline.
                    </p>
                  </div>
                </div>

                <div className="overflow-x-auto border border-gray-800 rounded-xl">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead className="bg-gray-950 text-gray-400 border-b border-gray-800">
                      <tr>
                        <th className="p-3">Column Name</th>
                        <th className="p-3">Inferred Type</th>
                        <th className="p-3">Null %</th>
                        <th className="p-3">Estimated Cardinality</th>
                        <th className="p-3">Confidence</th>
                        <th className="p-3">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-800/60 text-gray-300">
                      {assessmentResult.schema_columns?.map((c) => (
                        <tr key={c.name} className="hover:bg-gray-800/30">
                          <td className="p-3 font-semibold text-white font-mono">{c.name}</td>
                          <td className="p-3">
                            <span className="px-2 py-0.5 bg-blue-500/10 text-blue-400 border border-blue-500/20 rounded font-mono text-[11px]">
                              {c.inferred_type}
                            </span>
                          </td>
                          <td className="p-3 font-mono">
                            {c.null_percentage !== undefined && c.null_percentage !== null ? (
                              <span className={c.null_percentage > 20 ? "text-amber-400" : "text-gray-300"}>
                                {c.null_percentage.toFixed(1)}% ({c.null_count || 0})
                              </span>
                            ) : (
                              <span className="text-gray-600">—</span>
                            )}
                          </td>
                          <td className="p-3 font-mono">
                            {c.distinct_count_estimate !== undefined && c.distinct_count_estimate !== null ? (
                              <span>{c.distinct_count_estimate} unique</span>
                            ) : (
                              <span className="text-gray-600">—</span>
                            )}
                          </td>
                          <td className="p-3 font-mono">
                            <span>{(c.confidence * 100).toFixed(0)}%</span>
                          </td>
                          <td className="p-3">
                            {c.is_ambiguous ? (
                              <span className="px-2 py-0.5 bg-amber-950/60 text-amber-400 border border-amber-800/40 rounded text-[10px]">
                                Ambiguous
                              </span>
                            ) : (
                              <span className="px-2 py-0.5 bg-emerald-950/60 text-emerald-400 border border-emerald-800/40 rounded text-[10px]">
                                Clean
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ========================================================================= */}
      {/* EXPLICIT REGISTRATION MODAL                                              */}
      {/* ========================================================================= */}
      {/* ========================================================================= */}
      {/* EXPLICIT REGISTRATION MODAL                                              */}
      {/* ========================================================================= */}
      <Modal
        isOpen={showRegisterModal}
        onClose={() => setShowRegisterModal(false)}
        title="Explicit Dataset Registration"
        subtitle="Establish an immutable version record, compute canonical cryptographic SHA-256 fingerprints, and lock schema baseline."
        maxWidth="max-w-xl"
        footer={
          <>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setShowRegisterModal(false)}
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={handleExplicitRegistration}
              isLoading={registering}
              icon={ShieldCheck}
            >
              Confirm & Commit Registration
            </Button>
          </>
        }
      >
        <div className="space-y-4 text-xs">
          {/* Invariant Note */}
          <div className="bg-blue-950/30 border border-blue-800/40 rounded-lg p-3 text-xs text-blue-300 flex items-start gap-2">
            <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              Registering establishes an immutable version record, computes canonical cryptographic SHA-256 fingerprints,
              and locks the schema baseline. Assessment alone created no records.
            </span>
          </div>

          <Input
            id="reg-display-name"
            label="Dataset Display Name"
            required
            value={datasetDisplayName}
            onChange={(e) => setDatasetDisplayName(e.target.value)}
            placeholder="e.g. Telemetry Q3 Active"
          />

          <Select
            id="reg-target-col"
            label="Target Column (Optional)"
            value={selectedTargetColumn}
            onChange={(e) => setSelectedTargetColumn(e.target.value)}
            helperText="Target is never auto-selected. If chosen, server validates presence in schema."
            options={[
              { value: "", label: "No Target (Unsupervised / Exploratory)" },
              ...(assessmentResult?.schema_columns?.map((c) => ({
                value: c.name,
                label: `${c.name} (${c.inferred_type})`,
              })) || []),
            ]}
          />

          <Select
            id="reg-source-type"
            label="Provenance Source Classification"
            value={selectedSourceType}
            onChange={(e) => setSelectedSourceType(e.target.value)}
            options={[
              { value: "USER_UPLOADED", label: "USER_UPLOADED — Direct manual file upload" },
              { value: "USER_IMPORTED", label: "USER_IMPORTED — External system import" },
              { value: "CURATED_EXAMPLE", label: "CURATED_EXAMPLE — Curated benchmark dataset" },
            ]}
          />

          <Select
            id="reg-parent-version"
            label="Parent Dataset Version (Lineage Branching)"
            value={selectedParentVersionId}
            onChange={(e) => setSelectedParentVersionId(e.target.value)}
            options={[
              { value: "", label: "None (Independent Dataset)" },
              ...registryList.map((v) => ({
                value: v.version_id,
                label: `${v.version_id} — ${v.source_filename} (${v.row_count} rows)`,
              })),
            ]}
          />

          <Input
            id="reg-tags"
            label="Tags (Comma-separated)"
            value={datasetTags}
            onChange={(e) => setDatasetTags(e.target.value)}
            placeholder="e.g. production, finance, v2"
          />

          <div className="flex flex-col gap-1.5">
            <label htmlFor="reg-desc" className="text-xs font-semibold text-slate-300">
              Description & Lineage Notes
            </label>
            <textarea
              id="reg-desc"
              value={datasetDescription}
              onChange={(e) => setDatasetDescription(e.target.value)}
              rows={2}
              className="w-full bg-slate-900 border border-slate-700 rounded-md px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus-visible:outline-2 focus-visible:outline-blue-500"
              placeholder="Optional context about collection methodology, date ranges, or known caveats..."
            />
          </div>

          {/* Fingerprint Confirmation Box */}
          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 text-[11px] font-mono text-slate-400">
            <span className="text-slate-500 block mb-0.5">Content Verification SHA-256:</span>
            <span className="text-blue-400 break-all">{assessmentResult?.content_sha256}</span>
          </div>
        </div>
      </Modal>

      {/* ========================================================================= */}
      {/* TAB 2: Versioned Dataset Registry                                         */}
      {/* ========================================================================= */}
      {workspaceTab === "registry" && (
        <div className="space-y-6">
          {/* Search & Filter Bar */}
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4 shadow-xl flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="flex-1 flex items-center gap-3">
              <div className="relative flex-1">
                <Search className="w-4 h-4 text-gray-500 absolute left-3 top-2.5" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && fetchRegistry()}
                  placeholder="Search by version ID, filename, or notes..."
                  className="w-full bg-gray-950 border border-gray-800 rounded-xl pl-9 pr-3 py-2 text-xs text-white placeholder-gray-500 focus:outline-none focus:border-blue-500"
                />
              </div>
              <button
                onClick={fetchRegistry}
                className="px-3 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 text-xs font-semibold rounded-xl border border-gray-700 transition flex items-center gap-1.5"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingRegistry ? "animate-spin" : ""}`} />
                Search
              </button>
            </div>

            <div className="flex items-center gap-2 text-xs">
              <select
                value={filterSourceType}
                onChange={(e) => setFilterSourceType(e.target.value)}
                className="bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-300"
              >
                <option value="">All Source Types</option>
                <option value="USER_UPLOADED">USER_UPLOADED</option>
                <option value="USER_IMPORTED">USER_IMPORTED</option>
                <option value="CURATED_EXAMPLE">CURATED_EXAMPLE</option>
                <option value="TEST_FIXTURE">TEST_FIXTURE</option>
              </select>

              <select
                value={filterLifecycleState}
                onChange={(e) => setFilterLifecycleState(e.target.value)}
                className="bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-gray-300"
              >
                <option value="">All Lifecycles</option>
                <option value="ACTIVE">ACTIVE</option>
                <option value="NEEDS_REVIEW">NEEDS_REVIEW</option>
                <option value="ARCHIVED">ARCHIVED</option>
              </select>
            </div>
          </div>

          {/* Registry Table */}
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <History className="w-4 h-4 text-blue-400" />
                Immutable Dataset Version Records ({registryList.length})
              </h3>
            </div>

            {loadingRegistry ? (
              <div className="py-12 text-center text-gray-500 text-xs">
                <RefreshCw className="w-5 h-5 animate-spin mx-auto mb-2 text-blue-400" />
                Loading registry records...
              </div>
            ) : registryList.length === 0 ? (
              <div className="py-12 text-center text-gray-500 text-xs">
                No registered dataset versions match the filter criteria.
              </div>
            ) : (
              <div className="overflow-x-auto border border-gray-800 rounded-xl">
                <table className="w-full text-left text-xs border-collapse">
                  <thead className="bg-gray-950 text-gray-400 border-b border-gray-800">
                    <tr>
                      <th className="p-3">Version ID</th>
                      <th className="p-3">Dataset Name / Source</th>
                      <th className="p-3">Rows × Cols</th>
                      <th className="p-3">Target</th>
                      <th className="p-3">Source Type</th>
                      <th className="p-3">Lifecycle</th>
                      <th className="p-3">Registered At</th>
                      <th className="p-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/60 text-gray-300">
                    {registryList.map((v) => (
                      <tr key={v.version_id} className="hover:bg-gray-800/30 transition">
                        <td className="p-3 font-mono font-bold text-blue-400">{v.version_id}</td>
                        <td className="p-3 font-semibold text-white">
                          <div>{v.source_filename}</div>
                          <div className="text-[10px] text-gray-500 font-mono">
                            {v.dataset_hash?.substring(0, 12)}...
                          </div>
                        </td>
                        <td className="p-3 font-mono">
                          {v.row_count} × {v.column_count}
                        </td>
                        <td className="p-3 font-mono">
                          {v.target_column ? (
                            <span className="px-2 py-0.5 bg-blue-500/10 text-blue-400 rounded text-[11px]">
                              {v.target_column}
                            </span>
                          ) : (
                            <span className="text-gray-600">—</span>
                          )}
                        </td>
                        <td className="p-3">
                          <span className="px-2 py-0.5 bg-gray-800 text-gray-300 rounded text-[10px] font-mono">
                            {v.source_type}
                          </span>
                        </td>
                        <td className="p-3">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-mono ${
                              v.lifecycle_state === "ACTIVE"
                                ? "bg-emerald-950 text-emerald-400 border border-emerald-800/40"
                                : v.lifecycle_state === "ARCHIVED"
                                ? "bg-gray-800 text-gray-500"
                                : "bg-amber-950 text-amber-400 border border-amber-800/40"
                            }`}
                          >
                            {v.lifecycle_state}
                          </span>
                        </td>
                        <td className="p-3 text-gray-400 text-[11px]">
                          {v.created_at?.split("T")[0] || v.created_at}
                        </td>
                        <td className="p-3 text-right">
                          <div className="flex items-center justify-end gap-2">
                            <button
                              onClick={() => loadVersionDetail(v.version_id)}
                              className="px-2.5 py-1 bg-gray-800 hover:bg-gray-700 text-gray-300 text-xs font-semibold rounded-lg transition"
                            >
                              Inspect
                            </button>
                            <button
                              onClick={() => {
                                setCompareVersionA(v.version_id);
                                setWorkspaceTab("compare");
                              }}
                              className="px-2.5 py-1 bg-purple-600/20 hover:bg-purple-600/40 text-purple-300 text-xs font-semibold rounded-lg transition"
                              title="Compare Version"
                            >
                              Compare
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Selected Version Detail View */}
          {selectedVersionDetail && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-6"
            >
              <div className="flex items-center justify-between pb-4 border-b border-gray-800">
                <div className="flex items-center gap-3">
                  <div className="p-2 bg-blue-500/10 text-blue-400 rounded-xl font-bold font-mono">
                    {selectedVersionDetail.version_id}
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-white">{selectedVersionDetail.source_filename}</h3>
                    <p className="text-xs text-gray-400">
                      Created {selectedVersionDetail.created_at} • {selectedVersionDetail.row_count} rows, {selectedVersionDetail.column_count} cols
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => setSelectedVersionDetail(null)}
                  className="text-gray-400 hover:text-white text-xs font-semibold"
                >
                  Close Details ✕
                </button>
              </div>

              {/* Cryptographic Hashes Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                <div className="bg-gray-950 p-3 rounded-xl border border-gray-800 space-y-1">
                  <span className="text-gray-500 block text-[11px]">Dataset Content SHA-256:</span>
                  <span className="text-blue-400 break-all">{selectedVersionDetail.dataset_hash}</span>
                </div>
                <div className="bg-gray-950 p-3 rounded-xl border border-gray-800 space-y-1">
                  <span className="text-gray-500 block text-[11px]">Schema Fingerprint Hash:</span>
                  <span className="text-purple-400 break-all">{selectedVersionDetail.schema_hash}</span>
                </div>
              </div>

              {/* Schema Columns Snapshot */}
              <div className="space-y-3">
                <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider">Schema Summary Snapshot</h4>
                <div className="overflow-x-auto border border-gray-800 rounded-xl">
                  <table className="w-full text-left text-xs border-collapse font-mono">
                    <thead className="bg-gray-950 text-gray-400 border-b border-gray-800">
                      <tr>
                        <th className="p-2.5">Column Name</th>
                        <th className="p-2.5">Data Type</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-gray-800/60 text-gray-300">
                      {selectedVersionDetail.schema_summary?.column_names?.map((col) => (
                        <tr key={col} className="hover:bg-gray-800/20">
                          <td className="p-2.5 text-white">{col}</td>
                          <td className="p-2.5 text-blue-400">
                            {selectedVersionDetail.schema_summary?.dtypes?.[col] || "object"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Lineage Trace */}
              {selectedVersionDetail.lineage && (
                <div className="bg-gray-950/60 border border-gray-800 rounded-xl p-4 space-y-2 text-xs">
                  <h4 className="font-bold text-gray-300 flex items-center gap-2">
                    <GitBranch className="w-4 h-4 text-emerald-400" />
                    Provenance & Downstream Lineage
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2 text-[11px]">
                    <div>
                      <span className="text-gray-500 block">Parent Versions:</span>
                      <span className="text-gray-300 font-mono">
                        {selectedVersionDetail.lineage.parent_versions?.length > 0
                          ? selectedVersionDetail.lineage.parent_versions.join(", ")
                          : "None (Root)"}
                      </span>
                    </div>
                    <div>
                      <span className="text-gray-500 block">Child Versions:</span>
                      <span className="text-gray-300 font-mono">
                        {selectedVersionDetail.lineage.child_versions?.length > 0
                          ? selectedVersionDetail.lineage.child_versions.join(", ")
                          : "None"}
                      </span>
                    </div>
                    <div>
                      <span className="text-gray-500 block">Downstream Experiments:</span>
                      <span className="text-gray-300 font-mono">
                        {selectedVersionDetail.lineage.experiments?.length > 0
                          ? selectedVersionDetail.lineage.experiments.join(", ")
                          : "None"}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </motion.div>
          )}
        </div>
      )}

      {/* ========================================================================= */}
      {/* TAB 3: Schema Evolution & Version Compare                                  */}
      {/* ========================================================================= */}
      {workspaceTab === "compare" && (
        <div className="space-y-6">
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-6">
            <div>
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <GitBranch className="w-4 h-4 text-purple-400" />
                Version Schema Evolution & Delta Comparison
              </h3>
              <p className="text-xs text-gray-400">
                Compare structural deltas, added/removed columns, data type mutations, and ambiguous rename hypotheses.
              </p>
            </div>

            {/* Version Selectors */}
            <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end pt-2">
              <div className="md:col-span-5 space-y-1.5">
                <label className="text-[11px] font-bold text-gray-400 uppercase">Version A (Base)</label>
                <select
                  value={compareVersionA}
                  onChange={(e) => setCompareVersionA(e.target.value)}
                  className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-xs text-white font-mono"
                >
                  <option value="">Select Base Version...</option>
                  {registryList.map((v) => (
                    <option key={v.version_id} value={v.version_id}>
                      {v.version_id} — {v.source_filename} ({v.row_count} rows, {v.column_count} cols)
                    </option>
                  ))}
                </select>
              </div>

              <div className="md:col-span-5 space-y-1.5">
                <label className="text-[11px] font-bold text-gray-400 uppercase">Version B (Target Comparison)</label>
                <select
                  value={compareVersionB}
                  onChange={(e) => setCompareVersionB(e.target.value)}
                  className="w-full bg-gray-950 border border-gray-800 rounded-xl px-3 py-2 text-xs text-white font-mono"
                >
                  <option value="">Select Compare Version...</option>
                  {registryList.map((v) => (
                    <option key={v.version_id} value={v.version_id}>
                      {v.version_id} — {v.source_filename} ({v.row_count} rows, {v.column_count} cols)
                    </option>
                  ))}
                </select>
              </div>

              <div className="md:col-span-2">
                <button
                  onClick={handleCompare}
                  disabled={!compareVersionA || !compareVersionB || comparing}
                  className="w-full px-4 py-2 bg-purple-600 hover:bg-purple-500 disabled:bg-gray-800 disabled:text-gray-600 text-white text-xs font-semibold rounded-xl transition shadow-lg shadow-purple-600/20 flex items-center justify-center gap-2"
                >
                  {comparing ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <GitBranch className="w-3.5 h-3.5" />}
                  Compare
                </button>
              </div>
            </div>

            {/* Comparison Results Card */}
            {comparisonResult && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="bg-gray-950 border border-purple-800/40 rounded-xl p-6 space-y-6"
              >
                <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-gray-800">
                  <div className="flex items-center gap-3">
                    <span className="px-2.5 py-1 bg-purple-500/10 text-purple-300 font-mono text-xs font-bold rounded-lg border border-purple-500/20">
                      {comparisonResult.version_a?.version_id} ➔ {comparisonResult.version_b?.version_id}
                    </span>
                    <span className="text-xs text-gray-300 font-medium">
                      {comparisonResult.row_change_summary}
                    </span>
                  </div>

                  <div className="flex items-center gap-2 text-xs">
                    <span
                      className={`px-2.5 py-1 rounded text-[11px] font-semibold ${
                        comparisonResult.content_changed
                          ? "bg-amber-950 text-amber-400 border border-amber-800/40"
                          : "bg-emerald-950 text-emerald-400 border border-emerald-800/40"
                      }`}
                    >
                      {comparisonResult.content_changed ? "Content Modified" : "Identical Content"}
                    </span>
                    <span
                      className={`px-2.5 py-1 rounded text-[11px] font-semibold ${
                        comparisonResult.schema_changed
                          ? "bg-amber-950 text-amber-400 border border-amber-800/40"
                          : "bg-emerald-950 text-emerald-400 border border-emerald-800/40"
                      }`}
                    >
                      {comparisonResult.schema_changed ? "Schema Altered" : "Identical Schema"}
                    </span>
                  </div>
                </div>

                {/* Metrics Delta */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono">
                  <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Row Count Delta</span>
                    <span className={`text-sm font-bold ${comparisonResult.row_count_delta > 0 ? "text-emerald-400" : comparisonResult.row_count_delta < 0 ? "text-red-400" : "text-gray-400"}`}>
                      {comparisonResult.row_count_delta > 0 ? `+${comparisonResult.row_count_delta}` : comparisonResult.row_count_delta}
                    </span>
                  </div>
                  <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Column Delta</span>
                    <span className="text-sm font-bold text-white">
                      {comparisonResult.column_count_delta > 0 ? `+${comparisonResult.column_count_delta}` : comparisonResult.column_count_delta}
                    </span>
                  </div>
                  <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Added Columns</span>
                    <span className="text-sm font-bold text-emerald-400">{comparisonResult.added_columns?.length || 0}</span>
                  </div>
                  <div className="bg-gray-900 p-3 rounded-lg border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Removed Columns</span>
                    <span className="text-sm font-bold text-red-400">{comparisonResult.removed_columns?.length || 0}</span>
                  </div>
                </div>

                {/* Added / Removed Columns Badges */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                  <div className="bg-gray-900 p-4 rounded-xl border border-gray-800 space-y-2">
                    <span className="font-bold text-emerald-400 flex items-center gap-1.5">
                      <Plus className="w-3.5 h-3.5" /> Added Columns in Version B
                    </span>
                    {comparisonResult.added_columns?.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {comparisonResult.added_columns.map((c) => (
                          <span key={c} className="px-2 py-0.5 bg-emerald-950/60 text-emerald-300 border border-emerald-800/40 rounded font-mono text-[11px]">
                            +{c}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="text-gray-500 text-[11px]">No columns added.</p>
                    )}
                  </div>

                  <div className="bg-gray-900 p-4 rounded-xl border border-gray-800 space-y-2">
                    <span className="font-bold text-red-400 flex items-center gap-1.5">
                      ✕ Removed Columns from Version A
                    </span>
                    {comparisonResult.removed_columns?.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {comparisonResult.removed_columns.map((c) => (
                          <span key={c} className="px-2 py-0.5 bg-red-950/60 text-red-300 border border-red-800/40 rounded font-mono text-[11px]">
                            -{c}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="text-gray-500 text-[11px]">No columns removed.</p>
                    )}
                  </div>
                </div>

                {/* Data Type Mutations */}
                {Object.keys(comparisonResult.changed_types || {}).length > 0 && (
                  <div className="bg-gray-900 p-4 rounded-xl border border-gray-800 space-y-2 text-xs">
                    <span className="font-bold text-amber-400 flex items-center gap-1.5">
                      <Sliders className="w-3.5 h-3.5" /> Data Type Mutations
                    </span>
                    <div className="space-y-1.5 font-mono">
                      {Object.entries(comparisonResult.changed_types).map(([col, types]) => (
                        <div key={col} className="bg-gray-950 p-2 rounded border border-gray-800 flex items-center justify-between">
                          <span className="text-white font-bold">{col}</span>
                          <span className="text-gray-400">
                            <span className="text-red-400">{types.from_type}</span> ➔ <span className="text-emerald-400">{types.to_type}</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Ambiguous Rename Hypotheses */}
                {comparisonResult.possible_renames?.length > 0 && (
                  <div className="bg-purple-950/20 border border-purple-800/40 rounded-xl p-4 space-y-2 text-xs">
                    <div className="flex items-center gap-2 text-purple-300 font-bold">
                      <Info className="w-4 h-4 text-purple-400" />
                      <span>Potential Column Renames (Ambiguity Preserved)</span>
                    </div>
                    <div className="space-y-2">
                      {comparisonResult.possible_renames.map((r, idx) => (
                        <div key={idx} className="bg-gray-950 p-2.5 rounded-lg border border-purple-800/30 font-mono text-[11px]">
                          <div className="flex items-center gap-2 text-white font-bold">
                            <span className="text-red-300">'{r.candidate_from}'</span>
                            <span>➔</span>
                            <span className="text-emerald-300">'{r.candidate_to}'</span>
                            <span className="text-gray-500 text-[10px]">({r.matching_dtype})</span>
                          </div>
                          <p className="text-gray-400 text-[10px] font-sans mt-1">{r.honesty_note}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </motion.div>
            )}
          </div>
        </div>
      )}

      {/* ========================================================================= */}
      {/* TAB 4: Engine Capabilities & Limits                                        */}
      {/* ========================================================================= */}
      {workspaceTab === "capabilities" && (
        <div className="space-y-6">
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl space-y-6 text-xs">
            <div>
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                Multi-Format Ingestion Engine Capabilities & Resource Bounds
              </h3>
              <p className="text-gray-400">
                Phase C & D backend specifications, parser versions, and system protection limits.
              </p>
            </div>

            {capabilities ? (
              <div className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Max File Upload Size</span>
                    <span className="text-base font-bold text-white font-mono">
                      {(capabilities.limits?.max_file_size_bytes / (1024 * 1024)).toFixed(0)} MB
                    </span>
                  </div>
                  <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Max Streaming Rows</span>
                    <span className="text-base font-bold text-white font-mono">
                      {capabilities.limits?.max_rows?.toLocaleString()} rows
                    </span>
                  </div>
                  <div className="bg-gray-950 p-4 rounded-xl border border-gray-800">
                    <span className="text-gray-500 block text-[11px]">Max Preview Clamping</span>
                    <span className="text-base font-bold text-white font-mono">
                      {capabilities.limits?.preview_rows} rows max
                    </span>
                  </div>
                </div>

                <div className="space-y-3">
                  <h4 className="font-bold text-gray-300">Parser Specifications</h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 font-mono text-[11px]">
                    {capabilities.supported_formats?.map((fmt) => (
                      <div key={fmt.format} className="bg-gray-950 p-3 rounded-xl border border-gray-800 space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="text-blue-400 font-bold">{fmt.format}</span>
                          <span className="text-gray-500 text-[10px]">{fmt.parser}</span>
                        </div>
                        <div className="text-gray-400 text-[10px]">
                          Extensions: {fmt.extensions?.join(", ")}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-gray-500 text-center py-6">Loading capabilities...</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
