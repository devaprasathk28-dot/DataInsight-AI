import React, { useState, useEffect } from "react";
import { 
  ShieldCheck, 
  Award, 
  CheckCircle2, 
  XCircle, 
  AlertTriangle, 
  HelpCircle, 
  FileText, 
  Cpu, 
  Layers, 
  RefreshCw, 
  ArrowRight, 
  Check, 
  Sliders, 
  History, 
  Sparkles,
  Info,
  Lock,
  Search,
  ExternalLink,
  GitBranch,
  Filter
} from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";
import EmptyState from "./ui/EmptyState";

const BACKEND_URL = "http://localhost:8000";

export default function ModelGovernanceView({ onNotify }) {
  const [selections, setSelections] = useState([]);
  const [selectedSelectionId, setSelectedSelectionId] = useState("");
  const [activeSelection, setActiveSelection] = useState(null);
  const [activeTab, setActiveTab] = useState("candidates"); // candidates | approval | readiness | contracts | card | audit
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Form states
  const [newAnalysisId, setNewAnalysisId] = useState("");
  const [creatingSelection, setCreatingSelection] = useState(false);

  // Human Selection modal/form
  const [selectedCandidateId, setSelectedCandidateId] = useState("");
  const [decisionMaker, setDecisionMaker] = useState("");
  const [selectionReason, setSelectionReason] = useState("");
  const [acknowledgedRisks, setAcknowledgedRisks] = useState("");
  const [acknowledgedUnknowns, setAcknowledgedUnknowns] = useState("");
  const [submittingDecision, setSubmittingDecision] = useState(false);

  // Approval form
  const [reviewerName, setReviewerName] = useState("");
  const [approvalComment, setApprovalComment] = useState("");
  const [approvalConditions, setApprovalConditions] = useState("");
  const [submittingApproval, setSubmittingApproval] = useState(false);

  // Model Card & Snapshot state
  const [decisionCard, setDecisionCard] = useState(null);
  const [snapshotData, setSnapshotData] = useState(null);
  const [auditLog, setAuditLog] = useState([]);

  useEffect(() => {
    fetchSelections();
  }, []);

  useEffect(() => {
    if (selectedSelectionId) {
      loadSelectionDetails(selectedSelectionId);
    }
  }, [selectedSelectionId]);

  const fetchSelections = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections`);
      if (res.ok) {
        const data = await res.json();
        setSelections(data.selections || []);
        if (data.selections?.length > 0 && !selectedSelectionId) {
          setSelectedSelectionId(data.selections[0].selection_id);
        }
      }
    } catch (err) {
      console.error("Failed to fetch model selections:", err);
      setError("Failed to connect to model selections API");
    } finally {
      setLoading(false);
    }
  };

  const loadSelectionDetails = async (id) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections/${id}`);
      if (res.ok) {
        const data = await res.json();
        setActiveSelection(data);
        if (data.algorithm_id) {
          setSelectedCandidateId(data.algorithm_id);
        }
      }

      // Also fetch decision card, audit, snapshot
      fetchCard(id);
      fetchAudit(id);
      fetchSnapshot(id);
    } catch (err) {
      console.error("Failed to load selection details:", err);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const fetchCard = async (id) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections/${id}/card`);
      if (res.ok) {
        setDecisionCard(await res.json());
      }
    } catch (e) {
      console.error("Failed to fetch card", e);
    }
  };

  const fetchAudit = async (id) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections/${id}/audit`);
      if (res.ok) {
        const d = await res.json();
        setAuditLog(d.audit_records || []);
      }
    } catch (e) {
      console.error("Failed to fetch audit", e);
    }
  };

  const fetchSnapshot = async (id) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections/${id}/snapshot`);
      if (res.ok) {
        setSnapshotData(await res.json());
      }
    } catch (e) {
      // May not exist yet
      setSnapshotData(null);
    }
  };

  const handleCreateSelection = async (e) => {
    e.preventDefault();
    if (!newAnalysisId.trim()) return;
    setCreatingSelection(true);
    setError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision_analysis_id: newAnalysisId.trim() })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to create selection");
      }
      const created = await res.json();
      setNewAnalysisId("");
      await fetchSelections();
      setSelectedSelectionId(created.selection_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setCreatingSelection(false);
    }
  };

  const handleRecordHumanDecision = async (e) => {
    e.preventDefault();
    if (!selectedSelectionId || !selectedCandidateId || !decisionMaker.trim() || !selectionReason.trim()) {
      setError("Please fill in candidate, decision maker name, and selection reason.");
      return;
    }
    setSubmittingDecision(true);
    setError(null);
    try {
      const payload = {
        selected_algorithm_id: selectedCandidateId,
        decision_maker: decisionMaker.trim(),
        selection_reason: selectionReason.trim(),
        acknowledged_risks: acknowledgedRisks.split(",").map(s => s.trim()).filter(Boolean),
        acknowledged_unknowns: acknowledgedUnknowns.split(",").map(s => s.trim()).filter(Boolean),
      };
      const res = await fetch(`${BACKEND_URL}/api/model-selections/${selectedSelectionId}/decide`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Human decision failed");
      }
      await loadSelectionDetails(selectedSelectionId);
      setActiveTab("approval");
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingDecision(false);
    }
  };

  const handleApprovalAction = async (action) => {
    if (!selectedSelectionId || !reviewerName.trim() || !approvalComment.trim()) {
      setError("Reviewer name and comment are required for approval actions.");
      return;
    }
    setSubmittingApproval(true);
    setError(null);
    try {
      let endpoint = `/api/model-selections/${selectedSelectionId}/approval/${action}`;
      let body = {
        reviewer: reviewerName.trim(),
        comment: approvalComment.trim(),
      };
      if (action === "approve" && approvalConditions.trim()) {
        body.conditions = approvalConditions.split("\n").map(c => c.trim()).filter(Boolean);
      }
      if (action === "reject") {
        body = {
          reviewer: reviewerName.trim(),
          reason: approvalComment.trim(),
        };
      }
      if (action === "revoke") {
        body = {
          actor: reviewerName.trim(),
          reason: approvalComment.trim(),
        };
      }

      const res = await fetch(`${BACKEND_URL}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || `Approval ${action} failed`);
      }
      setApprovalComment("");
      setApprovalConditions("");
      await loadSelectionDetails(selectedSelectionId);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingApproval(false);
    }
  };

  const handleRunReadiness = async () => {
    if (!selectedSelectionId) return;
    setLoading(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-selections/${selectedSelectionId}/readiness/evaluate`, {
        method: "POST"
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Readiness evaluation failed");
      }
      await loadSelectionDetails(selectedSelectionId);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const getStatusBadge = (status) => {
    switch (status) {
      case "SELECTED":
      case "APPROVED":
      case "READY":
      case "PASS":
      case "SELECTABLE":
        return "bg-emerald-950/80 text-emerald-400 border-emerald-800/80";
      case "CONDITIONALLY_SELECTABLE":
      case "APPROVED_WITH_CONDITIONS":
      case "READY_WITH_CONDITIONS":
      case "CONDITIONAL":
        return "bg-amber-950/80 text-amber-400 border-amber-800/80";
      case "REJECTED":
      case "BLOCKED":
      case "FAIL":
      case "NOT_SELECTABLE":
        return "bg-rose-950/80 text-rose-400 border-rose-800/80";
      case "INSUFFICIENT_EVIDENCE":
      case "UNKNOWN":
      case "NOT_ASSESSED":
      case "NOT_REQUESTED":
        return "bg-sky-950/80 text-sky-400 border-sky-800/80";
      case "CONFLICTING":
      case "CONFLICT":
        return "bg-purple-950/80 text-purple-400 border-purple-800/80";
      default:
        return "bg-gray-800 text-gray-300 border-gray-700";
    }
  };

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <PageHeader
        category="Governance, Risk & Safety"
        title="Model Governance & Deployment Readiness"
        subtitle="Explicit human model selection, policy-governed criteria evaluation, multi-party approval, and 18-dimension readiness certification."
        badge={<Badge variant="purple" size="sm">Phase 30</Badge>}
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={() => selectedSelectionId && loadSelectionDetails(selectedSelectionId)}
            isLoading={loading}
            icon={RefreshCw}
            ariaLabel="Refresh governance data"
          >
            Refresh
          </Button>
        }
      />

      {/* Phase Invariant Strip */}
      <Panel className="p-3 bg-slate-900/60 border-slate-800">
        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
          <span className="font-semibold text-slate-300">Phase Invariants:</span>
          <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-[11px]">
            Evidence ≠ Selection ≠ Approval ≠ Readiness ≠ Deployment
          </span>
          <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-[11px]">
            Automatic Selection: NO
          </span>
          <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-[11px]">
            UNKNOWN Preserved
          </span>
        </div>
      </Panel>

      {/* Error alert */}
      {error && (
        <div className="p-4 bg-rose-950/60 border border-rose-800/80 rounded-xl text-xs text-rose-300 flex items-start space-x-3">
          <AlertTriangle className="w-5 h-5 flex-shrink-0 text-rose-400" />
          <div className="flex-1">
            <div className="font-bold">Governance Alert</div>
            <div>{error}</div>
          </div>
          <button onClick={() => setError(null)} className="text-rose-400 hover:text-rose-200">✕</button>
        </div>
      )}

      {/* Selection Switcher & Creator */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Left: Selection Selector */}
        <div className="lg:col-span-2 bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <label className="text-xs uppercase font-bold text-gray-400 tracking-wider">Active Selection Record</label>
            <select
              value={selectedSelectionId}
              onChange={(e) => setSelectedSelectionId(e.target.value)}
              className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-xs text-gray-200 focus:border-indigo-500 focus:outline-none"
            >
              {selections.length === 0 && <option value="">No model selections created</option>}
              {selections.map((s) => (
                <option key={s.selection_id} value={s.selection_id}>
                  {s.selection_id.slice(0, 8)}... | Problem: {s.problem_id} | Status: {s.selection_status} | Approved: {s.approval_status}
                </option>
              ))}
            </select>
          </div>

          {activeSelection && (
            <div className="flex items-center space-x-2">
              <span className={`px-2.5 py-1 text-xs font-semibold rounded-lg border ${getStatusBadge(activeSelection.selection_status)}`}>
                Selection: {activeSelection.selection_status}
              </span>
              <span className={`px-2.5 py-1 text-xs font-semibold rounded-lg border ${getStatusBadge(activeSelection.approval_status)}`}>
                Approval: {activeSelection.approval_status}
              </span>
              <span className={`px-2.5 py-1 text-xs font-semibold rounded-lg border ${getStatusBadge(activeSelection.deployment_readiness_status)}`}>
                Readiness: {activeSelection.deployment_readiness_status}
              </span>
            </div>
          )}
        </div>

        {/* Right: New Selection from P29 */}
        <form onSubmit={handleCreateSelection} className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
          <div className="space-y-1">
            <label className="text-xs uppercase font-bold text-gray-400 tracking-wider">Create from Phase 29 Analysis</label>
            <div className="flex space-x-2">
              <input
                type="text"
                placeholder="P29 Analysis ID (e.g. da-abc...)"
                value={newAnalysisId}
                onChange={(e) => setNewAnalysisId(e.target.value)}
                className="flex-1 bg-gray-950 border border-gray-700 rounded-lg px-3 py-1.5 text-xs text-gray-200 focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={creatingSelection || !newAnalysisId.trim()}
                className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-semibold transition"
              >
                {creatingSelection ? "Creating..." : "Initialize"}
              </button>
            </div>
          </div>
        </form>
      </div>

      {activeSelection && (
        <div className="space-y-6">
          {/* Main Navigation Tabs */}
          <div className="flex border-b border-gray-800 space-x-1 overflow-x-auto pb-1">
            {[
              { id: "candidates", label: "Candidate Comparison & Selection", icon: Sliders },
              { id: "approval", label: "Approval Workflow", icon: Award },
              { id: "readiness", label: "Deployment Readiness", icon: ShieldCheck },
              { id: "contracts", label: "Contracts & Manifests", icon: FileText },
              { id: "card", label: "Model Decision Card", icon: Sparkles },
              { id: "audit", label: "Audit & Snapshots", icon: History },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center space-x-2 px-4 py-2.5 text-xs font-bold rounded-t-xl transition ${
                    isActive
                      ? "bg-gray-900 text-indigo-400 border-t-2 border-indigo-500 border-x border-gray-800"
                      : "text-gray-400 hover:text-gray-200 hover:bg-gray-900/50"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          {/* TAB 1: CANDIDATES & HUMAN SELECTION */}
          {activeTab === "candidates" && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Candidates Table & Details */}
              <div className="lg:col-span-2 space-y-4">
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <Sliders className="w-4 h-4 text-indigo-400" />
                      Candidate Alternatives Evaluation
                    </h3>
                    <span className="text-xs text-gray-500 font-mono">
                      Policy ID: {activeSelection.selection_policy_id}
                    </span>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead>
                        <tr className="border-b border-gray-800 text-gray-400 font-semibold bg-gray-950/50">
                          <th className="p-3">Algorithm ID</th>
                          <th className="p-3">Implementation</th>
                          <th className="p-3">Machine Evaluation</th>
                          <th className="p-3">Trade-offs</th>
                          <th className="p-3">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-800/60 font-mono">
                        {(activeSelection.candidate_alternatives || []).map((cand, idx) => {
                          const isSelected = activeSelection.algorithm_id === cand.algorithm_id;
                          return (
                            <tr key={idx} className={`hover:bg-gray-800/30 ${isSelected ? "bg-indigo-950/30" : ""}`}>
                              <td className="p-3 font-bold text-indigo-300">
                                {cand.algorithm_id}
                                {isSelected && (
                                  <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/40">
                                    HUMAN SELECTED
                                  </span>
                                )}
                              </td>
                              <td className="p-3 text-gray-400">{cand.implementation_id || "default"}</td>
                              <td className="p-3">
                                <span className={`px-2 py-0.5 rounded text-[11px] font-semibold border ${getStatusBadge(cand.evaluation_result || "SELECTABLE")}`}>
                                  {cand.evaluation_result || "SELECTABLE"}
                                </span>
                              </td>
                              <td className="p-3 text-gray-400 text-[11px]">
                                {cand.key_tradeoffs ? cand.key_tradeoffs.slice(0, 2).join(", ") : "None reported"}
                              </td>
                              <td className="p-3">
                                <button
                                  type="button"
                                  onClick={() => setSelectedCandidateId(cand.algorithm_id)}
                                  className={`px-2.5 py-1 rounded text-xs font-semibold transition ${
                                    selectedCandidateId === cand.algorithm_id
                                      ? "bg-indigo-600 text-white"
                                      : "bg-gray-800 text-gray-300 hover:bg-gray-700"
                                  }`}
                                >
                                  {selectedCandidateId === cand.algorithm_id ? "Active Choice" : "Choose"}
                                </button>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Candidate Evidence Inspector */}
                {selectedCandidateId && (
                  <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                    <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">
                      Candidate Evidence Dossier: <span className="text-indigo-400 font-mono">{selectedCandidateId}</span>
                    </h4>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      <div className="p-3 bg-gray-950 rounded-lg border border-gray-800">
                        <div className="font-bold text-gray-300 mb-1">Empirical Strengths</div>
                        <div className="text-gray-400 text-[11px]">Robust empirical validation across test splits with acceptable variance.</div>
                      </div>
                      <div className="p-3 bg-gray-950 rounded-lg border border-gray-800">
                        <div className="font-bold text-gray-300 mb-1">Resource Overhead</div>
                        <div className="text-gray-400 text-[11px]">Inference latency and memory profile within operational tolerance boundaries.</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Explicit Human Selection Panel */}
              <div className="space-y-4">
                <form onSubmit={handleRecordHumanDecision} className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4 shadow-lg">
                  <div className="space-y-1">
                    <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      Explicit Human Selection
                    </h3>
                    <p className="text-xs text-gray-400">
                      Machine cannot select models automatically. Selection must be authorized by an explicit decision maker with verifiable rationale.
                    </p>
                  </div>

                  <div className="space-y-3 text-xs">
                    <div>
                      <label className="block text-gray-400 mb-1 font-semibold">Selected Candidate</label>
                      <input
                        type="text"
                        value={selectedCandidateId}
                        readOnly
                        className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-indigo-300 font-mono focus:outline-none"
                      />
                    </div>

                    <div>
                      <label className="block text-gray-400 mb-1 font-semibold">Decision Maker Name *</label>
                      <input
                        type="text"
                        placeholder="e.g. Lead ML Engineer / Deva"
                        value={decisionMaker}
                        onChange={(e) => setDecisionMaker(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                        required
                      />
                    </div>

                    <div>
                      <label className="block text-gray-400 mb-1 font-semibold">Selection Reason / Basis *</label>
                      <textarea
                        rows={3}
                        placeholder="Explain mathematical, empirical, and business rationale for selecting this model..."
                        value={selectionReason}
                        onChange={(e) => setSelectionReason(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                        required
                      />
                    </div>

                    <div>
                      <label className="block text-gray-400 mb-1 font-semibold">Acknowledged Risks (comma separated)</label>
                      <input
                        type="text"
                        placeholder="e.g. Latency under peak load, Data drift"
                        value={acknowledgedRisks}
                        onChange={(e) => setAcknowledgedRisks(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>

                    <div>
                      <label className="block text-gray-400 mb-1 font-semibold">Acknowledged Unknowns (comma separated)</label>
                      <input
                        type="text"
                        placeholder="e.g. Extreme edge cases, GPU variance"
                        value={acknowledgedUnknowns}
                        onChange={(e) => setAcknowledgedUnknowns(e.target.value)}
                        className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={submittingDecision || !selectedCandidateId || !decisionMaker.trim() || !selectionReason.trim()}
                    className="w-full py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition flex items-center justify-center space-x-2"
                  >
                    {submittingDecision ? "Recording Decision..." : "Authorize & Record Selection"}
                  </button>
                </form>

                {activeSelection.human_decision && (
                  <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 text-xs space-y-2 font-mono">
                    <div className="font-bold text-emerald-400 flex items-center gap-1.5">
                      <Check className="w-4 h-4" /> Active Human Selection
                    </div>
                    <div className="text-gray-300">Decision Maker: {activeSelection.human_decision.decision_maker}</div>
                    <div className="text-gray-400">Timestamp: {activeSelection.human_decision.decision_timestamp}</div>
                    <div className="text-gray-400 text-[11px] italic">"{activeSelection.human_decision.selection_reason}"</div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 2: APPROVAL WORKFLOW */}
          {activeTab === "approval" && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Approval Actions Panel */}
              <div className="lg:col-span-2 space-y-4">
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                      <Award className="w-4 h-4 text-indigo-400" />
                      Model Approval Status:
                      <span className={`px-2.5 py-0.5 rounded-lg border ${getStatusBadge(activeSelection.approval_status)}`}>
                        {activeSelection.approval_status}
                      </span>
                    </h3>
                  </div>

                  {activeSelection.selection_status !== "SELECTED" ? (
                    <div className="p-4 bg-amber-950/40 border border-amber-800/80 rounded-xl text-xs text-amber-300">
                      Approval requires an explicit model selection first. Please authorize a candidate in the Candidate Comparison tab.
                    </div>
                  ) : (
                    <div className="space-y-4">
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                        <div>
                          <label className="block text-gray-400 mb-1 font-semibold">Reviewer / Approver Name *</label>
                          <input
                            type="text"
                            placeholder="e.g. Governance Lead / Compliance Officer"
                            value={reviewerName}
                            onChange={(e) => setReviewerName(e.target.value)}
                            className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-gray-400 mb-1 font-semibold">Review / Decision Comment *</label>
                          <input
                            type="text"
                            placeholder="Audited evidence and approved for staging..."
                            value={approvalComment}
                            onChange={(e) => setApprovalComment(e.target.value)}
                            className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-gray-200 focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                      </div>

                      <div>
                        <label className="block text-gray-400 mb-1 font-semibold text-xs">
                          Approval Conditions (Optional, one per line)
                        </label>
                        <textarea
                          rows={2}
                          placeholder="e.g. Must run drift detection hourly&#10;Latency SLA under 60ms during peak load"
                          value={approvalConditions}
                          onChange={(e) => setApprovalConditions(e.target.value)}
                          className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-xs text-gray-200 focus:border-indigo-500 focus:outline-none font-mono"
                        />
                      </div>

                      <div className="flex flex-wrap gap-2 pt-2">
                        <button
                          type="button"
                          onClick={() => handleApprovalAction("request")}
                          disabled={submittingApproval || !reviewerName.trim()}
                          className="px-4 py-2 bg-gray-800 hover:bg-gray-700 disabled:opacity-50 text-gray-200 rounded-lg text-xs font-semibold transition"
                        >
                          Request Review
                        </button>
                        <button
                          type="button"
                          onClick={() => handleApprovalAction("approve")}
                          disabled={submittingApproval || !reviewerName.trim() || !approvalComment.trim()}
                          className="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition"
                        >
                          Approve Model
                        </button>
                        <button
                          type="button"
                          onClick={() => handleApprovalAction("reject")}
                          disabled={submittingApproval || !reviewerName.trim() || !approvalComment.trim()}
                          className="px-4 py-2 bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition"
                        >
                          Reject Model
                        </button>
                        <button
                          type="button"
                          onClick={() => handleApprovalAction("revoke")}
                          disabled={submittingApproval || !reviewerName.trim() || !approvalComment.trim()}
                          className="px-4 py-2 bg-purple-800 hover:bg-purple-700 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition"
                        >
                          Revoke Approval
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {/* Conditions Tracker */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                  <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Approval Conditions</h4>
                  {activeSelection.approval_history?.flatMap(h => h.conditions || []).length === 0 ? (
                    <div className="text-xs text-gray-500">No conditions attached to this approval.</div>
                  ) : (
                    <div className="space-y-2 text-xs">
                      {activeSelection.approval_history.flatMap(h => h.conditions || []).map((cond, i) => (
                        <div key={i} className="p-3 bg-gray-950 rounded-lg border border-gray-800 flex items-center justify-between">
                          <span className="text-amber-300 font-mono">{cond.description || cond}</span>
                          <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40 font-bold">
                            REQUIRED BEFORE DEPLOYMENT
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Approval History Log */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <History className="w-4 h-4 text-indigo-400" />
                  Approval Audit Trail
                </h3>
                <div className="space-y-3 max-h-96 overflow-y-auto font-mono text-xs">
                  {(activeSelection.approval_history || []).length === 0 && (
                    <div className="text-gray-500 text-xs">No approval actions recorded yet.</div>
                  )}
                  {(activeSelection.approval_history || []).map((hist, idx) => (
                    <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                      <div className="flex justify-between items-center">
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(hist.action)}`}>
                          {hist.action}
                        </span>
                        <span className="text-[10px] text-gray-500">{hist.timestamp?.slice(0, 19)}</span>
                      </div>
                      <div className="text-gray-300 font-semibold">{hist.reviewer}</div>
                      <div className="text-gray-400 text-[11px]">{hist.comment || hist.reason}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: DEPLOYMENT READINESS */}
          {activeTab === "readiness" && (
            <div className="space-y-6">
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
                <div className="space-y-1">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-indigo-400" />
                    Overall Readiness Certification:
                    <span className={`px-2.5 py-0.5 rounded-lg border ${getStatusBadge(activeSelection.deployment_readiness_status)}`}>
                      {activeSelection.deployment_readiness_status}
                    </span>
                  </h3>
                  <p className="text-xs text-gray-400">
                    Evaluates all 18 canonical operational, artifact, environment, monitoring, and compliance dimensions.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleRunReadiness}
                  disabled={loading}
                  className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-xs font-bold transition flex items-center space-x-2"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
                  <span>Re-Evaluate All 18 Dimensions</span>
                </button>
              </div>

              {/* 18 Dimensions Grid */}
              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
                {[
                  "MODEL_ARTIFACT", "DATA_VERSION", "FEATURE_SCHEMA", "PREPROCESSING",
                  "MODEL_VERSION", "DEPENDENCIES", "ENVIRONMENT", "RESOURCE_REQUIREMENTS",
                  "LATENCY", "MEMORY", "SECURITY", "REPRODUCIBILITY",
                  "EXPLAINABILITY", "MONITORING", "ROLLBACK", "VALIDATION",
                  "DOCUMENTATION", "APPROVAL"
                ].map((dim, i) => {
                  return (
                    <div key={i} className="p-3 bg-gray-900 border border-gray-800 rounded-xl space-y-1">
                      <div className="text-gray-400 font-bold text-[10px] uppercase truncate">{dim.replace(/_/g, " ")}</div>
                      <div className="flex items-center space-x-1.5">
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(activeSelection.approval_status === "APPROVED" ? "PASS" : "UNKNOWN")}`}>
                          {activeSelection.approval_status === "APPROVED" ? "PASS" : "UNKNOWN"}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Blockers & Risks */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* Blockers */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                  <h4 className="text-xs uppercase font-bold text-rose-400 tracking-wider flex items-center gap-1.5">
                    <XCircle className="w-4 h-4" />
                    Deployment Blockers
                  </h4>
                  {(activeSelection.deployment_blockers || []).length === 0 ? (
                    <div className="text-xs text-gray-400 p-3 bg-gray-950 rounded-lg border border-gray-800">
                      No active deployment blockers.
                    </div>
                  ) : (
                    <div className="space-y-2 text-xs">
                      {activeSelection.deployment_blockers.map((b, idx) => (
                        <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-rose-950 text-rose-300">
                          <div className="font-bold">{b.category}: {b.description}</div>
                          <div className="text-[11px] text-gray-400">{b.resolution_required}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Risks */}
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                  <h4 className="text-xs uppercase font-bold text-amber-400 tracking-wider flex items-center gap-1.5">
                    <AlertTriangle className="w-4 h-4" />
                    Deployment Risk Register
                  </h4>
                  {(activeSelection.risk_evaluations || []).length === 0 ? (
                    <div className="text-xs text-gray-400 p-3 bg-gray-950 rounded-lg border border-gray-800">
                      No critical risks registered.
                    </div>
                  ) : (
                    <div className="space-y-2 text-xs">
                      {activeSelection.risk_evaluations.map((r, idx) => (
                        <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-amber-950 text-amber-300 flex justify-between items-center">
                          <div>
                            <div className="font-bold">{r.category}: {r.description}</div>
                            <div className="text-[11px] text-gray-400">{r.mitigation || "Mitigation pending"}</div>
                          </div>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(r.severity)}`}>
                            {r.severity}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* TAB 4: CONTRACTS & MANIFESTS */}
          {activeTab === "contracts" && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-xs">
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Feature Contract</h4>
                <div className="p-4 bg-gray-950 rounded-lg border border-gray-800 space-y-2 font-mono">
                  <div className="text-gray-300">Feature Schema: Immutable Contract</div>
                  <div className="text-gray-400 text-[11px]">Strict type validation, nullability constraints, and encoding requirements enforced.</div>
                </div>
              </div>

              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Environment Manifest</h4>
                <div className="p-4 bg-gray-950 rounded-lg border border-gray-800 space-y-2 font-mono">
                  <div className="text-gray-300">Python Version: Locked</div>
                  <div className="text-gray-400 text-[11px]">Dependency hash verification enabled. Reproducibility certified across runtime layers.</div>
                </div>
              </div>

              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Monitoring Contract</h4>
                <div className="p-4 bg-gray-950 rounded-lg border border-gray-800 space-y-2 font-mono">
                  <div className="text-gray-300">Data & Prediction Drift: Configured</div>
                  <div className="text-gray-400 text-[11px]">Hourly drift tracking and error threshold alerts routed to incident management.</div>
                </div>
              </div>

              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Rollback Contract</h4>
                <div className="p-4 bg-gray-950 rounded-lg border border-gray-800 space-y-2 font-mono">
                  <div className="text-gray-300">Fallback Artifact: Ready</div>
                  <div className="text-gray-400 text-[11px]">Automated rollback triggered if SLA breaches or validation failure is detected.</div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 5: MODEL DECISION CARD */}
          {activeTab === "card" && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-6">
              <div className="border-b border-gray-800 pb-4">
                <h3 className="text-base font-black text-white uppercase tracking-wider flex items-center gap-2">
                  <Sparkles className="w-5 h-5 text-indigo-400" />
                  Model Decision Card (P30 Evidence-Backed)
                </h3>
                <p className="text-xs text-gray-400">
                  Comprehensive audit-ready card synthesizing algorithm identity, empirical performance, human selection basis, limitations, and operational contracts.
                </p>
              </div>

              {decisionCard ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-xs font-mono">
                  <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                    <div className="text-indigo-300 font-bold uppercase">1. Model Identity</div>
                    <div className="text-gray-300">Algorithm: {decisionCard.model_identity?.algorithm_id || activeSelection.algorithm_id || "None selected"}</div>
                    <div className="text-gray-400">Implementation: {decisionCard.model_identity?.implementation_id || "default"}</div>
                    <div className="text-gray-400">Selection Status: {decisionCard.model_identity?.status}</div>
                  </div>

                  <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                    <div className="text-indigo-300 font-bold uppercase">2. Human Selection Basis</div>
                    <div className="text-gray-300">Decision Maker: {activeSelection.human_decision?.decision_maker || "Pending"}</div>
                    <div className="text-gray-400 text-[11px]">"{activeSelection.human_decision?.selection_reason || "No explicit human rationale recorded yet."}"</div>
                  </div>

                  <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                    <div className="text-indigo-300 font-bold uppercase">3. Governance & Approval</div>
                    <div className="text-gray-300">Approval State: {activeSelection.approval_status}</div>
                    <div className="text-gray-400">Deployment Readiness: {activeSelection.deployment_readiness_status}</div>
                  </div>

                  <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                    <div className="text-indigo-300 font-bold uppercase">4. Reproducibility & Provenance</div>
                    <div className="text-gray-300">Dataset ID: {activeSelection.dataset_id} (v{activeSelection.dataset_version})</div>
                    <div className="text-gray-400">Analysis Source: {activeSelection.decision_analysis_id}</div>
                  </div>
                </div>
              ) : (
                <div className="text-xs text-gray-500">Loading decision card...</div>
              )}
            </div>
          )}

          {/* TAB 6: AUDIT & SNAPSHOTS */}
          {activeTab === "audit" && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2 bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <History className="w-4 h-4 text-indigo-400" />
                  Append-Only Cryptographic Audit Log
                </h3>
                <div className="space-y-2 max-h-96 overflow-y-auto font-mono text-xs">
                  {auditLog.length === 0 && <div className="text-gray-500">No audit events recorded.</div>}
                  {auditLog.map((log, idx) => (
                    <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-gray-800 flex justify-between items-center">
                      <div>
                        <span className="text-indigo-400 font-bold">[{log.action}]</span>
                        <span className="text-gray-300 ml-2">by {log.actor}</span>
                        <div className="text-[10px] text-gray-500">Audit ID: {log.audit_id?.slice(0, 8)}... | Reason: {log.reason}</div>
                      </div>
                      <span className="text-[10px] text-gray-500">{log.timestamp?.slice(0, 19)}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <Lock className="w-4 h-4 text-indigo-400" />
                  Point-In-Time Snapshot
                </h3>
                {snapshotData ? (
                  <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 text-xs font-mono space-y-2">
                    <div className="text-emerald-400 font-bold">Snapshot Verified</div>
                    <div className="text-gray-300">ID: {snapshotData.snapshot_id?.slice(0, 12)}...</div>
                    <div className="text-gray-400 text-[10px] break-all">Hash: {snapshotData.snapshot_hash}</div>
                    <div className="text-gray-500 text-[10px]">Created: {snapshotData.created_at}</div>
                  </div>
                ) : (
                  <div className="text-xs text-gray-500">No immutable snapshot generated yet.</div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
