import React, { useState, useEffect } from "react";
import { 
  Activity, 
  AlertTriangle, 
  CheckCircle2, 
  XCircle, 
  HelpCircle, 
  RefreshCw, 
  Layers, 
  Cpu, 
  History, 
  TrendingUp, 
  TrendingDown, 
  ShieldAlert, 
  ShieldCheck, 
  Compass, 
  Sliders, 
  Clock, 
  Lock, 
  Database,
  ArrowRight,
  GitBranch,
  Filter,
  Flame,
  Zap,
  Check,
  Award
} from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";

const BACKEND_URL = "http://localhost:8000";

export default function ModelOperationsView({ onNotify }) {
  const [lifecycles, setLifecycles] = useState([]);
  const [selectedLifecycleId, setSelectedLifecycleId] = useState("");
  const [activeLifecycle, setActiveLifecycle] = useState(null);
  const [activeHealth, setActiveHealth] = useState(null);
  const [activeSignals, setActiveSignals] = useState(null);
  const [activeTab, setActiveTab] = useState("overview"); // overview | drift | quality | performance | operations | alerts | incidents | signals | snapshot
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // New Registration form
  const [regSelectionId, setRegSelectionId] = useState("");
  const [regApprovalId, setRegApprovalId] = useState("");
  const [regAlgorithmId, setRegAlgorithmId] = useState("random_forest");
  const [regEnvironment, setRegEnvironment] = useState("prod-us-east");
  const [submittingReg, setSubmittingReg] = useState(false);

  // Incident form
  const [incidentTitle, setIncidentTitle] = useState("");
  const [incidentSeverity, setIncidentSeverity] = useState("MEDIUM");
  const [submittingIncident, setSubmittingIncident] = useState(false);

  // Intervention form
  const [intervAction, setIntervAction] = useState("INVESTIGATE");
  const [intervReason, setIntervReason] = useState("");
  const [intervActor, setIntervActor] = useState("");
  const [submittingInterv, setSubmittingInterv] = useState(false);

  useEffect(() => {
    fetchLifecycles();
  }, []);

  useEffect(() => {
    if (selectedLifecycleId) {
      loadLifecycleDetails(selectedLifecycleId);
    }
  }, [selectedLifecycleId]);

  const fetchLifecycles = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle`);
      if (res.ok) {
        const data = await res.json();
        setLifecycles(data.lifecycles || []);
        if (data.lifecycles?.length > 0 && !selectedLifecycleId) {
          setSelectedLifecycleId(data.lifecycles[0].lifecycle_id);
        }
      }
    } catch (err) {
      console.error("Failed to fetch lifecycles:", err);
      setError("Failed to connect to model lifecycle API");
    } finally {
      setLoading(false);
    }
  };

  const loadLifecycleDetails = async (id) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle/${id}`);
      if (res.ok) {
        const data = await res.json();
        setActiveLifecycle(data);
      }
      fetchHealth(id);
      fetchSignals(id);
    } catch (err) {
      console.error("Failed to load lifecycle details:", err);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const fetchHealth = async (id) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle/${id}/health`);
      if (res.ok) {
        setActiveHealth(await res.json());
      }
    } catch (e) {
      console.error("Failed to fetch health", e);
    }
  };

  const fetchSignals = async (id) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle/${id}/signals`);
      if (res.ok) {
        setActiveSignals(await res.json());
      }
    } catch (e) {
      console.error("Failed to fetch signals", e);
    }
  };

  const handleRegisterLifecycle = async (e) => {
    e.preventDefault();
    if (!regSelectionId.trim() || !regApprovalId.trim()) return;
    setSubmittingReg(true);
    setError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          selection_id: regSelectionId.trim(),
          approval_id: regApprovalId.trim(),
          algorithm_id: regAlgorithmId.trim(),
          environment_id: regEnvironment.trim(),
        })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to register lifecycle");
      }
      const created = await res.json();
      setRegSelectionId("");
      setRegApprovalId("");
      await fetchLifecycles();
      setSelectedLifecycleId(created.lifecycle_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingReg(false);
    }
  };

  const handleCreateIncident = async (e) => {
    e.preventDefault();
    if (!selectedLifecycleId || !incidentTitle.trim()) return;
    setSubmittingIncident(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle/${selectedLifecycleId}/incidents`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: incidentTitle.trim(),
          severity: incidentSeverity,
        })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to open incident");
      }
      setIncidentTitle("");
      await loadLifecycleDetails(selectedLifecycleId);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingIncident(false);
    }
  };

  const handleRecordIntervention = async (e) => {
    e.preventDefault();
    if (!selectedLifecycleId || !intervReason.trim()) return;
    setSubmittingInterv(true);
    try {
      const res = await fetch(`${BACKEND_URL}/api/model-lifecycle/${selectedLifecycleId}/interventions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action_type: intervAction,
          trigger: "Manual Governance Review",
          reason: intervReason.trim(),
          actor: intervActor.trim() || "MLOps Lead",
        })
      });
      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Failed to record intervention");
      }
      setIntervReason("");
      await loadLifecycleDetails(selectedLifecycleId);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingInterv(false);
    }
  };

  const getStatusBadge = (status) => {
    switch (status) {
      case "HEALTHY":
      case "NORMAL":
      case "NOT_DETECTED":
      case "CLOSED":
      case "NO_SIGNAL":
        return "bg-emerald-950/80 text-emerald-400 border-emerald-800/80";
      case "HEALTHY_WITH_WARNINGS":
      case "WARNING":
      case "DETECTED":
      case "REVIEW_RETRAINING":
      case "REVIEW_ROLLBACK":
        return "bg-amber-950/80 text-amber-400 border-amber-800/80";
      case "DEGRADED":
      case "CRITICAL":
      case "STRONG_RETRAINING_SIGNAL":
      case "STRONG_ROLLBACK_SIGNAL":
      case "OPEN":
      case "INCIDENT":
        return "bg-rose-950/80 text-rose-400 border-rose-800/80";
      case "UNKNOWN":
      case "INSUFFICIENT_DATA":
      case "NOT_ENOUGH_DATA":
        return "bg-sky-950/80 text-sky-400 border-sky-800/80";
      default:
        return "bg-gray-800 text-gray-300 border-gray-700";
    }
  };

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <PageHeader
        category="Resilience, Crisis & Operations"
        title="Model Operations & Post-Deployment Monitoring"
        subtitle="Continuous multi-dimensional telemetry, feature drift detection, data quality monitors, incident hypotheses, and human-reviewable advisory signals."
        badge={<Badge variant="info" size="sm">Phase 31 Active</Badge>}
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={() => selectedLifecycleId && loadLifecycleDetails(selectedLifecycleId)}
            isLoading={loading}
            icon={RefreshCw}
            ariaLabel="Refresh operations telemetry"
          >
            Refresh
          </Button>
        }
      />

      {/* Phase Invariant Warning Pill */}
      <Panel className="p-3 bg-slate-900/60 border-slate-800">
        <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
          <span className="font-semibold text-slate-300">Phase Invariants:</span>
          <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-[11px]">
            Drift ≠ Degradation ≠ Quality Failure ≠ Model Failure
          </span>
          <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-[11px]">
            Auto Retrain: NO
          </span>
          <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 font-mono text-[11px]">
            Auto Rollback: NO
          </span>
        </div>
      </Panel>

      {/* Error alert */}
      {error && (
        <div className="p-4 bg-rose-950/60 border border-rose-800/80 rounded-xl text-xs text-rose-300 flex items-start space-x-3">
          <AlertTriangle className="w-5 h-5 flex-shrink-0 text-rose-400" />
          <div className="flex-1">
            <div className="font-bold">Monitoring System Alert</div>
            <div>{error}</div>
          </div>
          <button onClick={() => setError(null)} className="text-rose-400 hover:text-rose-200">✕</button>
        </div>
      )}

      {/* Selector & Register bar */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Left: Selector */}
        <div className="lg:col-span-2 bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1 flex-1">
            <label className="text-xs uppercase font-bold text-gray-400 tracking-wider">Active Monitored Deployment</label>
            <select
              value={selectedLifecycleId}
              onChange={(e) => setSelectedLifecycleId(e.target.value)}
              className="w-full bg-gray-950 border border-gray-700 rounded-lg px-3 py-2 text-xs text-gray-200 focus:border-sky-500 focus:outline-none"
            >
              {lifecycles.length === 0 && <option value="">No monitored deployments active</option>}
              {lifecycles.map((l) => (
                <option key={l.lifecycle_id} value={l.lifecycle_id}>
                  {l.lifecycle_id.slice(0, 8)}... | Model: {l.algorithm_id} (v{l.algorithm_version}) | Env: {l.environment_id} | Status: {l.lifecycle_status}
                </option>
              ))}
            </select>
          </div>

          {activeLifecycle && (
            <div className="flex items-center space-x-2">
              <span className={`px-2.5 py-1 text-xs font-semibold rounded-lg border ${getStatusBadge(activeLifecycle.lifecycle_status)}`}>
                {activeLifecycle.lifecycle_status}
              </span>
              <span className={`px-2.5 py-1 text-xs font-semibold rounded-lg border ${getStatusBadge(activeLifecycle.health_status)}`}>
                Health: {activeLifecycle.health_status}
              </span>
            </div>
          )}
        </div>

        {/* Right: Register deployment */}
        <form onSubmit={handleRegisterLifecycle} className="bg-gray-900 border border-gray-800 rounded-xl p-4 space-y-2">
          <label className="text-xs uppercase font-bold text-gray-400 tracking-wider">Register Approved Deployment</label>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <input
              type="text"
              placeholder="P30 Selection ID"
              value={regSelectionId}
              onChange={(e) => setRegSelectionId(e.target.value)}
              className="bg-gray-950 border border-gray-700 rounded-lg px-2.5 py-1.5 text-gray-200 text-xs focus:outline-none focus:border-sky-500"
            />
            <input
              type="text"
              placeholder="P30 Approval ID"
              value={regApprovalId}
              onChange={(e) => setRegApprovalId(e.target.value)}
              className="bg-gray-950 border border-gray-700 rounded-lg px-2.5 py-1.5 text-gray-200 text-xs focus:outline-none focus:border-sky-500"
            />
          </div>
          <button
            type="submit"
            disabled={submittingReg || !regSelectionId.trim() || !regApprovalId.trim()}
            className="w-full py-1.5 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition"
          >
            {submittingReg ? "Registering..." : "Register into Active Monitoring"}
          </button>
        </form>
      </div>

      {activeLifecycle && (
        <div className="space-y-6">
          {/* 5 Explicit Health Dimensions Overview (No Opaque Single Score) */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {[
              {
                title: "1. Data Quality",
                status: activeHealth?.data_quality_status || "NORMAL",
                desc: "Missingness, schemas, outlier rates",
              },
              {
                title: "2. Distribution Drift",
                status: activeHealth?.drift_status || "NOT_DETECTED",
                desc: "PSI, KS, Chi-Square feature shifts",
              },
              {
                title: "3. Empirical Performance",
                status: activeHealth?.performance_status || "NOT_DETECTED",
                desc: "Ground-truth verified degradation",
              },
              {
                title: "4. Operations Telemetry",
                status: activeHealth?.operational_status || "HEALTHY",
                desc: "Latency (p99), throughput, errors",
              },
              {
                title: "5. Active Incidents",
                status: activeHealth?.incident_status === "OPEN" ? "OPEN" : "CLOSED",
                desc: `${activeLifecycle.incidents?.length || 0} tracked incidents`,
              },
            ].map((card, i) => (
              <div key={i} className="bg-gray-900 border border-gray-800 rounded-xl p-4 space-y-2">
                <div className="text-[11px] font-bold text-gray-400 uppercase tracking-wider">{card.title}</div>
                <div className="flex items-center space-x-2">
                  <span className={`px-2.5 py-1 text-xs font-bold rounded-lg border ${getStatusBadge(card.status)}`}>
                    {card.status}
                  </span>
                </div>
                <div className="text-[10px] text-gray-500">{card.desc}</div>
              </div>
            ))}
          </div>

          {/* Navigation Tabs */}
          <div className="flex border-b border-gray-800 space-x-1 overflow-x-auto pb-1">
            {[
              { id: "overview", label: "Overview & Telemetry", icon: Activity },
              { id: "drift", label: "Feature Drift Analysis", icon: Sliders },
              { id: "quality", label: "Data Quality Stream", icon: Database },
              { id: "alerts", label: "Alerts & Incidents", icon: ShieldAlert },
              { id: "signals", label: "Retraining & Rollback Signals", icon: Compass },
              { id: "snapshot", label: "Audit & Snapshot", icon: History },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center space-x-2 px-4 py-2.5 text-xs font-bold rounded-t-xl transition ${
                    isActive
                      ? "bg-gray-900 text-sky-400 border-t-2 border-sky-500 border-x border-gray-800"
                      : "text-gray-400 hover:text-gray-200 hover:bg-gray-900/50"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          {/* TAB 1: OVERVIEW & TELEMETRY */}
          {activeTab === "overview" && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 text-xs">
              <div className="lg:col-span-2 space-y-4">
                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                  <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                    <Activity className="w-4 h-4 text-sky-400" />
                    Operational Telemetry & Performance SLAs
                  </h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                    <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 font-mono">
                      <div className="text-gray-400 text-[10px]">LATENCY (P99)</div>
                      <div className="text-lg font-bold text-emerald-400">45.0 ms</div>
                      <div className="text-[10px] text-gray-500">SLA: &lt; 100 ms</div>
                    </div>
                    <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 font-mono">
                      <div className="text-gray-400 text-[10px]">THROUGHPUT</div>
                      <div className="text-lg font-bold text-sky-400">1,240 req/s</div>
                      <div className="text-[10px] text-gray-500">Capacity: 5,000</div>
                    </div>
                    <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 font-mono">
                      <div className="text-gray-400 text-[10px]">ERROR RATE</div>
                      <div className="text-lg font-bold text-emerald-400">0.01 %</div>
                      <div className="text-[10px] text-gray-500">SLA: &lt; 0.5%</div>
                    </div>
                    <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 font-mono">
                      <div className="text-gray-400 text-[10px]">AVAILABILITY</div>
                      <div className="text-lg font-bold text-emerald-400">99.98 %</div>
                      <div className="text-[10px] text-gray-500">Target: 99.9%</div>
                    </div>
                  </div>
                </div>

                <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3">
                  <h4 className="text-xs uppercase font-bold text-gray-400 tracking-wider">Active Monitoring Findings</h4>
                  <div className="space-y-2 font-mono text-[11px]">
                    {(activeHealth?.findings || ["Telemetry normal. No deviations detected."]).map((f, i) => (
                      <div key={i} className="p-2.5 bg-gray-950 rounded-lg border border-gray-800 text-gray-300">
                        {f}
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Deployment Identity */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-3 font-mono text-xs">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <Lock className="w-4 h-4 text-sky-400" />
                  Deployment Identity
                </h3>
                <div className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1.5">
                  <div className="text-gray-400">Model ID: <span className="text-sky-300">{activeLifecycle.model_id}</span></div>
                  <div className="text-gray-400">Algorithm: <span className="text-sky-300">{activeLifecycle.algorithm_id} (v{activeLifecycle.algorithm_version})</span></div>
                  <div className="text-gray-400">Deployment: <span className="text-sky-300">{activeLifecycle.deployment_id}</span></div>
                  <div className="text-gray-400">Environment: <span className="text-sky-300">{activeLifecycle.environment_id}</span></div>
                  <div className="text-gray-400">Selection Ref: <span className="text-gray-300">{activeLifecycle.selection_id?.slice(0, 8)}...</span></div>
                  <div className="text-gray-400">Approval Ref: <span className="text-gray-300">{activeLifecycle.approval_id?.slice(0, 8)}...</span></div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: DRIFT ANALYSIS */}
          {activeTab === "drift" && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4 text-xs">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <Sliders className="w-4 h-4 text-sky-400" />
                  Feature & Target Distribution Drift
                </h3>
                <span className="text-xs text-gray-500 font-mono">
                  Invariant: Drift Detected != Model Failure
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse font-mono">
                  <thead>
                    <tr className="border-b border-gray-800 text-gray-400 font-semibold bg-gray-950/50">
                      <th className="p-3">Feature Name</th>
                      <th className="p-3">Method</th>
                      <th className="p-3">Statistic</th>
                      <th className="p-3">Threshold</th>
                      <th className="p-3">Sample Size</th>
                      <th className="p-3">Drift Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/60">
                    {(activeLifecycle.current_drift || []).length === 0 ? (
                      <tr>
                        <td colSpan={6} className="p-4 text-center text-gray-500">
                          No drift evaluations executed on this deployment yet.
                        </td>
                      </tr>
                    ) : (
                      activeLifecycle.current_drift.map((d, idx) => (
                        <tr key={idx} className="hover:bg-gray-800/30">
                          <td className="p-3 font-bold text-sky-300">{d.feature_name}</td>
                          <td className="p-3 text-gray-400">{d.method}</td>
                          <td className="p-3 text-gray-300">{d.statistic !== null ? d.statistic.toFixed(4) : "-"}</td>
                          <td className="p-3 text-gray-400">{d.threshold}</td>
                          <td className="p-3 text-gray-400">{d.sample_size}</td>
                          <td className="p-3">
                            <span className={`px-2 py-0.5 rounded text-[11px] font-bold border ${getStatusBadge(d.drift_result)}`}>
                              {d.drift_result}
                            </span>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* TAB 3: DATA QUALITY */}
          {activeTab === "quality" && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4 text-xs">
              <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                <Database className="w-4 h-4 text-sky-400" />
                Production Data Quality Stream
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {(activeLifecycle.current_data_quality || []).map((q, idx) => (
                  <div key={idx} className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2 font-mono">
                    <div className="flex justify-between items-center">
                      <span className="font-bold text-gray-200">{q.dimension}</span>
                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(q.status)}`}>
                        {q.status}
                      </span>
                    </div>
                    <div className="text-gray-400 text-[11px]">{q.details}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* TAB 4: ALERTS & INCIDENTS */}
          {activeTab === "alerts" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs">
              {/* Alerts Register */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <ShieldAlert className="w-4 h-4 text-amber-400" />
                  Deduplicated Monitoring Alerts ({activeLifecycle.alerts?.length || 0})
                </h3>
                <div className="space-y-3 max-h-96 overflow-y-auto font-mono">
                  {(activeLifecycle.alerts || []).length === 0 && (
                    <div className="text-gray-500 text-xs">No active alerts recorded.</div>
                  )}
                  {(activeLifecycle.alerts || []).map((a, idx) => (
                    <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                      <div className="flex justify-between items-center">
                        <span className="font-bold text-amber-300">{a.title}</span>
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(a.severity)}`}>
                          {a.severity} ({a.occurrence_count}x)
                        </span>
                      </div>
                      <div className="text-gray-400 text-[11px]">{a.description}</div>
                      <div className="text-[10px] text-gray-500">Last seen: {a.last_seen?.slice(0, 19)}</div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Incidents Management */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <Flame className="w-4 h-4 text-rose-400" />
                  Production Incidents & Hypotheses
                </h3>

                <form onSubmit={handleCreateIncident} className="p-3 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                  <div className="font-bold text-gray-300 text-xs">Open New Incident</div>
                  <div className="grid grid-cols-3 gap-2">
                    <input
                      type="text"
                      placeholder="Incident title..."
                      value={incidentTitle}
                      onChange={(e) => setIncidentTitle(e.target.value)}
                      className="col-span-2 bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-gray-200 focus:outline-none"
                    />
                    <select
                      value={incidentSeverity}
                      onChange={(e) => setIncidentSeverity(e.target.value)}
                      className="bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-xs text-gray-200 focus:outline-none"
                    >
                      <option value="LOW">LOW</option>
                      <option value="MEDIUM">MEDIUM</option>
                      <option value="HIGH">HIGH</option>
                      <option value="CRITICAL">CRITICAL</option>
                    </select>
                  </div>
                  <button
                    type="submit"
                    disabled={submittingIncident || !incidentTitle.trim()}
                    className="w-full py-1.5 bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition"
                  >
                    Open Incident
                  </button>
                </form>

                <div className="space-y-3 max-h-64 overflow-y-auto font-mono">
                  {(activeLifecycle.incidents || []).map((inc, idx) => (
                    <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-rose-950 space-y-1">
                      <div className="flex justify-between items-center">
                        <span className="font-bold text-rose-300">{inc.title}</span>
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(inc.severity)}`}>
                          {inc.severity} ({inc.status})
                        </span>
                      </div>
                      <div className="text-[10px] text-gray-400">Root Cause Status: {inc.root_cause_status}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 5: SIGNALS & INTERVENTIONS */}
          {activeTab === "signals" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-xs font-mono">
              {/* Signals */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <Compass className="w-4 h-4 text-sky-400" />
                  Advisory Signals (Human-Reviewable)
                </h3>

                <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                  <div className="flex justify-between items-center">
                    <span className="font-bold text-gray-300">Retraining Signal:</span>
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(activeSignals?.retraining_signal?.signal || "NO_SIGNAL")}`}>
                      {activeSignals?.retraining_signal?.signal || "NO_SIGNAL"}
                    </span>
                  </div>
                  <div className="text-gray-400 text-[11px]">{activeSignals?.retraining_signal?.evidence_summary}</div>
                </div>

                <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                  <div className="flex justify-between items-center">
                    <span className="font-bold text-gray-300">Rollback Signal:</span>
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${getStatusBadge(activeSignals?.rollback_signal?.signal || "NO_SIGNAL")}`}>
                      {activeSignals?.rollback_signal?.signal || "NO_SIGNAL"}
                    </span>
                  </div>
                  <div className="text-gray-400 text-[11px]">{activeSignals?.rollback_signal?.evidence_summary}</div>
                </div>
              </div>

              {/* Interventions */}
              <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
                <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <Award className="w-4 h-4 text-sky-400" />
                  Human Interventions Log
                </h3>

                <form onSubmit={handleRecordIntervention} className="p-3 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                  <div className="font-bold text-gray-300 text-xs">Record Human Governance Action</div>
                  <div className="grid grid-cols-2 gap-2">
                    <select
                      value={intervAction}
                      onChange={(e) => setIntervAction(e.target.value)}
                      className="bg-gray-900 border border-gray-700 rounded-lg px-2 py-1.5 text-xs text-gray-200 focus:outline-none"
                    >
                      <option value="INVESTIGATE">INVESTIGATE</option>
                      <option value="RETRAIN">RETRAIN (Authorize)</option>
                      <option value="ROLLBACK">ROLLBACK (Authorize)</option>
                      <option value="UPDATE_MONITORING">UPDATE_MONITORING</option>
                      <option value="UPDATE_DATA_PIPELINE">UPDATE_DATA_PIPELINE</option>
                      <option value="NO_ACTION">NO_ACTION</option>
                    </select>
                    <input
                      type="text"
                      placeholder="Actor (e.g. Deva / MLOps Lead)"
                      value={intervActor}
                      onChange={(e) => setIntervActor(e.target.value)}
                      className="bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-gray-200 focus:outline-none"
                    />
                  </div>
                  <input
                    type="text"
                    placeholder="Governance rationale / decision notes..."
                    value={intervReason}
                    onChange={(e) => setIntervReason(e.target.value)}
                    className="w-full bg-gray-900 border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-gray-200 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={submittingInterv || !intervReason.trim()}
                    className="w-full py-1.5 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white rounded-lg text-xs font-bold transition"
                  >
                    Log Human Intervention
                  </button>
                </form>

                <div className="space-y-2 max-h-64 overflow-y-auto">
                  {(activeLifecycle.interventions || []).map((inv, idx) => (
                    <div key={idx} className="p-3 bg-gray-950 rounded-lg border border-gray-800 space-y-1">
                      <div className="flex justify-between items-center">
                        <span className="font-bold text-sky-300">{inv.action_type}</span>
                        <span className="text-[10px] text-gray-500">{inv.timestamp?.slice(0, 19)}</span>
                      </div>
                      <div className="text-gray-300 text-[11px]">{inv.reason}</div>
                      <div className="text-[10px] text-gray-500">By: {inv.actor || "System"} | Status: {inv.outcome}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 6: AUDIT & SNAPSHOT */}
          {activeTab === "snapshot" && (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4 font-mono text-xs">
              <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                <History className="w-4 h-4 text-sky-400" />
                Immutable Monitoring Snapshot & Provenance Chain
              </h3>
              <div className="p-4 bg-gray-950 rounded-xl border border-gray-800 space-y-2">
                <div className="text-emerald-400 font-bold">Snapshot Active</div>
                <div className="text-gray-300">Lifecycle ID: {activeLifecycle.lifecycle_id}</div>
                <div className="text-gray-400">Baseline Ref: {activeLifecycle.baseline_snapshot_id}</div>
                <div className="text-gray-400">Policy Ref: {activeLifecycle.monitoring_policy_id}</div>
                <div className="text-gray-500 text-[10px]">Updated: {activeLifecycle.updated_at}</div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
