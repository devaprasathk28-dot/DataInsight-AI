import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  ShieldCheck,
  Users,
  FileWarning,
  RefreshCw,
  Clock,
  Search,
  Activity,
  CheckCircle2,
  XCircle,
  HelpCircle,
  ArrowRight,
  FileText,
  Layers,
  ChevronRight,
  Sliders,
  ExternalLink,
  Info
} from "lucide-react";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";
import EmptyState from "./ui/EmptyState";

const BACKEND_URL = "http://localhost:8000";

const getSeverityBadgeVariant = (severity) => {
  switch (severity) {
    case "CRITICAL":
    case "HIGH":
      return "error";
    case "MEDIUM":
      return "warning";
    case "LOW":
      return "info";
    case "UNKNOWN":
    case "CONFLICTING":
      return "purple";
    default:
      return "neutral";
  }
};

const getStatusBadgeVariant = (status) => {
  switch (status) {
    case "RECOVERED":
    case "CONTAINED":
      return "success";
    case "SUBSTANTIATED":
      return "error";
    case "DETECTED":
    case "REPORTED":
    case "TRIAGED":
      return "warning";
    case "UNDER_INVESTIGATION":
      return "purple";
    case "CLOSED":
      return "neutral";
    default:
      return "neutral";
  }
};

const severityColors = {
  CRITICAL: "bg-red-950/70 border-red-500/60 text-red-300",
  HIGH: "bg-orange-950/70 border-orange-500/60 text-orange-300",
  MEDIUM: "bg-amber-950/70 border-amber-500/60 text-amber-300",
  LOW: "bg-blue-950/70 border-blue-500/60 text-blue-300",
  INFORMATIONAL: "bg-slate-900 border-slate-700 text-slate-300",
  UNKNOWN: "bg-purple-950/50 border-purple-500/40 text-purple-300",
  CONFLICTING: "bg-pink-950/50 border-pink-500/40 text-pink-300",
};

const statusColors = {
  DETECTED: "bg-amber-950/50 border-amber-500/40 text-amber-300",
  REPORTED: "bg-blue-950/50 border-blue-500/40 text-blue-300",
  TRIAGED: "bg-indigo-950/50 border-indigo-500/40 text-indigo-300",
  UNDER_INVESTIGATION: "bg-purple-950/50 border-purple-500/40 text-purple-300",
  SUBSTANTIATED: "bg-red-950/50 border-red-500/40 text-red-300",
  CONTAINED: "bg-cyan-950/50 border-cyan-500/40 text-cyan-300",
  RECOVERED: "bg-emerald-950/50 border-emerald-500/40 text-emerald-300",
  CLOSED: "bg-slate-900 border-slate-700 text-slate-400",
  UNKNOWN: "bg-slate-900 border-slate-700 text-slate-400",
  CONFLICTING: "bg-pink-950/50 border-pink-500/40 text-pink-300",
};

export default function IncidentSafetyView() {
  const [incidents, setIncidents] = useState([]);
  const [selectedIncidentId, setSelectedIncidentId] = useState(null);
  const [selectedIncidentDetail, setSelectedIncidentDetail] = useState(null);
  const [activeTab, setActiveTab] = useState("overview"); // overview, detail, safety
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState(null);

  const fetchIncidents = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/api/incidents`);
      if (res.ok) {
        const data = await res.json();
        setIncidents(data);
        if (data.length > 0 && !selectedIncidentId) {
          setSelectedIncidentId(data[0].incident_id);
        }
      } else {
        setIncidents([]);
      }
    } catch (err) {
      console.error("Failed to fetch incidents:", err);
      setIncidents([]);
    } finally {
      setLoading(false);
    }
  };

  const fetchIncidentDetail = async (incidentId) => {
    if (!incidentId) return;
    setDetailLoading(true);
    try {
      const [incRes, sigRes, tmRes, evRes, impRes, harmRes, cslRes, rcRes, invRes, fndRes, recRes, scRes, revRes] = await Promise.all([
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}`).then(r => r.ok ? r.json() : null),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/signals`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/timeline`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/evidence`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/impact`).then(r => r.ok ? r.json() : { impacts: [], affected_parties: [] }),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/harm`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/causality`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/root-cause`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/investigation`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/findings`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/recommendations`).then(r => r.ok ? r.json() : []),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/safety-case`).then(r => r.ok ? r.json() : { safety_cases: [], safety_events: [], near_misses: [] }),
        fetch(`${BACKEND_URL}/api/incidents/${incidentId}/reviews`).then(r => r.ok ? r.json() : []),
      ]);

      setSelectedIncidentDetail({
        incident: incRes,
        signals: sigRes || [],
        timeline: tmRes || [],
        evidence: evRes || [],
        impact: impRes || { impacts: [], affected_parties: [] },
        harm: harmRes || [],
        causality: cslRes || [],
        root_cause: rcRes || [],
        investigation: invRes || [],
        findings: fndRes || [],
        recommendations: recRes || [],
        safety_case: scRes || { safety_cases: [], safety_events: [], near_misses: [] },
        reviews: revRes || [],
      });
    } catch (err) {
      console.error("Failed to load incident detail:", err);
    } finally {
      setDetailLoading(false);
    }
  };

  useEffect(() => {
    fetchIncidents();
  }, []);

  useEffect(() => {
    if (selectedIncidentId) {
      fetchIncidentDetail(selectedIncidentId);
    }
  }, [selectedIncidentId]);

  // Aggregate metric counts
  const openCount = incidents.filter(i => !["CLOSED", "RECOVERED"].includes(i.status)).length;
  const underInvestigationCount = incidents.filter(i => i.status === "UNDER_INVESTIGATION").length;
  const substantiatedCount = incidents.filter(i => i.status === "SUBSTANTIATED").length;
  const unknownOrConflictingCount = incidents.filter(i => ["UNKNOWN", "CONFLICTING"].includes(i.status) || ["UNKNOWN", "CONFLICTING"].includes(i.severity)).length;
  const reviewsRequiredCount = incidents.filter(i => (i.review_ids || []).length === 0 && !["CLOSED"].includes(i.status)).length;

  return (
    <div className="space-y-6 text-slate-100">
      <PageHeader
        category="Governance, Risk & Safety"
        title="AI Incident, Harm & Safety Intelligence"
        subtitle="Evidence-first incident intelligence, harm documentation, and conservative causal analysis. No automatic actions or opaque safety scores."
        badge={<Badge variant="error" size="sm">Phase 37</Badge>}
        actions={
          <div className="flex items-center gap-3">
            <div className="inline-flex rounded-lg bg-slate-900 p-1 border border-slate-800" role="tablist" aria-label="Incident views">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "overview"}
                onClick={() => setActiveTab("overview")}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition ${
                  activeTab === "overview" ? "bg-blue-600 text-white shadow-sm" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Incident Overview
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "detail"}
                onClick={() => setActiveTab("detail")}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition ${
                  activeTab === "detail" ? "bg-blue-600 text-white shadow-sm" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Incident Detail
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "safety"}
                onClick={() => setActiveTab("safety")}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition ${
                  activeTab === "safety" ? "bg-blue-600 text-white shadow-sm" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Safety Intelligence
              </button>
            </div>

            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                fetchIncidents();
                if (selectedIncidentId) fetchIncidentDetail(selectedIncidentId);
              }}
              isLoading={loading || detailLoading}
              icon={RefreshCw}
              ariaLabel="Refresh incidents"
            >
              Refresh
            </Button>
          </div>
        }
      />

      {/* Main KPI Matrix */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3.5">
        {[
          { label: "Open Incidents", value: openCount, tone: "text-amber-400", icon: AlertTriangle },
          { label: "Under Investigation", value: underInvestigationCount, tone: "text-purple-400", icon: Activity },
          { label: "Substantiated", value: substantiatedCount, tone: "text-rose-400", icon: ShieldCheck },
          { label: "Near Misses", value: selectedIncidentDetail?.safety_case?.near_misses?.length ?? "—", tone: "text-sky-400", icon: FileWarning },
          { label: "Unknown / Conflicting", value: unknownOrConflictingCount, tone: "text-purple-400", icon: HelpCircle },
          { label: "Reviews Required", value: reviewsRequiredCount, tone: "text-blue-400", icon: Users },
        ].map((card, idx) => {
          const Icon = card.icon;
          return (
            <Panel key={idx} className="p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-400">{card.label}</span>
                <Icon className={`h-4 w-4 ${card.tone}`} aria-hidden="true" />
              </div>
              <div className="mt-3 text-2xl font-bold text-slate-100 tracking-tight">{card.value}</div>
            </Panel>
          );
        })}
      </div>

      {/* TAB 1: Incident Overview */}
      {activeTab === "overview" && (
        <div className="space-y-6">
          <Panel
            title="Active Incident Registry"
            subtitle="Append-only record of real-world anomalies, model degradation, and observed safety events."
            icon={AlertTriangle}
          >

            {loading ? (
              <div className="py-12 text-center text-slate-400 text-sm">Loading incident registry...</div>
            ) : incidents.length === 0 ? (
              <div className="py-12 text-center text-slate-400 text-sm">
                No incident records registered. Epistemic uncertainty is preserved; absence of records does not confirm absence of issues.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 font-semibold uppercase tracking-wider">
                      <th className="pb-3 px-3">Incident ID</th>
                      <th className="pb-3 px-3">Model</th>
                      <th className="pb-3 px-3">Type</th>
                      <th className="pb-3 px-3">Title</th>
                      <th className="pb-3 px-3">Status</th>
                      <th className="pb-3 px-3">Severity</th>
                      <th className="pb-3 px-3 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/50">
                    {incidents.map((inc) => (
                      <tr
                        key={inc.incident_id}
                        className={`hover:bg-slate-800/40 transition cursor-pointer ${
                          selectedIncidentId === inc.incident_id ? "bg-indigo-950/20" : ""
                        }`}
                        onClick={() => {
                          setSelectedIncidentId(inc.incident_id);
                          setActiveTab("detail");
                        }}
                      >
                        <td className="py-3 px-3 font-mono font-bold text-indigo-300">{inc.incident_id}</td>
                        <td className="py-3 px-3 text-slate-300 font-medium">{inc.model_id}</td>
                        <td className="py-3 px-3 text-slate-400">{inc.incident_type}</td>
                        <td className="py-3 px-3 text-slate-200 font-medium max-w-xs truncate">{inc.title}</td>
                        <td className="py-3 px-3">
                          <Badge variant={getStatusBadgeVariant(inc.status)} size="xs">
                            {inc.status}
                          </Badge>
                        </td>
                        <td className="py-3 px-3">
                          <Badge variant={getSeverityBadgeVariant(inc.severity)} size="xs">
                            {inc.severity}
                          </Badge>
                        </td>
                        <td className="py-3 px-3 text-right">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedIncidentId(inc.incident_id);
                              setActiveTab("detail");
                            }}
                            className="text-xs text-blue-400 hover:text-blue-300 inline-flex items-center gap-1 font-medium"
                          >
                            Inspect <ArrowRight className="h-3 w-3" aria-hidden="true" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </div>
      )}

      {/* TAB 2: Incident Detail */}
      {activeTab === "detail" && (
        <div className="space-y-6">
          {!selectedIncidentDetail ? (
            <div className="py-12 text-center text-slate-400 text-sm">
              Please select an incident from the Overview tab to view detailed evidence, timeline, and causality.
            </div>
          ) : (
            <div className="space-y-6">
              {/* Incident Header Card */}
              <div className="rounded-2xl border border-slate-800/80 bg-slate-900/80 p-6">
                <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2 text-xs font-mono text-indigo-400 font-bold mb-1">
                      <span>{selectedIncidentDetail.incident.incident_id}</span>
                      <span className="text-slate-600">•</span>
                      <span>Model: {selectedIncidentDetail.incident.model_id}</span>
                      {selectedIncidentDetail.incident.fleet_id && (
                        <>
                          <span className="text-slate-600">•</span>
                          <span>Fleet: {selectedIncidentDetail.incident.fleet_id}</span>
                        </>
                      )}
                    </div>
                    <h2 className="text-xl font-bold text-white">{selectedIncidentDetail.incident.title}</h2>
                    <p className="text-sm text-slate-400 mt-1 max-w-3xl">{selectedIncidentDetail.incident.description}</p>
                  </div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className={`px-2.5 py-1 rounded-lg text-xs font-semibold border ${statusColors[selectedIncidentDetail.incident.status] || "bg-slate-800 text-slate-300"}`}>
                      Status: {selectedIncidentDetail.incident.status}
                    </span>
                    <span className={`px-2.5 py-1 rounded-lg text-xs font-semibold border ${severityColors[selectedIncidentDetail.incident.severity] || "bg-slate-800 text-slate-300"}`}>
                      Severity: {selectedIncidentDetail.incident.severity}
                    </span>
                  </div>
                </div>
              </div>

              {/* Multi-Dimensional Detail Sections */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* 1. Timeline */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <Clock className="h-4 w-4 text-indigo-400" />
                      Immutable Chronological Timeline
                    </h3>
                    <span className="text-[11px] text-slate-500 font-mono">Append-Only</span>
                  </div>
                  {selectedIncidentDetail.timeline.length === 0 ? (
                    <p className="text-xs text-slate-500 py-4">No timeline events recorded.</p>
                  ) : (
                    <div className="space-y-3 relative border-l border-slate-800 ml-2 pl-4">
                      {selectedIncidentDetail.timeline.map((evt, idx) => (
                        <div key={idx} className="relative">
                          <span className="absolute -left-[21px] top-1 h-2.5 w-2.5 rounded-full bg-indigo-500 ring-4 ring-slate-900" />
                          <div className="text-[11px] font-mono text-slate-400">{evt.timestamp}</div>
                          <div className="text-xs font-semibold text-slate-200 mt-0.5">{evt.event_type} — {evt.actor}</div>
                          <div className="text-xs text-slate-400 mt-0.5">{evt.description}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* 2. Evidence Records */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <FileText className="h-4 w-4 text-emerald-400" />
                      Empirical Evidence Vault
                    </h3>
                    <span className="text-[11px] text-slate-500 font-mono">{selectedIncidentDetail.evidence.length} Items</span>
                  </div>
                  {selectedIncidentDetail.evidence.length === 0 ? (
                    <p className="text-xs text-slate-500 py-4">No evidence records attached.</p>
                  ) : (
                    <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                      {selectedIncidentDetail.evidence.map((evi, idx) => (
                        <div key={idx} className="p-3 rounded-xl border border-slate-800 bg-slate-950/60 space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-mono text-emerald-400 font-bold">{evi.evidence_id}</span>
                            <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-emerald-950/50 border border-emerald-500/30 text-emerald-300">
                              {evi.strength}
                            </span>
                          </div>
                          <div className="text-xs text-slate-300 font-medium">{evi.description}</div>
                          <div className="text-[11px] text-slate-500 font-mono">Source: {evi.source} ({evi.evidence_type})</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* 3. Harm Assessment */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <ShieldCheck className="h-4 w-4 text-rose-400" />
                      Harm Assessment (Potential vs Observed)
                    </h3>
                  </div>
                  {selectedIncidentDetail.harm.length === 0 ? (
                    <p className="text-xs text-slate-500 py-4">No explicit harm assessment documented. Unconfirmed is not zero harm.</p>
                  ) : (
                    <div className="space-y-2.5">
                      {selectedIncidentDetail.harm.map((h, idx) => (
                        <div key={idx} className="p-3 rounded-xl border border-slate-800 bg-slate-950/60 space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-rose-300">{h.harm_type}</span>
                            <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-rose-950/60 border border-rose-500/40 text-rose-300">
                              State: {h.state}
                            </span>
                          </div>
                          <div className="text-xs text-slate-300">{h.description}</div>
                          <div className="text-[11px] text-slate-500">
                            Observed Realized: {h.observed ? "Yes (Corroborated)" : "No (Potential Only)"} • Confidence: {h.confidence}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* 4. Conservative Causal Assessment */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <Activity className="h-4 w-4 text-cyan-400" />
                      Causal Assessment (Correlation ≠ Causation)
                    </h3>
                  </div>
                  {selectedIncidentDetail.causality.length === 0 ? (
                    <p className="text-xs text-slate-500 py-4">No causal claims evaluated. Model output changes alone do not establish causality.</p>
                  ) : (
                    <div className="space-y-2.5">
                      {selectedIncidentDetail.causality.map((csl, idx) => (
                        <div key={idx} className="p-3 rounded-xl border border-slate-800 bg-slate-950/60 space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-slate-200">{csl.causal_claim}</span>
                            <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-cyan-950/60 border border-cyan-500/40 text-cyan-300">
                              {csl.causality_state}
                            </span>
                          </div>
                          {csl.alternative_explanations?.length > 0 && (
                            <div className="text-[11px] text-slate-400">
                              <span className="text-slate-500">Alternatives considered:</span> {csl.alternative_explanations.join("; ")}
                            </div>
                          )}
                          {csl.limitations?.length > 0 && (
                            <div className="text-[11px] text-amber-300/80">
                              <span className="text-amber-500">Limitations:</span> {csl.limitations.join("; ")}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* 5. Root-Cause Hypotheses */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <Layers className="h-4 w-4 text-purple-400" />
                      Root-Cause Hypotheses
                    </h3>
                  </div>
                  {selectedIncidentDetail.root_cause.length === 0 ? (
                    <p className="text-xs text-slate-500 py-4">No root-cause hypotheses proposed.</p>
                  ) : (
                    <div className="space-y-2.5">
                      {selectedIncidentDetail.root_cause.map((rc, idx) => (
                        <div key={idx} className="p-3 rounded-xl border border-slate-800 bg-slate-950/60 space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-purple-300">{rc.category}</span>
                            <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-purple-950/60 border border-purple-500/40 text-purple-300">
                              {rc.status}
                            </span>
                          </div>
                          <div className="text-xs text-slate-300">{rc.statement}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* 6. Advisory Corrective Recommendations */}
                <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-bold text-white flex items-center gap-2">
                      <Sliders className="h-4 w-4 text-indigo-400" />
                      Advisory Corrective Recommendations
                    </h3>
                    <span className="text-[10px] text-slate-500 uppercase font-mono">Not Auto-Executed</span>
                  </div>
                  {selectedIncidentDetail.recommendations.length === 0 ? (
                    <p className="text-xs text-slate-500 py-4">No advisory recommendations registered.</p>
                  ) : (
                    <div className="space-y-2.5">
                      {selectedIncidentDetail.recommendations.map((rec, idx) => (
                        <div key={idx} className="p-3 rounded-xl border border-slate-800 bg-slate-950/60 space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-semibold text-slate-200">{rec.title}</span>
                            <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-indigo-950/60 border border-indigo-500/40 text-indigo-300">
                              {rec.action_type}
                            </span>
                          </div>
                          <div className="text-xs text-slate-400">{rec.rationale}</div>
                          <div className="text-[11px] text-slate-500">
                            Executed by Human: {rec.is_executed ? "Yes" : "Pending Human Action"}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: Safety Intelligence */}
      {activeTab === "safety" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Safety Cases */}
            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-emerald-400" />
                  Structured Safety Cases
                </h3>
                <span className="text-[10px] text-slate-500 font-mono">Argument ≠ Guarantee</span>
              </div>
              <p className="text-xs text-slate-400">
                Safety cases provide evidence-backed arguments bounded by explicit assumptions, counterevidence, and operational limitations.
              </p>
              {selectedIncidentDetail?.safety_case?.safety_cases?.length === 0 ? (
                <div className="p-4 rounded-xl border border-slate-800 bg-slate-950/40 text-xs text-slate-500">
                  No active safety cases registered for this context.
                </div>
              ) : (
                <div className="space-y-3">
                  {(selectedIncidentDetail?.safety_case?.safety_cases || []).map((sc, idx) => (
                    <div key={idx} className="p-3.5 rounded-xl border border-slate-800 bg-slate-950/60 space-y-2 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-emerald-300">{sc.claim}</span>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-emerald-950/60 border border-emerald-500/40 text-emerald-300">
                          {sc.status}
                        </span>
                      </div>
                      <p className="text-slate-400">{sc.argument}</p>
                      {sc.limitations?.length > 0 && (
                        <div className="text-[11px] text-amber-400/80">
                          Limitations: {sc.limitations.join(", ")}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Near Misses */}
            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <FileWarning className="h-4 w-4 text-cyan-400" />
                  Near Miss Intelligence
                </h3>
                <span className="text-[10px] text-slate-500 font-mono">Near Miss ≠ Realized Harm</span>
              </div>
              <p className="text-xs text-slate-400">
                Identifies scenarios where potential harm was caught and averted by validation, guardrails, or human intervention.
              </p>
              {selectedIncidentDetail?.safety_case?.near_misses?.length === 0 ? (
                <div className="p-4 rounded-xl border border-slate-800 bg-slate-950/40 text-xs text-slate-500">
                  No near miss events recorded.
                </div>
              ) : (
                <div className="space-y-3">
                  {(selectedIncidentDetail?.safety_case?.near_misses || []).map((nm, idx) => (
                    <div key={idx} className="p-3.5 rounded-xl border border-slate-800 bg-slate-950/60 space-y-1.5 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-cyan-300">{nm.title}</span>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-cyan-950/60 border border-cyan-500/40 text-cyan-300">
                          {nm.state}
                        </span>
                      </div>
                      <p className="text-slate-400">{nm.description}</p>
                      {nm.preventive_factor && (
                        <div className="text-[11px] text-emerald-400/90 font-medium">
                          Preventive Factor: {nm.preventive_factor}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
