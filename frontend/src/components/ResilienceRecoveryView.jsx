import React, { useState } from "react";
import {
  ShieldAlert,
  RotateCcw,
  Server,
  Database,
  Activity,
  AlertTriangle,
  FileText,
  CheckCircle2,
  XCircle,
  HelpCircle,
  Layers,
  ArrowRightLeft,
  Clock,
  Zap,
  Lock,
  GitBranch,
  RefreshCw,
  Search,
} from "lucide-react";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";

export default function ResilienceRecoveryView() {
  const [activeTab, setActiveTab] = useState("overview");
  const [searchQuery, setSearchQuery] = useState("");

  const mockProfiles = [
    {
      resilience_id: "RES-8829F01A",
      model_id: "M-XGB-CLASSIFIER-V2",
      fleet_id: "FL-FINANCE-PROD",
      title: "Production Credit Scoring Model Resilience",
      readiness_state: "READY_WITH_CONDITIONS",
      overall_resilience_state: "PARTIALLY_SUPPORTED",
      updated_at: "2026-10-08T14:00:00Z",
      scenarios_count: 4,
      capabilities_count: 5,
      tests_count: 6,
      gaps_count: 2,
    },
    {
      resilience_id: "RES-4411C90B",
      model_id: "M-NER-LEGAL-LLM-V1",
      fleet_id: "FL-LEGAL-PROD",
      title: "Legal Document Extraction Model Recovery",
      readiness_state: "INSUFFICIENT_EVIDENCE",
      overall_resilience_state: "UNKNOWN",
      updated_at: "2026-10-08T12:30:00Z",
      scenarios_count: 3,
      capabilities_count: 2,
      tests_count: 1,
      gaps_count: 4,
    },
  ];

  const dimensions = [
    { name: "Failure Scenario Coverage", state: "PARTIALLY_SUPPORTED", badge: "yellow" },
    { name: "Recovery Capabilities", state: "SUPPORTED", badge: "emerald" },
    { name: "Recovery Procedures & Runbooks", state: "SUPPORTED", badge: "emerald" },
    { name: "Backup & Restoration Testing", state: "SUPPORTED", badge: "emerald" },
    { name: "Failover & Redundancy", state: "PARTIALLY_SUPPORTED", badge: "yellow" },
    { name: "Dependency Resilience & SPOFs", state: "PARTIALLY_SUPPORTED", badge: "yellow" },
    { name: "Empirical Recovery Testing", state: "SUPPORTED", badge: "emerald" },
    { name: "Recovery Objectives (RTO/RPO)", state: "SUPPORTED", badge: "emerald" },
    { name: "Continuity Capabilities", state: "SUPPORTED", badge: "emerald" },
    { name: "Human Recovery Readiness", state: "SUPPORTED", badge: "emerald" },
    { name: "Security Recovery & Encryption", state: "SUPPORTED", badge: "emerald" },
    { name: "Data Restoration Integrity", state: "SUPPORTED", badge: "emerald" },
    { name: "Model Version Rollback", state: "SUPPORTED", badge: "emerald" },
    { name: "Evidence Coverage & Verification", state: "SUPPORTED", badge: "emerald" },
    { name: "Historical Recovery Performance", state: "SUPPORTED", badge: "emerald" },
  ];

  const recoveryObjectives = [
    { metric: "RTO (Recovery Time Objective)", target: "1800s (30m)", observed: "1420s (23.6m)", status: "SUPPORTED" },
    { metric: "RPO (Recovery Point Objective)", target: "3600s (60m)", observed: "900s (15m)", status: "SUPPORTED" },
    { metric: "MTTR (Mean Time To Recovery)", target: "2400s (40m)", observed: "1850s (30.8m)", status: "SUPPORTED" },
    { metric: "MTBF (Mean Time Between Failures)", target: "2592000s (30d)", observed: "UNKNOWN", status: "UNKNOWN" },
  ];

  const backupRestores = [
    { scope: "Model Artifacts & Checkpoints", exists: true, integrity: true, tested: true, status: "SUPPORTED" },
    { scope: "Feature Store Preprocessing State", exists: true, integrity: true, tested: false, status: "PARTIALLY_SUPPORTED" },
    { scope: "Inference Cache & Warmup State", exists: false, integrity: false, tested: false, status: "NOT_SUPPORTED" },
  ];

  const failovers = [
    { source: "us-east-1 (Primary Inference Pod)", target: "us-west-2 (Secondary Pod)", auto: true, tested: true, time: "45s", status: "SUPPORTED" },
    { source: "GPU Triton Cluster", target: "CPU Fallback Instance", auto: false, tested: true, time: "120s", status: "PARTIALLY_SUPPORTED" },
  ];

  const gaps = [
    { title: "Inference Cache Reconstruction Untested", severity: "MEDIUM", category: "RESTORE_NOT_TESTED" },
    { title: "Single Point of Failure: Auth Token Proxy", severity: "HIGH", category: "DEPENDENCY_SINGLE_POINT" },
  ];

  return (
    <div className="space-y-6 text-slate-100">
      <PageHeader
        category="Resilience, Crisis & Operations"
        title="AI Resilience, Recovery & Continuity"
        subtitle="Evidence-First AI Disaster Recovery, Dependency Resilience & Continuity Intelligence."
        badge={<Badge variant="success" size="sm">Phase 38 Active</Badge>}
        actions={
          <Badge variant="neutral" size="sm">Immutable Audit Trail</Badge>
        }
      />

      {/* Navigation Tabs */}
      <div className="flex gap-2 border-b border-slate-800 pb-2 overflow-x-auto text-sm">
        {[
          { id: "overview", label: "Resilience Overview" },
          { id: "dimensions", label: "15-Dimension Matrix" },
          { id: "objectives", label: "Recovery Objectives (RTO/RPO)" },
          { id: "backups", label: "Backup & Restore" },
          { id: "failovers", label: "Failovers & Redundancy" },
          { id: "gaps", label: "Resilience Gaps & Findings" },
        ].map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`px-4 py-2 rounded-lg font-medium transition-all ${
              activeTab === tab.id
                ? "bg-cyan-600 text-white shadow-lg shadow-cyan-600/20"
                : "text-slate-400 hover:text-white hover:bg-slate-900"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Overview Tab */}
      {activeTab === "overview" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Tracked Profiles</span>
              <p className="text-3xl font-bold text-white mt-1">2</p>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Tested Scenarios</span>
              <p className="text-3xl font-bold text-cyan-400 mt-1">7</p>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Active Gaps</span>
              <p className="text-3xl font-bold text-amber-400 mt-1">6</p>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Autonomous Remediations</span>
              <p className="text-3xl font-bold text-slate-400 mt-1">0 (Prohibited)</p>
            </div>
          </div>

          <div className="space-y-4">
            <h2 className="text-lg font-semibold text-white">Registered Resilience Profiles</h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {mockProfiles.map((p) => (
                <div key={p.resilience_id} className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
                  <div className="flex justify-between items-start">
                    <div>
                      <span className="text-xs font-mono text-cyan-400">{p.resilience_id}</span>
                      <h3 className="text-base font-bold text-white mt-0.5">{p.title}</h3>
                      <p className="text-xs text-slate-400">{p.model_id} · {p.fleet_id}</p>
                    </div>
                    <span className="px-2.5 py-1 rounded text-xs font-medium bg-amber-500/10 text-amber-300 border border-amber-500/20">
                      {p.readiness_state}
                    </span>
                  </div>
                  <div className="grid grid-cols-4 gap-2 pt-2 border-t border-slate-800/80 text-xs">
                    <div>
                      <span className="text-slate-500">Scenarios</span>
                      <p className="font-semibold text-slate-300">{p.scenarios_count}</p>
                    </div>
                    <div>
                      <span className="text-slate-500">Capabilities</span>
                      <p className="font-semibold text-slate-300">{p.capabilities_count}</p>
                    </div>
                    <div>
                      <span className="text-slate-500">Tests</span>
                      <p className="font-semibold text-slate-300">{p.tests_count}</p>
                    </div>
                    <div>
                      <span className="text-slate-500">Gaps</span>
                      <p className="font-semibold text-slate-300">{p.gaps_count}</p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* 15 Dimensions Tab */}
      {activeTab === "dimensions" && (
        <div className="space-y-4">
          <div className="p-4 rounded-xl bg-slate-900/40 border border-slate-800 text-xs text-slate-400">
            Evaluation is conducted independently across 15 distinct dimensions without reduction to an opaque composite score.
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {dimensions.map((dim, idx) => (
              <div key={idx} className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 flex justify-between items-center">
                <span className="text-sm font-medium text-slate-200">{dim.name}</span>
                <span className={`px-2.5 py-1 rounded text-xs font-semibold ${
                  dim.badge === "emerald"
                    ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                    : "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                }`}>
                  {dim.state}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Objectives Tab */}
      {activeTab === "objectives" && (
        <div className="space-y-4">
          <h2 className="text-lg font-semibold text-white">Target vs Observed Recovery Objectives</h2>
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-sm text-left text-slate-300">
              <thead className="bg-slate-900 text-xs uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-6 py-3 font-semibold">Objective Metric</th>
                  <th className="px-6 py-3 font-semibold">Target Value</th>
                  <th className="px-6 py-3 font-semibold">Observed Value</th>
                  <th className="px-6 py-3 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {recoveryObjectives.map((obj, idx) => (
                  <tr key={idx} className="hover:bg-slate-900/50">
                    <td className="px-6 py-4 font-medium text-white">{obj.metric}</td>
                    <td className="px-6 py-4 text-slate-300">{obj.target}</td>
                    <td className="px-6 py-4 text-cyan-400 font-mono">{obj.observed}</td>
                    <td className="px-6 py-4">
                      <span className={`px-2.5 py-1 rounded text-xs font-semibold ${
                        obj.status === "SUPPORTED"
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                          : "bg-slate-800 text-slate-400 border border-slate-700"
                      }`}>
                        {obj.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Backup & Restore Tab */}
      {activeTab === "backups" && (
        <div className="space-y-4">
          <h2 className="text-lg font-semibold text-white">Backup Integrity & Restoration Testing</h2>
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-sm text-left text-slate-300">
              <thead className="bg-slate-900 text-xs uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-6 py-3 font-semibold">Backup Scope</th>
                  <th className="px-6 py-3 font-semibold">Exists</th>
                  <th className="px-6 py-3 font-semibold">Integrity Verified</th>
                  <th className="px-6 py-3 font-semibold">Restoration Tested</th>
                  <th className="px-6 py-3 font-semibold">Assessment</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {backupRestores.map((bak, idx) => (
                  <tr key={idx} className="hover:bg-slate-900/50">
                    <td className="px-6 py-4 font-medium text-white">{bak.scope}</td>
                    <td className="px-6 py-4">{bak.exists ? <CheckCircle2 className="w-4 h-4 text-emerald-400" /> : <XCircle className="w-4 h-4 text-rose-400" />}</td>
                    <td className="px-6 py-4">{bak.integrity ? <CheckCircle2 className="w-4 h-4 text-emerald-400" /> : <XCircle className="w-4 h-4 text-rose-400" />}</td>
                    <td className="px-6 py-4">{bak.tested ? <CheckCircle2 className="w-4 h-4 text-emerald-400" /> : <XCircle className="w-4 h-4 text-rose-400" />}</td>
                    <td className="px-6 py-4">
                      <span className={`px-2.5 py-1 rounded text-xs font-semibold ${
                        bak.status === "SUPPORTED"
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                          : bak.status === "PARTIALLY_SUPPORTED"
                          ? "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                          : "bg-rose-500/10 text-rose-400 border border-rose-500/20"
                      }`}>
                        {bak.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Failovers Tab */}
      {activeTab === "failovers" && (
        <div className="space-y-4">
          <h2 className="text-lg font-semibold text-white">Failover & Redundancy Capabilities</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {failovers.map((f, idx) => (
              <div key={idx} className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-3">
                <div className="flex justify-between items-start">
                  <div>
                    <h3 className="text-sm font-semibold text-white">{f.source} → {f.target}</h3>
                    <p className="text-xs text-slate-400 mt-1">Observed Switchover: <span className="text-cyan-400 font-mono">{f.time}</span></p>
                  </div>
                  <span className="px-2 py-0.5 rounded text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                    {f.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Gaps Tab */}
      {activeTab === "gaps" && (
        <div className="space-y-4">
          <h2 className="text-lg font-semibold text-white">Identified Resilience Gaps (Advisory)</h2>
          <div className="space-y-3">
            {gaps.map((g, idx) => (
              <div key={idx} className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 flex justify-between items-center">
                <div>
                  <h3 className="text-sm font-semibold text-white">{g.title}</h3>
                  <p className="text-xs text-slate-400 mt-0.5">Category: {g.category}</p>
                </div>
                <span className="px-2.5 py-1 rounded text-xs font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20">
                  {g.severity}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
