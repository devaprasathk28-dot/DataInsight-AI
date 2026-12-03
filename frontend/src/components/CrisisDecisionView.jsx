import React, { useState } from "react";
import {
  AlertOctagon,
  Flame,
  ShieldCheck,
  Radio,
  FileCheck2,
  Users,
  Building2,
  GitPullRequest,
  Scale,
  Lock,
  Clock,
  CheckCircle2,
  XCircle,
  HelpCircle,
  AlertTriangle,
  History,
  Camera,
  Layers,
  ArrowRightLeft,
  FileText,
  Search,
  Eye,
  ShieldAlert,
} from "lucide-react";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";

export default function CrisisDecisionView() {
  const [activeTab, setActiveTab] = useState("overview");
  const [selectedCrisisId, setSelectedCrisisId] = useState("CRS-90412-A1");

  const mockCrises = [
    {
      crisis_id: "CRS-90412-A1",
      title: "EU Region Multi-Model Hallucination & PII Leakage Signal",
      crisis_type: "SAFETY_CRISIS",
      state: "UNDER_ASSESSMENT",
      updated_at: "2026-10-08T18:30:00Z",
      signals_count: 3,
      options_count: 4,
      decisions_count: 1,
      affected_assets_count: 2,
      affected_parties_count: 1,
      impacts_count: 3,
    },
    {
      crisis_id: "CRS-31088-B4",
      title: "Feature Store Upstream Kafka Latency Spike & Degraded Inference",
      crisis_type: "SERVICE_CRISIS",
      state: "ACTIVE",
      updated_at: "2026-10-08T19:15:00Z",
      signals_count: 5,
      options_count: 3,
      decisions_count: 2,
      affected_assets_count: 3,
      affected_parties_count: 0,
      impacts_count: 2,
    },
  ];

  const postureDimensions = [
    { name: "Incident Activity", state: "SUPPORTED", badge: "emerald", detail: "P37 correlated incidents linked" },
    { name: "Service Impact", state: "PARTIALLY_SUPPORTED", badge: "yellow", detail: "Telemetry shows latency surge" },
    { name: "Data Impact", state: "PARTIALLY_SUPPORTED", badge: "yellow", detail: "Feature drift flagged" },
    { name: "Model Impact", state: "SUPPORTED", badge: "emerald", detail: "Evaluation degradation confirmed" },
    { name: "Safety Impact", state: "SUPPORTED", badge: "emerald", detail: "Harm observation documented" },
    { name: "Security Impact", state: "INSUFFICIENT_EVIDENCE", badge: "slate", detail: "No breach evidence observed" },
    { name: "Privacy Impact", state: "SUPPORTED", badge: "emerald", detail: "PII masking bypass flagged" },
    { name: "Dependency Impact", state: "PARTIALLY_SUPPORTED", badge: "yellow", detail: "Upstream token service degraded" },
    { name: "Operational Impact", state: "SUPPORTED", badge: "emerald", detail: "Operator load elevated" },
    { name: "Business Continuity Impact", state: "PARTIALLY_SUPPORTED", badge: "yellow", detail: "SLA breach risk active" },
    { name: "Affected Party Evidence", state: "SUPPORTED", badge: "emerald", detail: "1 party group corroborated" },
    { name: "Recovery Capability", state: "SUPPORTED", badge: "emerald", detail: "P38 verified rollback capability" },
    { name: "Recovery Evidence", state: "PARTIALLY_SUPPORTED", badge: "yellow", detail: "Rollback tested in staging" },
    { name: "Governance Constraints", state: "SUPPORTED", badge: "emerald", detail: "DPO approval required before rollback" },
    { name: "Decision Urgency", state: "SUPPORTED", badge: "emerald", detail: "High - regulatory notification clock" },
    { name: "Evidence Completeness", state: "PARTIALLY_SUPPORTED", badge: "yellow", detail: "Awaiting customer log corroboration" },
  ];

  const candidateOptions = [
    {
      option_id: "OPT-101",
      type: "LIMIT_SERVICE",
      title: "Rate Limit Inference API & Degrade Output Length",
      reversibility: "HIGH",
      human_authority: "SERVICE_OWNER",
      benefit: "Mitigates immediate leakage risk without full outage",
      risk: "Customer latency and truncated responses",
    },
    {
      option_id: "OPT-102",
      type: "ROLLBACK",
      title: "Rollback to Model Checkpoint v2.1.0",
      reversibility: "MODERATE",
      human_authority: "MODEL_OWNER",
      benefit: "Eliminates hallucination regression introduced in v2.2.0",
      risk: "Reintroduces older feature latency profile",
    },
    {
      option_id: "OPT-103",
      type: "CONTINUE_WITH_MONITORING",
      title: "Continue with Enhanced Real-Time Redaction Monitoring",
      reversibility: "HIGH",
      human_authority: "SECURITY_OWNER",
      benefit: "Zero user interruption",
      risk: "May allow undetected edge-case leakage to persist",
    },
  ];

  const tradeoffs = [
    {
      tradeoff_id: "TRD-01",
      type: "AVAILABILITY_VS_SAFETY",
      option_a: "Full Service Availability",
      option_b: "Safety Hard-Interlock",
      status: "ACTIVE_UNRESOLVED",
      rationale: "Balancing enterprise contract uptime against EU AI Act strict safety requirements.",
    },
    {
      tradeoff_id: "TRD-02",
      type: "RECOVERY_SPEED_VS_VALIDATION",
      option_a: "Instant Rollback without Dry-Run",
      option_b: "Staged Canary Validation (45 min)",
      status: "ACTIVE_UNRESOLVED",
      rationale: "Fast rollback risks cache corruption; canary validation prolongs exposure.",
    },
  ];

  const decisions = [
    {
      decision_id: "DEC-8801",
      option_id: "OPT-101",
      state: "APPROVED",
      authority: "INCIDENT_COMMANDER (Dr. Elena Rostova)",
      authority_state: "CONFIRMED",
      rationale: "Rate limiting deployed immediately while DPO reviews rollback authorization.",
      conditions: "Monitor customer ticket volume for 60 minutes; escalate if queue exceeds 500.",
      recorded_at: "2026-10-08T18:45:00Z",
    },
  ];

  const actionExecutions = [
    {
      execution_id: "EXE-4401",
      action: "Rate Limit Inference API via API Gateway Rule #84",
      executor: "Infrastructure Operations (Human Operator)",
      state: "COMPLETED",
      observed_result: "Throughput capped at 250 req/s; zero 500 errors observed.",
      recorded_at: "2026-10-08T18:50:00Z",
      note: "P39 records human execution evidence; does NOT execute autonomous actions.",
    },
  ];

  const timelineEvents = [
    { time: "18:00:00Z", type: "SIGNAL", desc: "Automated safety monitor flagged repetitive PII pattern in model outputs." },
    { time: "18:15:00Z", type: "ASSESSMENT", desc: "Evidence-backed assessment initialized. 3 supporting telemetry records attached." },
    { time: "18:25:00Z", type: "DECISION_OPTION_CREATED", desc: "3 continuity and mitigation candidate options formulated." },
    { time: "18:45:00Z", type: "DECISION_MADE", desc: "Human Incident Commander Elena Rostova approved Option OPT-101." },
    { time: "18:50:00Z", type: "ACTION_COMPLETED", desc: "Human DevOps team completed API Gateway rate-limiting rule execution." },
  ];

  const getBadgeClass = (badge) => {
    switch (badge) {
      case "emerald":
        return "bg-emerald-950/80 text-emerald-300 border border-emerald-800/60";
      case "yellow":
        return "bg-amber-950/80 text-amber-300 border border-amber-800/60";
      case "red":
        return "bg-rose-950/80 text-rose-300 border border-rose-800/60";
      default:
        return "bg-slate-800 text-slate-300 border border-slate-700";
    }
  };

  return (
    <div className="space-y-6 text-slate-100">
      <PageHeader
        category="Resilience, Crisis & Operations"
        title="AI Crisis, Continuity & Decision Intelligence"
        subtitle="Evidence-First Crisis Posture • Multi-Dimensional Continuity Options • Human Authority & Traceable Decisions"
        badge={<Badge variant="error" size="sm">Phase 39 Active</Badge>}
        actions={
          <Badge variant="warning" size="sm">
            Autonomous Response: STRICTLY FORBIDDEN
          </Badge>
        }
      />

      {/* Navigation Tabs */}
      <div className="flex flex-wrap gap-2 border-b border-slate-800/80 pb-2">
        {[
          { id: "overview", label: "Crisis Overview", icon: Radio },
          { id: "posture", label: "16D Posture", icon: Layers },
          { id: "context_scope", label: "Context & Scope", icon: Building2 },
          { id: "affected", label: "Affected Assets & Parties", icon: Users },
          { id: "options", label: "Options & Trade-offs", icon: Scale },
          { id: "decisions", label: "Human Decisions & Execution", icon: ShieldCheck },
          { id: "timeline", label: "Immutable Timeline", icon: History },
          { id: "snapshots", label: "Cryptographic Snapshot", icon: Camera },
        ].map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium transition-all ${
                isActive
                  ? "bg-rose-950 text-rose-200 border border-rose-700/80 shadow-sm"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-900 border border-transparent"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Main Tab Content */}
      {activeTab === "overview" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {mockCrises.map((c) => (
              <div
                key={c.crisis_id}
                onClick={() => setSelectedCrisisId(c.crisis_id)}
                className={`p-5 rounded-xl border transition-all cursor-pointer ${
                  selectedCrisisId === c.crisis_id
                    ? "bg-slate-900/90 border-rose-600/70 shadow-lg shadow-rose-950/20"
                    : "bg-slate-900/40 border-slate-800/80 hover:border-slate-700"
                }`}
              >
                <div className="flex justify-between items-start mb-3">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs text-rose-400 font-semibold">{c.crisis_id}</span>
                    <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                      {c.crisis_type}
                    </span>
                  </div>
                  <span className="text-xs px-2 py-0.5 rounded-full bg-amber-950/80 text-amber-300 border border-amber-800/60 font-mono">
                    {c.state}
                  </span>
                </div>
                <h3 className="text-sm font-semibold text-white mb-3">{c.title}</h3>
                <div className="grid grid-cols-3 gap-2 text-xs text-slate-400 font-mono">
                  <div className="bg-slate-950/60 p-2 rounded border border-slate-800">
                    <span className="text-slate-500 block text-[10px]">SIGNALS</span>
                    <span className="text-white font-bold">{c.signals_count}</span>
                  </div>
                  <div className="bg-slate-950/60 p-2 rounded border border-slate-800">
                    <span className="text-slate-500 block text-[10px]">OPTIONS</span>
                    <span className="text-white font-bold">{c.options_count}</span>
                  </div>
                  <div className="bg-slate-950/60 p-2 rounded border border-slate-800">
                    <span className="text-slate-500 block text-[10px]">DECISIONS</span>
                    <span className="text-white font-bold">{c.decisions_count}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="p-5 rounded-xl bg-slate-900/40 border border-slate-800/80 space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-amber-400" />
              Locked Epistemic Boundaries & Governance Invariants
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs text-slate-400">
              <div className="p-3 bg-slate-950/50 rounded border border-slate-800">
                <span className="text-rose-400 font-semibold">Crisis Signal ≠ Confirmed Crisis:</span> A signal triggers triage and posture evaluation; it never automatically escalates without human assessment.
              </div>
              <div className="p-3 bg-slate-950/50 rounded border border-slate-800">
                <span className="text-rose-400 font-semibold">Option ≠ Executed Action:</span> Candidate continuity pathways remain evaluated advisory recommendations until human authority signs off.
              </div>
              <div className="p-3 bg-slate-950/50 rounded border border-slate-800">
                <span className="text-rose-400 font-semibold">Decision ≠ Approval:</span> Formulating or proposing a decision does not imply authorization; authority roles are validated independently.
              </div>
              <div className="p-3 bg-slate-950/50 rounded border border-slate-800">
                <span className="text-rose-400 font-semibold">Affected Asset ≠ Affected Party:</span> Compromised infrastructure does not prove customer harm without explicit corroborating evidence.
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 16D Posture Tab */}
      {activeTab === "posture" && (
        <div className="space-y-4">
          <div className="flex justify-between items-center">
            <h3 className="text-sm font-semibold text-white">16-Dimensional Independent Crisis Posture</h3>
            <span className="text-xs text-slate-400 font-mono">Zero Composite Score • Independent Multi-Domain Evaluation</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
            {postureDimensions.map((dim, idx) => (
              <div key={idx} className="p-4 rounded-xl bg-slate-900/50 border border-slate-800 space-y-2">
                <div className="flex justify-between items-start gap-2">
                  <span className="text-xs font-semibold text-slate-200">{dim.name}</span>
                  <span className={`text-[10px] px-2 py-0.5 rounded font-mono ${getBadgeClass(dim.badge)}`}>
                    {dim.state}
                  </span>
                </div>
                <p className="text-[11px] text-slate-400">{dim.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Context & Scope Tab */}
      {activeTab === "context_scope" && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
              <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">Operational Context</h4>
              <div className="space-y-2 text-xs font-mono text-slate-300">
                <div className="flex justify-between py-1 border-b border-slate-800/60">
                  <span className="text-slate-500">Environment</span>
                  <span>Production (EU-West-1)</span>
                </div>
                <div className="flex justify-between py-1 border-b border-slate-800/60">
                  <span className="text-slate-500">Criticality</span>
                  <span className="text-rose-400 font-bold">MISSION_CRITICAL</span>
                </div>
                <div className="flex justify-between py-1 border-b border-slate-800/60">
                  <span className="text-slate-500">Business Unit</span>
                  <span>Credit Risk & Automated Underwriting</span>
                </div>
              </div>
            </div>
            <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
              <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">Scope Evaluation</h4>
              <div className="space-y-2 text-xs font-mono text-slate-300">
                <div className="flex justify-between py-1 border-b border-slate-800/60">
                  <span className="text-slate-500">Scope Type</span>
                  <span>MODEL & API_GATEWAY</span>
                </div>
                <div className="flex justify-between py-1 border-b border-slate-800/60">
                  <span className="text-slate-500">Scope State</span>
                  <span className="text-emerald-400">CONFIRMED</span>
                </div>
                <div className="flex justify-between py-1 border-b border-slate-800/60">
                  <span className="text-slate-500">Geographic Isolation</span>
                  <span>EU Region Cluster A</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Affected Assets & Parties Tab */}
      {activeTab === "affected" && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <Building2 className="w-4 h-4 text-sky-400" />
              Affected Assets (Evidence-Backed)
            </h4>
            <div className="space-y-2">
              <div className="p-3 bg-slate-950/60 rounded border border-slate-800 text-xs">
                <div className="flex justify-between font-mono mb-1">
                  <span className="text-white font-semibold">M-LLM-UNDERWRITE-V2</span>
                  <span className="text-emerald-400">OBSERVED</span>
                </div>
                <p className="text-slate-400 text-[11px]">Type: MODEL • Output hallucination rate increased to 4.2%</p>
              </div>
              <div className="p-3 bg-slate-950/60 rounded border border-slate-800 text-xs">
                <div className="flex justify-between font-mono mb-1">
                  <span className="text-white font-semibold">GW-EU-INGRESS-01</span>
                  <span className="text-amber-400">CORROBORATED</span>
                </div>
                <p className="text-slate-400 text-[11px]">Type: API • Gateway telemetry corroborates latency surge</p>
              </div>
            </div>
          </div>

          <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <Users className="w-4 h-4 text-emerald-400" />
              Affected Parties (Strictly Non-Inferred)
            </h4>
            <div className="space-y-2">
              <div className="p-3 bg-slate-950/60 rounded border border-slate-800 text-xs">
                <div className="flex justify-between font-mono mb-1">
                  <span className="text-white font-semibold">EU Enterprise Pilot Customers</span>
                  <span className="text-amber-400">CORROBORATED</span>
                </div>
                <p className="text-slate-400 text-[11px]">Category: CUSTOMER • 4 incident tickets logged regarding unexpected prompts</p>
              </div>
              <div className="p-3 bg-slate-950/30 rounded border border-slate-800/40 text-xs text-slate-500 italic">
                No inferred general public or employee impact without explicit evidence records.
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Options & Trade-offs Tab */}
      {activeTab === "options" && (
        <div className="space-y-6">
          <div className="space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">Candidate Continuity Options</h4>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {candidateOptions.map((opt) => (
                <div key={opt.option_id} className="p-4 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
                  <div className="flex justify-between items-start">
                    <span className="font-mono text-xs text-rose-400 font-bold">{opt.option_id}</span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                      {opt.type}
                    </span>
                  </div>
                  <h5 className="text-xs font-semibold text-white">{opt.title}</h5>
                  <div className="space-y-1.5 text-[11px] text-slate-400">
                    <div><span className="text-slate-500">Benefit:</span> {opt.benefit}</div>
                    <div><span className="text-slate-500">Risk:</span> {opt.risk}</div>
                    <div><span className="text-slate-500">Reversibility:</span> <span className="font-mono text-white">{opt.reversibility}</span></div>
                    <div><span className="text-slate-500">Required Authority:</span> <span className="font-mono text-amber-300">{opt.human_authority}</span></div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <Scale className="w-4 h-4 text-purple-400" />
              Explicit Unresolved Trade-offs
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {tradeoffs.map((trd) => (
                <div key={trd.tradeoff_id} className="p-3 bg-slate-950/60 rounded border border-slate-800 text-xs space-y-1.5">
                  <div className="flex justify-between font-mono">
                    <span className="text-purple-300 font-semibold">{trd.type}</span>
                    <span className="text-amber-400 font-mono text-[10px]">{trd.status}</span>
                  </div>
                  <div className="text-[11px] text-slate-300">
                    <span className="text-slate-500">Balance:</span> {trd.option_a} <span className="text-purple-400">vs</span> {trd.option_b}
                  </div>
                  <p className="text-slate-400 text-[11px]">{trd.rationale}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Decisions & Execution Tab */}
      {activeTab === "decisions" && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              Human Decision Records
            </h4>
            <div className="space-y-3">
              {decisions.map((dec) => (
                <div key={dec.decision_id} className="p-4 bg-slate-950/70 rounded-xl border border-slate-800 text-xs space-y-2">
                  <div className="flex justify-between font-mono">
                    <span className="text-white font-bold">{dec.decision_id} ({dec.option_id})</span>
                    <span className="text-emerald-400 font-semibold">{dec.state}</span>
                  </div>
                  <div className="text-[11px] text-slate-300">
                    <span className="text-slate-500">Authority:</span> {dec.authority} [{dec.authority_state}]
                  </div>
                  <div className="text-[11px] text-slate-400">
                    <span className="text-slate-500">Rationale:</span> {dec.rationale}
                  </div>
                  <div className="text-[11px] text-amber-300 bg-amber-950/40 p-2 rounded border border-amber-900/40">
                    <span className="font-semibold">Conditions:</span> {dec.conditions}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <FileCheck2 className="w-4 h-4 text-sky-400" />
              Human Action Execution Evidence
            </h4>
            <div className="space-y-3">
              {actionExecutions.map((exe) => (
                <div key={exe.execution_id} className="p-4 bg-slate-950/70 rounded-xl border border-slate-800 text-xs space-y-2">
                  <div className="flex justify-between font-mono">
                    <span className="text-white font-bold">{exe.execution_id}</span>
                    <span className="text-emerald-400 font-semibold">{exe.state}</span>
                  </div>
                  <div className="text-[11px] text-slate-300 font-semibold">{exe.action}</div>
                  <div className="text-[11px] text-slate-400">
                    <span className="text-slate-500">Executor:</span> {exe.executor}
                  </div>
                  <div className="text-[11px] text-slate-400">
                    <span className="text-slate-500">Observed Result:</span> {exe.observed_result}
                  </div>
                  <div className="text-[10px] text-slate-500 italic border-t border-slate-800/80 pt-1.5">
                    {exe.note}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Timeline Tab */}
      {activeTab === "timeline" && (
        <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-4">
          <div className="flex justify-between items-center">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <History className="w-4 h-4 text-rose-400" />
              Append-Only Immutable Crisis Timeline
            </h4>
            <span className="text-xs text-slate-500 font-mono">SHA-256 Event Lineage</span>
          </div>
          <div className="space-y-3 relative before:absolute before:left-3 before:top-2 before:bottom-2 before:w-0.5 before:bg-slate-800">
            {timelineEvents.map((evt, idx) => (
              <div key={idx} className="flex items-start gap-4 pl-8 relative">
                <div className="absolute left-1.5 top-1.5 w-3 h-3 rounded-full bg-rose-500/80 border-2 border-slate-950" />
                <div className="p-3 bg-slate-950/70 rounded-lg border border-slate-800/80 flex-1 text-xs">
                  <div className="flex justify-between items-center font-mono mb-1">
                    <span className="text-rose-400 font-semibold">{evt.type}</span>
                    <span className="text-slate-500">{evt.time}</span>
                  </div>
                  <p className="text-slate-300 text-[11px]">{evt.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cryptographic Snapshot Tab */}
      {activeTab === "snapshots" && (
        <div className="p-5 rounded-xl bg-slate-900/50 border border-slate-800 space-y-4">
          <div className="flex justify-between items-center">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <Camera className="w-4 h-4 text-emerald-400" />
              Deterministic Cryptographic Snapshot
            </h4>
            <span className="text-xs text-emerald-400 font-mono">REPRODUCIBLE HASH VERIFIED</span>
          </div>
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 font-mono text-xs space-y-2">
            <div className="text-slate-400">
              <span className="text-slate-600">SNAPSHOT_ID :</span> SNP-CRS-90412-A1-V1
            </div>
            <div className="text-slate-400">
              <span className="text-slate-600">CONTENT_HASH:</span> e78a3c89b09f14d89a712f84b6ce17215902fa9bc4671e285091b643a05928ea
            </div>
            <div className="text-slate-400">
              <span className="text-slate-600">PROVENANCE  :</span> P31 Operational → P34 Fleet → P35 Governance → P36 Risk → P37 Incident → P38 Resilience → P39 Decision Intelligence
            </div>
            <div className="text-slate-400">
              <span className="text-slate-600">STATUS      :</span> IMMUTABLE_SEALED (26 Canonical Records Included)
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
