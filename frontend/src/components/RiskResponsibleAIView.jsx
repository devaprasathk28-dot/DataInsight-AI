import React, { useEffect, useState } from "react";
import { AlertTriangle, ShieldCheck, Users, FileWarning, RefreshCw, ShieldAlert } from "lucide-react";
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";
import EmptyState from "./ui/EmptyState";

const dimensions = [
  "Fairness",
  "Transparency",
  "Explainability",
  "Privacy",
  "Human Oversight",
  "Robustness",
  "Safety",
  "Misuse",
];

const getStatusBadgeVariant = (status) => {
  switch (status) {
    case "CLOSED":
    case "AVOIDED":
      return "success";
    case "UNKNOWN":
    case "CONFLICTING":
      return "warning";
    case "CRITICAL":
    case "HIGH":
      return "error";
    default:
      return "neutral";
  }
};

export default function RiskResponsibleAIView() {
  const [risks, setRisks] = useState([]);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const r = await fetch("http://localhost:8000/api/risks");
      setRisks(r.ok ? await r.json() : []);
    } catch {
      setRisks([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const open = risks.filter((r) => !["CLOSED", "AVOIDED"].includes(r.status)).length;
  const unknown = risks.filter((r) => r.status === "UNKNOWN" || r.category === "UNKNOWN").length;

  return (
    <div className="space-y-6">
      <PageHeader
        category="Governance, Risk & Safety"
        title="Risk & Responsible AI Intelligence"
        subtitle="Evidence-first potential-risk intelligence. Does not make automated deployment, acceptance, legal, or discrimination decisions."
        badge={<Badge variant="purple" size="sm">Phase 32</Badge>}
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={load}
            isLoading={loading}
            icon={RefreshCw}
            ariaLabel="Refresh risk register"
          >
            Refresh
          </Button>
        }
      />

      {/* Summary KPI Metrics */}
      <div className="grid gap-4 sm:grid-cols-2 md:grid-cols-3 xl:grid-cols-6">
        {[
          ["Open Risks", open, AlertTriangle, "text-amber-400"],
          ["High-Impact Scenarios", "—", AlertTriangle, "text-rose-400"],
          ["Evidence Gaps", unknown, FileWarning, "text-amber-400"],
          ["Control Gaps", "—", ShieldCheck, "text-slate-400"],
          ["Conflicts", "—", FileWarning, "text-purple-400"],
          ["Reviews Required", "—", Users, "text-blue-400"],
        ].map(([label, value, Icon, colorClass]) => (
          <Panel key={label} className="p-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-400">{label}</span>
              <Icon className={`h-4 w-4 ${colorClass}`} aria-hidden="true" />
            </div>
            <p className="mt-3 text-2xl font-bold text-slate-100">{value}</p>
          </Panel>
        ))}
      </div>

      {/* Risk Register Table */}
      <Panel
        title="Risk Register"
        subtitle="Likelihood, impact, confidence, and evidence remain independent — there is no opaque AI risk score."
        icon={ShieldAlert}
      >
        {loading ? (
          <div className="py-8 text-center text-sm text-slate-400" role="status">
            Loading risk records…
          </div>
        ) : risks.length === 0 ? (
          <EmptyState
            icon={ShieldCheck}
            title="No Risk Records Found"
            description="No risk records yet. Unknown is preserved; an empty register does not mean no risk."
            actionLabel="Refresh Records"
            onAction={load}
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm" aria-label="Risk Register Table">
              <thead className="text-xs text-slate-400 border-b border-slate-800">
                <tr>
                  <th scope="col" className="pb-3 font-medium">Risk Name</th>
                  <th scope="col" className="pb-3 font-medium">Model ID</th>
                  <th scope="col" className="pb-3 font-medium">Category</th>
                  <th scope="col" className="pb-3 font-medium">Status</th>
                  <th scope="col" className="pb-3 font-medium">Evidence Audit</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {risks.map((r) => (
                  <tr key={r.risk_id} className="hover:bg-slate-800/30 transition-colors">
                    <td className="py-3 text-slate-200 font-medium">{r.name}</td>
                    <td className="py-3 text-slate-400 font-mono text-xs">{r.model_id || "Unspecified"}</td>
                    <td className="py-3 text-slate-400">{r.category}</td>
                    <td className="py-3">
                      <Badge variant={getStatusBadgeVariant(r.status)} size="xs">
                        {r.status}
                      </Badge>
                    </td>
                    <td className="py-3 text-xs text-slate-500">Review through canonical evidence endpoint</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Responsible AI Dimensions */}
      <Panel
        title="Responsible AI Dimensions"
        subtitle="Core ethical and governance dimensions tracked against formal policy requirements."
      >
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {dimensions.map((d) => (
            <div
              key={d}
              className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 transition-colors hover:border-slate-700"
            >
              <div className="flex items-center justify-between">
                <p className="text-sm font-semibold text-slate-200">{d}</p>
                <Badge variant="warning" size="xs">UNKNOWN</Badge>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                Pending evidence-backed multi-party review
              </p>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
