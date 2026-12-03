import React, { useState, useEffect } from 'react';
import {
  Layers,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Shield,
  FileText,
  Users,
  Cpu,
  GitCommit,
  Lock,
  RefreshCw,
  Search,
  Activity,
  ArrowRight,
  GitMerge,
  HelpCircle,
  Hash,
  Copy,
  Check
} from 'lucide-react';
import PageHeader from "./ui/PageHeader";
import Panel from "./ui/Panel";
import Button from "./ui/Button";
import Badge from "./ui/Badge";

export default function OperationsCommandCenter() {
  const [activeTab, setActiveTab] = useState('overview');
  const [operations, setOperations] = useState([]);
  const [selectedOpId, setSelectedOpId] = useState(null);
  const [opDetails, setOpDetails] = useState(null);
  const [statusRecord, setStatusRecord] = useState(null);
  const [tasks, setTasks] = useState([]);
  const [dependencies, setDependencies] = useState([]);
  const [executions, setExecutions] = useState([]);
  const [verifications, setVerifications] = useState([]);
  const [blockers, setBlockers] = useState([]);
  const [resources, setResources] = useState([]);
  const [handoffs, setHandoffs] = useState([]);
  const [timeline, setTimeline] = useState([]);
  const [snapshot, setSnapshot] = useState(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  // Mock demo operation generator if API empty
  useEffect(() => {
    fetchOperations();
  }, []);

  const fetchOperations = async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/operations');
      if (res.ok) {
        const data = await res.json();
        if (data && data.length > 0) {
          setOperations(data);
          setSelectedOpId(data[0].plan_id);
          fetchPlanDetails(data[0].plan_id);
          setLoading(false);
          return;
        }
      }
    } catch (e) {
      console.warn("API unavailable, using canonical fallback:", e);
    }

    // Fallback demo plan
    const demoPlan = {
      plan_id: "OP-40-CANONICAL-01",
      crisis_id: "CRS-2026-CRIT-01",
      decision_id: "DEC-CRS-77A",
      title: "Active Continuity Failover & Guardrail Enforcement",
      description: "Authorized operational coordination plan following executive governance decision.",
      state: "IN_PROGRESS",
      incident_commander: "Dr. Marcus Vance (Incident Commander)",
      source_phase: "P39",
      created_at: new Date().toISOString()
    };
    setOperations([demoPlan]);
    setSelectedOpId(demoPlan.plan_id);
    loadMockData(demoPlan.plan_id);
    setLoading(false);
  };

  const fetchPlanDetails = async (planId) => {
    try {
      const [pRes, tRes, dRes, eRes, vRes, bRes, rRes, hRes, tmRes, stRes, snRes] = await Promise.all([
        fetch(`/api/operations/${planId}/plan`),
        fetch(`/api/operations/${planId}/tasks`),
        fetch(`/api/operations/${planId}/dependencies`),
        fetch(`/api/operations/${planId}/execution`),
        fetch(`/api/operations/${planId}/verification`),
        fetch(`/api/operations/${planId}/blockers`),
        fetch(`/api/operations/${planId}/resources`),
        fetch(`/api/operations/${planId}/handoffs`),
        fetch(`/api/operations/${planId}/timeline`),
        fetch(`/api/operations/${planId}/status`),
        fetch(`/api/operations/${planId}/snapshot`),
      ]);

      if (pRes.ok) setOpDetails(await pRes.json());
      if (tRes.ok) setTasks(await tRes.json());
      if (dRes.ok) setDependencies(await dRes.json());
      if (eRes.ok) setExecutions(await eRes.json());
      if (vRes.ok) setVerifications(await vRes.json());
      if (bRes.ok) setBlockers(await bRes.json());
      if (rRes.ok) setResources(await rRes.json());
      if (hRes.ok) setHandoffs(await hRes.json());
      if (tmRes.ok) setTimeline(await tmRes.json());
      if (stRes.ok) setStatusRecord(await stRes.json());
      if (snRes.ok) setSnapshot(await snRes.json());
    } catch (err) {
      console.warn("Failed fetching plan details, falling back to mock state:", err);
      loadMockData(planId);
    }
  };

  const loadMockData = (planId) => {
    setOpDetails({
      plan_id: planId,
      crisis_id: "CRS-2026-CRIT-01",
      decision_id: "DEC-CRS-77A",
      title: "Active Continuity Failover & Guardrail Enforcement",
      description: "Authorized operational coordination plan following executive governance decision.",
      state: "IN_PROGRESS",
      incident_commander: "Dr. Marcus Vance (Incident Commander)",
      source_phase: "P39",
    });

    setTasks([
      { task_id: "tsk-01", title: "Drain inference traffic from secondary cluster", state: "COMPLETED", priority: "CRITICAL", is_reversible: true },
      { task_id: "tsk-02", title: "Deploy calibrated fallback decision threshold model", state: "VERIFIED", priority: "HIGH", is_reversible: true },
      { task_id: "tsk-03", title: "Audit downstream client payload integrity", state: "IN_PROGRESS", priority: "MEDIUM", is_reversible: true },
      { task_id: "tsk-04", title: "Handoff monitoring telemetry to shift lead", state: "PENDING", priority: "MEDIUM", is_reversible: false },
    ]);

    setDependencies([
      { dependency_id: "dep-01", source_task_id: "tsk-01", target_task_id: "tsk-02", dependency_type: "PRECEDES", state: "CONFIRMED" },
      { dependency_id: "dep-02", source_task_id: "tsk-02", target_task_id: "tsk-03", dependency_type: "DEPENDS_ON", state: "CONFIRMED" },
    ]);

    setExecutions([
      { execution_id: "exc-01", task_id: "tsk-01", executor_name: "Elena Rostova (DevOps)", executor_role: "OPERATOR", state: "COMPLETED", raw_output: "Traffic safely diverted to standby ingress with 0 dropped packets" },
      { execution_id: "exc-02", task_id: "tsk-02", executor_name: "Tariq Mansoor (MLOps)", executor_role: "LEAD_ENGINEER", state: "COMPLETED", raw_output: "Model version v4.8 fallback instantiated" },
    ]);

    setVerifications([
      { verification_id: "vrf-01", task_id: "tsk-02", verifier_name: "Sarah Chen (QA)", verifier_role: "VERIFIER", criteria: "Inference latency < 25ms and ECE < 0.05", expected_state: "LATENCY_NOMINAL", observed_state: "LATENCY_21MS_ECE_0.038", result: "PASS" },
    ]);

    setBlockers([
      { blocker_id: "blk-01", task_id: "tsk-03", blocker_type: "CREDENTIAL", description: "Audit access credential token expiring in 15 mins", severity: "HIGH", status: "OPEN" },
    ]);

    setResources([
      { resource_id: "res-01", task_id: "tsk-01", resource_type: "COMPUTE", name: "Cluster Node GPU-Pool-B", quantity: 8, unit: "A100_Instances", state: "AVAILABLE" },
      { resource_id: "res-02", task_id: "tsk-03", resource_type: "ACCESS", name: "Client Audit Telemetry Read-Token", quantity: 1, unit: "IAM_Token", state: "RESERVED" },
    ]);

    setHandoffs([
      { handoff_id: "hnd-01", from_party: "Incident Commander (Shift 1)", to_party: "Shift 2 Command Team", transferred_items: ["Active Task Ledger", "Telemetry Monitors", "Blocker Mitigations"], acknowledged_by_recipient: false },
    ]);

    setTimeline([
      { event_id: "tml-01", timestamp: new Date(Date.now() - 3600000).toISOString(), actor: "Dr. Marcus Vance", event_type: "PLAN_CREATED", summary: "Operational response plan created from P39 authorized decision" },
      { event_id: "tml-02", timestamp: new Date(Date.now() - 3000000).toISOString(), actor: "Elena Rostova", event_type: "TASK_STARTED", summary: "Traffic drain initiated on secondary cluster" },
      { event_id: "tml-03", timestamp: new Date(Date.now() - 1800000).toISOString(), actor: "Elena Rostova", event_type: "EXECUTION_RECORDED", summary: "Traffic drain completed successfully" },
      { event_id: "tml-04", timestamp: new Date(Date.now() - 600000).toISOString(), actor: "Sarah Chen", event_type: "VERIFICATION_COMPLETED", summary: "Execution verification PASS recorded for fallback threshold model" },
    ]);

    setStatusRecord({
      plan_id: planId,
      overall_readiness: "IN_PROGRESS",
      dimensions: {
        PLAN_READINESS: { dimension: "PLAN_READINESS", state: "NOMINAL", observations: ["Plan authorized and active"] },
        AUTHORIZATION: { dimension: "AUTHORIZATION", state: "NOMINAL", observations: ["Incident Commander confirmed"] },
        TASK_PROGRESS: { dimension: "TASK_PROGRESS", state: "NOMINAL", observations: ["2/4 tasks completed"] },
        DEPENDENCY_HEALTH: { dimension: "DEPENDENCY_HEALTH", state: "NOMINAL", observations: ["All dependencies confirmed"] },
        RESOURCE_AVAILABILITY: { dimension: "RESOURCE_AVAILABILITY", state: "NOMINAL", observations: ["Compute reserved"] },
        EXECUTION_STATUS: { dimension: "EXECUTION_STATUS", state: "NOMINAL", observations: ["2 executions logged"] },
        VERIFICATION_STATUS: { dimension: "VERIFICATION_STATUS", state: "NOMINAL", observations: ["1 verification passed"] },
        BLOCKER_STATUS: { dimension: "BLOCKER_STATUS", state: "DEGRADED", observations: ["1 active credential blocker"] },
        OWNERSHIP_COVERAGE: { dimension: "OWNERSHIP_COVERAGE", state: "NOMINAL", observations: ["All tasks have owners"] },
        HANDOFF_STATUS: { dimension: "HANDOFF_STATUS", state: "DEGRADED", observations: ["Handoff pending acknowledgment"] },
        EVIDENCE_COMPLETENESS: { dimension: "EVIDENCE_COMPLETENESS", state: "NOMINAL", observations: ["Cryptographic evidence links verified"] },
        TIMELINE_INTEGRITY: { dimension: "TIMELINE_INTEGRITY", state: "NOMINAL", observations: ["Append-only hash chain intact"] },
        COMMUNICATION_STATUS: { dimension: "COMMUNICATION_STATUS", state: "NOMINAL", observations: ["Bridge channel active"] },
        CONTINUITY_STATUS: { dimension: "CONTINUITY_STATUS", state: "NOMINAL", observations: ["Core workloads running on fallback"] },
        CLOSURE_READINESS: { dimension: "CLOSURE_READINESS", state: "DEGRADED", observations: ["Tasks still in progress"] },
      }
    });

    setSnapshot({
      snapshot_id: "snp-op-CANONICAL-01",
      plan_id: planId,
      content_hash: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      schema_version: "40.0.0",
      created_at: new Date().toISOString()
    });
  };

  const copyHash = (text) => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-6 text-slate-100">
      <PageHeader
        category="Resilience, Crisis & Operations"
        title="AI Crisis Operations Command Center"
        subtitle="Human-Authorized Operational Coordination, Workstreams, Dependencies & Verification."
        badge={<Badge variant="purple" size="sm">Phase 40 Active</Badge>}
        actions={
          <div className="flex items-center gap-3">
            <Badge variant="success" size="sm">
              COORDINATION_ONLY
            </Badge>
            <Button
              variant="secondary"
              size="sm"
              onClick={fetchOperations}
              isLoading={loading}
              icon={RefreshCw}
              ariaLabel="Refresh operations"
            >
              Refresh
            </Button>
          </div>
        }
      />

      {/* Main Tabs Navigation */}
      <div className="flex gap-2 overflow-x-auto py-4 border-b border-slate-800/80 text-sm">
        {[
          { id: 'overview', label: '1. Operations Overview', icon: Activity },
          { id: 'plan', label: '2. Operational Plan', icon: FileText },
          { id: 'tasks', label: '3. Task Board', icon: CheckCircle2 },
          { id: 'dependencies', label: '4. Dependency Graph', icon: GitMerge },
          { id: 'execution', label: '5. Execution Evidence', icon: Cpu },
          { id: 'blockers', label: '6. Blockers & Resources', icon: AlertTriangle },
          { id: 'verification', label: '7. Verification & Handoff', icon: Shield },
          { id: 'timeline', label: '8. Immutable Timeline', icon: Clock },
        ].map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-lg font-medium transition whitespace-nowrap ${
                isActive
                  ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-600/20'
                  : 'bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-slate-800/80'
              }`}
            >
              <Icon className="w-4 h-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab Contents */}
      <div className="mt-6">
        {/* TAB 1: OPERATIONS OVERVIEW */}
        {activeTab === 'overview' && (
          <div className="space-y-6">
            {/* Quick Metrics */}
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <div className="bg-slate-900/80 border border-slate-800 p-4 rounded-xl">
                <div className="text-xs font-medium text-slate-400">Active Operational Plan</div>
                <div className="text-xl font-bold text-white mt-1 font-mono">{opDetails?.plan_id || 'N/A'}</div>
                <div className="text-xs text-indigo-400 mt-2 flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-indigo-500 animate-pulse"></span>
                  State: {opDetails?.state || 'DRAFT'}
                </div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 p-4 rounded-xl">
                <div className="text-xs font-medium text-slate-400">Total Tasks Tracked</div>
                <div className="text-xl font-bold text-emerald-400 mt-1">{tasks.length} Tasks</div>
                <div className="text-xs text-slate-400 mt-2">
                  {tasks.filter(t => t.state === 'COMPLETED' || t.state === 'VERIFIED').length} Completed
                </div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 p-4 rounded-xl">
                <div className="text-xs font-medium text-slate-400">Active Blockers</div>
                <div className="text-xl font-bold text-amber-400 mt-1">{blockers.filter(b => b.status === 'OPEN').length} Open</div>
                <div className="text-xs text-slate-400 mt-2">
                  {blockers.length} Total tracked
                </div>
              </div>
              <div className="bg-slate-900/80 border border-slate-800 p-4 rounded-xl">
                <div className="text-xs font-medium text-slate-400">Execution Verifications</div>
                <div className="text-xl font-bold text-cyan-400 mt-1">{verifications.filter(v => v.result === 'PASS').length} Passed</div>
                <div className="text-xs text-slate-400 mt-2">
                  {verifications.length} Verifications evaluated
                </div>
              </div>
            </div>

            {/* 15D Status Matrix */}
            <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl">
              <h2 className="text-sm font-semibold text-white uppercase tracking-wider mb-4 flex items-center gap-2">
                <Activity className="w-4 h-4 text-indigo-400" />
                15-Dimensional Operational Status Matrix (Strict Independent Dimensions)
              </h2>
              <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-3">
                {statusRecord && statusRecord.dimensions && Object.entries(statusRecord.dimensions).map(([dimName, evalObj]) => (
                  <div key={dimName} className="p-3 bg-slate-950 border border-slate-800/80 rounded-lg">
                    <div className="flex justify-between items-center mb-1">
                      <span className="text-[11px] font-mono text-slate-400 font-semibold truncate" title={dimName}>{dimName}</span>
                      <span className={`text-[10px] px-2 py-0.5 rounded font-mono font-semibold ${
                        evalObj.state === 'NOMINAL' ? 'bg-emerald-950/80 text-emerald-400 border border-emerald-800' :
                        evalObj.state === 'DEGRADED' ? 'bg-amber-950/80 text-amber-400 border border-amber-800' :
                        evalObj.state === 'IMPAIRED' ? 'bg-rose-950/80 text-rose-400 border border-rose-800' :
                        'bg-slate-800 text-slate-300'
                      }`}>
                        {evalObj.state}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 line-clamp-2 mt-1">
                      {evalObj.observations?.[0] || 'Nominal status'}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: OPERATIONAL PLAN */}
        {activeTab === 'plan' && (
          <div className="space-y-6">
            <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
              <div className="flex justify-between items-start">
                <div>
                  <h2 className="text-lg font-bold text-white">{opDetails?.title}</h2>
                  <p className="text-xs text-slate-400 mt-1">{opDetails?.description}</p>
                </div>
                <span className="px-3 py-1 bg-indigo-950 text-indigo-400 border border-indigo-800 text-xs font-mono font-bold rounded-lg">
                  {opDetails?.state}
                </span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-4 border-t border-slate-800 text-xs">
                <div>
                  <span className="text-slate-400">Incident Commander:</span>
                  <p className="text-slate-200 font-medium mt-0.5">{opDetails?.incident_commander || 'Not assigned'}</p>
                </div>
                <div>
                  <span className="text-slate-400">Inherited P39 Crisis ID:</span>
                  <p className="text-indigo-400 font-mono mt-0.5">{opDetails?.crisis_id || 'None'}</p>
                </div>
                <div>
                  <span className="text-slate-400">Source Decision ID:</span>
                  <p className="text-emerald-400 font-mono mt-0.5">{opDetails?.decision_id || 'None'}</p>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: TASK BOARD */}
        {activeTab === 'tasks' && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
              {['PENDING', 'IN_PROGRESS', 'COMPLETED', 'VERIFIED'].map((lane) => (
                <div key={lane} className="bg-slate-900/80 border border-slate-800 p-4 rounded-xl">
                  <div className="flex justify-between items-center mb-3">
                    <span className="text-xs font-bold font-mono text-slate-300">{lane}</span>
                    <span className="text-xs px-2 py-0.5 bg-slate-800 rounded-full font-mono text-slate-400">
                      {tasks.filter(t => t.state === lane).length}
                    </span>
                  </div>
                  <div className="space-y-3">
                    {tasks.filter(t => t.state === lane).map(task => (
                      <div key={task.task_id} className="p-3 bg-slate-950 border border-slate-800/80 rounded-lg hover:border-slate-700 transition">
                        <div className="flex justify-between items-start gap-2">
                          <span className="text-xs font-semibold text-slate-200">{task.title}</span>
                          <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono font-bold ${
                            task.priority === 'CRITICAL' ? 'bg-rose-950 text-rose-400' :
                            task.priority === 'HIGH' ? 'bg-amber-950 text-amber-400' : 'bg-slate-800 text-slate-400'
                          }`}>
                            {task.priority}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400 font-mono mt-2">ID: {task.task_id}</div>
                        {task.is_reversible && (
                          <div className="text-[10px] text-emerald-400 mt-1 flex items-center gap-1">
                            <CheckCircle2 className="w-3 h-3" /> Reversible procedure
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TAB 4: DEPENDENCY GRAPH */}
        {activeTab === 'dependencies' && (
          <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
            <h2 className="text-sm font-semibold text-white uppercase tracking-wider mb-2">
              Explicit Operational Dependencies
            </h2>
            <div className="space-y-3">
              {dependencies.map(dep => (
                <div key={dep.dependency_id} className="p-4 bg-slate-950 border border-slate-800 rounded-lg flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    <span className="text-xs font-mono font-bold text-indigo-400">{dep.source_task_id}</span>
                    <div className="flex items-center gap-2 text-xs font-mono px-2.5 py-1 bg-slate-900 rounded border border-slate-800 text-slate-300">
                      <span>--({dep.dependency_type})--&gt;</span>
                    </div>
                    <span className="text-xs font-mono font-bold text-emerald-400">{dep.target_task_id}</span>
                  </div>
                  <span className="text-xs px-2.5 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800 font-mono">
                    {dep.state}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TAB 5: EXECUTION EVIDENCE */}
        {activeTab === 'execution' && (
          <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
            <h2 className="text-sm font-semibold text-white uppercase tracking-wider mb-2">
              Externally Performed Execution Records
            </h2>
            <div className="space-y-3">
              {executions.map(exc => (
                <div key={exc.execution_id} className="p-4 bg-slate-950 border border-slate-800 rounded-lg space-y-2">
                  <div className="flex justify-between items-center">
                    <span className="text-xs font-bold font-mono text-cyan-400">ID: {exc.execution_id}</span>
                    <span className="text-xs px-2 py-0.5 bg-cyan-950 text-cyan-300 border border-cyan-800 font-mono rounded">
                      {exc.state}
                    </span>
                  </div>
                  <div className="text-xs text-slate-300">
                    <span className="text-slate-400">Executor: </span>{exc.executor_name} ({exc.executor_role})
                  </div>
                  <div className="text-xs text-slate-400 bg-slate-900 p-2.5 rounded font-mono">
                    {exc.raw_output || 'No output text provided'}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TAB 6: BLOCKERS & RESOURCES */}
        {activeTab === 'blockers' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
              <h2 className="text-sm font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-400" />
                Operational Blockers
              </h2>
              <div className="space-y-3">
                {blockers.map(blk => (
                  <div key={blk.blocker_id} className="p-3.5 bg-slate-950 border border-slate-800 rounded-lg space-y-1">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-mono font-bold text-amber-400">{blk.blocker_type}</span>
                      <span className="text-[10px] px-2 py-0.5 bg-amber-950 text-amber-300 border border-amber-800 font-mono rounded">
                        {blk.status}
                      </span>
                    </div>
                    <p className="text-xs text-slate-300">{blk.description}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
              <h2 className="text-sm font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                <Cpu className="w-4 h-4 text-indigo-400" />
                Required Resources
              </h2>
              <div className="space-y-3">
                {resources.map(res => (
                  <div key={res.resource_id} className="p-3.5 bg-slate-950 border border-slate-800 rounded-lg space-y-1">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-bold text-slate-200">{res.name}</span>
                      <span className="text-[10px] px-2 py-0.5 bg-slate-800 text-slate-300 font-mono rounded">
                        {res.state}
                      </span>
                    </div>
                    <div className="text-xs text-slate-400 font-mono">
                      Quantity: {res.quantity} {res.unit} ({res.resource_type})
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 7: VERIFICATION & HANDOFF */}
        {activeTab === 'verification' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
              <h2 className="text-sm font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                Execution Verifications
              </h2>
              <div className="space-y-3">
                {verifications.map(vrf => (
                  <div key={vrf.verification_id} className="p-3.5 bg-slate-950 border border-slate-800 rounded-lg space-y-2">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-mono font-bold text-emerald-400">{vrf.verification_id}</span>
                      <span className="text-[10px] px-2 py-0.5 bg-emerald-950 text-emerald-300 border border-emerald-800 font-mono rounded">
                        {vrf.result}
                      </span>
                    </div>
                    <div className="text-xs text-slate-300"><span className="text-slate-400">Criteria:</span> {vrf.criteria}</div>
                    <div className="text-[11px] text-slate-400 font-mono">Verifier: {vrf.verifier_name} ({vrf.verifier_role})</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
              <h2 className="text-sm font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                <Users className="w-4 h-4 text-cyan-400" />
                Operational Handoffs
              </h2>
              <div className="space-y-3">
                {handoffs.map(hnd => (
                  <div key={hnd.handoff_id} className="p-3.5 bg-slate-950 border border-slate-800 rounded-lg space-y-2">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-mono font-bold text-cyan-400">{hnd.from_party} -&gt; {hnd.to_party}</span>
                      <span className={`text-[10px] px-2 py-0.5 font-mono rounded ${hnd.acknowledged_by_recipient ? 'bg-emerald-950 text-emerald-300' : 'bg-amber-950 text-amber-300'}`}>
                        {hnd.acknowledged_by_recipient ? 'ACKNOWLEDGED' : 'PENDING'}
                      </span>
                    </div>
                    <div className="text-xs text-slate-400">Items: {hnd.transferred_items?.join(', ')}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 8: IMMUTABLE TIMELINE */}
        {activeTab === 'timeline' && (
          <div className="bg-slate-900/80 border border-slate-800 p-5 rounded-xl space-y-4">
            <div className="flex justify-between items-center mb-2">
              <h2 className="text-sm font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                <Clock className="w-4 h-4 text-indigo-400" />
                Cryptographically Signed Immutable Operational Timeline
              </h2>
              {snapshot && (
                <button
                  onClick={() => copyHash(snapshot.content_hash)}
                  className="flex items-center gap-1 px-2.5 py-1 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded text-xs font-mono border border-slate-700 transition"
                >
                  <Hash className="w-3 h-3 text-indigo-400" />
                  {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                  {snapshot.content_hash.slice(0, 12)}...
                </button>
              )}
            </div>
            <div className="space-y-3 relative before:absolute before:inset-0 before:left-3.5 before:w-0.5 before:bg-slate-800">
              {timeline.map((event, idx) => (
                <div key={event.event_id || idx} className="flex items-start gap-4 relative pl-8">
                  <div className="absolute left-2 top-1.5 w-3 h-3 rounded-full bg-indigo-500 border-2 border-slate-950"></div>
                  <div className="p-3 bg-slate-950 border border-slate-800 rounded-lg flex-1">
                    <div className="flex justify-between items-center">
                      <span className="text-xs font-mono font-bold text-indigo-400">{event.event_type}</span>
                      <span className="text-[10px] text-slate-400 font-mono">{event.timestamp}</span>
                    </div>
                    <p className="text-xs text-slate-200 mt-1">{event.summary}</p>
                    <div className="text-[10px] text-slate-400 font-mono mt-1">Actor: {event.actor}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
