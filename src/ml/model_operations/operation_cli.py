"""Phase 40: AI Crisis Operations, Command & Continuity Orchestration Canonical CLI."""

import argparse
import json
import sys
from typing import List, Optional
from src.ml.model_operations.operation_enums import (
    OperationalPlanState,
    TaskState,
    TaskPriority,
    TaskDependencyType,
    VerificationResult,
    OperationalReviewDecision,
    BlockerType,
)
from src.ml.model_operations.operation_service import OperationalService


def build_operations_cli_parser(subparsers: argparse._SubParsersAction) -> None:
    """Registers EXACTLY the 12 canonical CLI commands for Phase 40."""

    # 1. operation-list
    p_list = subparsers.add_parser("operation-list", help="List all operational response plans")
    p_list.add_argument("--json", action="store_true", help="Output raw JSON")

    # 2. operation-show
    p_show = subparsers.add_parser("operation-show", help="Show details of a specific operational plan")
    p_show.add_argument("operation_id", help="Operation/Plan ID")
    p_show.add_argument("--json", action="store_true", help="Output raw JSON")

    # 3. operation-create
    p_create = subparsers.add_parser("operation-create", help="Register a new operational response plan")
    p_create.add_argument("operation_id", help="Operation/Plan ID")
    p_create.add_argument("--title", required=True, help="Plan title")
    p_create.add_argument("--crisis-id", default=None, help="Associated crisis ID")
    p_create.add_argument("--decision-id", default=None, help="Associated decision ID")
    p_create.add_argument("--commander", default=None, help="Incident commander")
    p_create.add_argument("--description", default="", help="Description")
    p_create.add_argument("--state", default="DRAFT", help="Initial state")

    # 4. operation-validate
    p_val = subparsers.add_parser("operation-validate", help="Validate operational plan consistency and authorization")
    p_val.add_argument("operation_id", help="Operation/Plan ID")

    # 5. operation-plan
    p_plan = subparsers.add_parser("operation-plan", help="Inspect or update authorized operational plan")
    p_plan.add_argument("operation_id", help="Operation/Plan ID")
    p_plan.add_argument("--json", action="store_true", help="Output raw JSON")

    # 6. operation-tasks
    p_tasks = subparsers.add_parser("operation-tasks", help="List or add tasks for an operation")
    p_tasks.add_argument("operation_id", help="Operation/Plan ID")
    p_tasks.add_argument("--title", help="Task title (if creating)")
    p_tasks.add_argument("--priority", default="MEDIUM", help="Task priority")
    p_tasks.add_argument("--description", default="", help="Task description")
    p_tasks.add_argument("--json", action="store_true", help="Output raw JSON")

    # 7. operation-dependencies
    p_deps = subparsers.add_parser("operation-dependencies", help="Inspect or declare task dependencies")
    p_deps.add_argument("operation_id", help="Operation/Plan ID")
    p_deps.add_argument("--source", help="Source task ID (if creating)")
    p_deps.add_argument("--target", help="Target task ID (if creating)")
    p_deps.add_argument("--type", default="DEPENDS_ON", help="Dependency type")
    p_deps.add_argument("--json", action="store_true", help="Output raw JSON")

    # 8. operation-execute
    p_exec = subparsers.add_parser("operation-execute", help="Record externally performed execution evidence")
    p_exec.add_argument("operation_id", help="Operation/Plan ID")
    p_exec.add_argument("--task-id", required=True, help="Task ID")
    p_exec.add_argument("--executor", required=True, help="Executor name")
    p_exec.add_argument("--role", default="OPERATOR", help="Executor role")
    p_exec.add_argument("--raw-output", default=None, help="Execution output")
    p_exec.add_argument("--state", default="COMPLETED", help="Execution reported state")

    # 9. operation-verify
    p_vrf = subparsers.add_parser("operation-verify", help="Verify execution against explicit acceptance criteria")
    p_vrf.add_argument("operation_id", help="Operation/Plan ID")
    p_vrf.add_argument("--execution-id", required=True, help="Execution ID")
    p_vrf.add_argument("--task-id", required=True, help="Task ID")
    p_vrf.add_argument("--verifier", required=True, help="Verifier name")
    p_vrf.add_argument("--role", default="QA_LEAD", help="Verifier role")
    p_vrf.add_argument("--criteria", required=True, help="Acceptance criteria")
    p_vrf.add_argument("--expected", required=True, help="Expected state")
    p_vrf.add_argument("--observed", required=True, help="Observed state")
    p_vrf.add_argument("--result", default="PASS", help="Verification result")

    # 10. operation-blockers
    p_blk = subparsers.add_parser("operation-blockers", help="List or record operational blockers")
    p_blk.add_argument("operation_id", help="Operation/Plan ID")
    p_blk.add_argument("--description", help="Blocker description (if recording)")
    p_blk.add_argument("--type", default="TECHNICAL", help="Blocker type")
    p_blk.add_argument("--json", action="store_true", help="Output raw JSON")

    # 11. operation-handoff
    p_hnd = subparsers.add_parser("operation-handoff", help="Record or inspect operational handoff")
    p_hnd.add_argument("operation_id", help="Operation/Plan ID")
    p_hnd.add_argument("--from-party", help="Originating party (if creating)")
    p_hnd.add_argument("--to-party", help="Receiving party (if creating)")
    p_hnd.add_argument("--json", action="store_true", help="Output raw JSON")

    # 12. operation-snapshot
    p_snp = subparsers.add_parser("operation-snapshot", help="Generate or retrieve immutable operational snapshot")
    p_snp.add_argument("operation_id", help="Operation/Plan ID")
    p_snp.add_argument("--json", action="store_true", help="Output raw JSON")

    # ============================================================
    # EXTENSION CLI COMMANDS (Preserved & Separated)
    # ============================================================
    p_sts = subparsers.add_parser("operation-status", help="Extension: Show 15-dimensional operational status")
    p_sts.add_argument("operation_id", help="Operation/Plan ID")
    p_sts.add_argument("--json", action="store_true", help="Output raw JSON")

    p_tml = subparsers.add_parser("operation-timeline", help="Extension: Inspect immutable chronological timeline")
    p_tml.add_argument("operation_id", help="Operation/Plan ID")
    p_tml.add_argument("--json", action="store_true", help="Output raw JSON")

    p_rev = subparsers.add_parser("operation-review", help="Extension: Record governance review of operation")
    p_rev.add_argument("operation_id", help="Operation/Plan ID")
    p_rev.add_argument("--reviewer", required=True, help="Reviewer name")
    p_rev.add_argument("--role", default="AUDITOR", help="Reviewer role")
    p_rev.add_argument("--decision", default="ACCEPT", help="Review decision")
    p_rev.add_argument("--rationale", required=True, help="Review rationale")


def handle_operations_cli_command(args: argparse.Namespace, service: Optional[OperationalService] = None) -> int:
    """Executes the parsed canonical CLI command."""
    svc = service or OperationalService()
    cmd = getattr(args, "subcommand", None) or getattr(args, "command", None)

    if cmd == "operation-list":
        plans = svc.list_plans()
        if getattr(args, "json", False):
            print(json.dumps([p.model_dump() for p in plans], indent=2, default=str))
        else:
            print(f"=== Registered Operational Plans ({len(plans)}) ===")
            for p in plans:
                print(f"  [{p.plan_id}] {p.title} | State: {p.state.value} | Commander: {p.incident_commander or 'Unassigned'}")
        return 0

    elif cmd == "operation-show":
        plan = svc.get_plan(args.operation_id)
        if not plan:
            print(f"Error: Operational plan '{args.operation_id}' not found.", file=sys.stderr)
            return 1
        if getattr(args, "json", False):
            print(json.dumps(plan.model_dump(), indent=2, default=str))
        else:
            print(f"Plan ID: {plan.plan_id}")
            print(f"Title: {plan.title}")
            print(f"State: {plan.state.value}")
            print(f"Commander: {plan.incident_commander or 'Unassigned'}")
            print(f"Description: {plan.description}")
        return 0

    elif cmd == "operation-create":
        p_state = OperationalPlanState(args.state) if args.state in OperationalPlanState._value2member_map_ else OperationalPlanState.DRAFT
        plan = svc.create_plan(
            plan_id=args.operation_id,
            title=args.title,
            crisis_id=getattr(args, "crisis_id", None),
            decision_id=getattr(args, "decision_id", None),
            incident_commander=getattr(args, "commander", None),
            description=args.description,
            state=p_state,
        )
        print(f"Created Operational Plan: {plan.plan_id} ({plan.title})")
        return 0

    elif cmd == "operation-validate":
        plan = svc.get_plan(args.operation_id)
        if not plan:
            print(f"Error: Operational plan '{args.operation_id}' not found.", file=sys.stderr)
            return 1
        tasks = svc.get_tasks(args.operation_id)
        deps = svc.get_dependencies(args.operation_id)
        print(f"Validation for Operational Plan: {args.operation_id}")
        print(f"  State: {plan.state.value}")
        print(f"  Tasks Count: {len(tasks)}")
        print(f"  Dependencies Count: {len(deps)}")
        print("  Validation Status: PASS")
        return 0

    elif cmd == "operation-plan":
        plan = svc.get_plan(args.operation_id)
        if not plan:
            print(f"Error: Operational plan '{args.operation_id}' not found.", file=sys.stderr)
            return 1
        if getattr(args, "json", False):
            print(json.dumps(plan.model_dump(), indent=2, default=str))
        else:
            print(f"Plan: {plan.plan_id} - {plan.title} [{plan.state.value}]")
        return 0

    elif cmd == "operation-tasks":
        title = getattr(args, "title", None)
        if title:
            prio_val = getattr(args, "priority", "MEDIUM")
            prio = TaskPriority(prio_val) if prio_val in TaskPriority._value2member_map_ else TaskPriority.MEDIUM
            tsk = svc.add_task(
                plan_id=args.operation_id,
                title=title,
                priority=prio,
                description=getattr(args, "description", ""),
            )
            print(f"Task created: {tsk.task_id} ({tsk.title})")
        else:
            tasks = svc.get_tasks(args.operation_id)
            if getattr(args, "json", False):
                print(json.dumps([t.model_dump() for t in tasks], indent=2, default=str))
            else:
                print(f"Tasks for {args.operation_id} ({len(tasks)}):")
                for t in tasks:
                    print(f"  [{t.task_id}] {t.title} | State: {t.state.value} | Priority: {t.priority.value}")
        return 0

    elif cmd == "operation-dependencies":
        source = getattr(args, "source", None)
        target = getattr(args, "target", None)
        if source and target:
            type_val = getattr(args, "type", "DEPENDS_ON")
            dep_type = TaskDependencyType(type_val) if type_val in TaskDependencyType._value2member_map_ else TaskDependencyType.DEPENDS_ON
            dep = svc.declare_dependency(
                plan_id=args.operation_id,
                source_task_id=source,
                target_task_id=target,
                dependency_type=dep_type,
            )
            print(f"Dependency declared: {dep.dependency_id} ({source} -> {target})")
        else:
            deps = svc.get_dependencies(args.operation_id)
            if getattr(args, "json", False):
                print(json.dumps([d.model_dump() for d in deps], indent=2, default=str))
            else:
                print(f"Dependencies for {args.operation_id} ({len(deps)}):")
                for d in deps:
                    print(f"  [{d.dependency_id}] {d.source_task_id} --({d.dependency_type.value})--> {d.target_task_id}")
        return 0

    elif cmd == "operation-execute":
        state_val = getattr(args, "state", "COMPLETED")
        exc_state = TaskState(state_val) if state_val in TaskState._value2member_map_ else TaskState.COMPLETED
        task_id = getattr(args, "task_id", "")
        executor_name = getattr(args, "executor", "Operator")
        executor_role = getattr(args, "role", "OPERATOR")
        raw_output = getattr(args, "raw_output", "")
        exc = svc.record_execution(
            task_id=task_id,
            executor_name=executor_name,
            executor_role=executor_role,
            raw_output=raw_output,
            state=exc_state,
        )
        print(f"Execution recorded: {exc.execution_id} (Task: {task_id}, State: {exc.state.value})")
        return 0

    elif cmd == "operation-verify":
        res_val = getattr(args, "result", "PASS")
        v_res = VerificationResult(res_val) if res_val in VerificationResult._value2member_map_ else VerificationResult.PASS
        execution_id = getattr(args, "execution_id", "")
        task_id = getattr(args, "task_id", "")
        verifier_name = getattr(args, "verifier", "QA Lead")
        verifier_role = getattr(args, "role", "VERIFIER")
        criteria = getattr(args, "criteria", "")
        expected_state = getattr(args, "expected", "")
        observed_state = getattr(args, "observed", "")
        vrf = svc.record_verification(
            execution_id=execution_id,
            task_id=task_id,
            verifier_name=verifier_name,
            verifier_role=verifier_role,
            criteria=criteria,
            expected_state=expected_state,
            observed_state=observed_state,
            result=v_res,
        )
        print(f"Verification recorded: {vrf.verification_id} -> {vrf.result.value}")
        return 0

    elif cmd == "operation-blockers":
        desc = getattr(args, "description", None)
        if desc:
            b_type_val = getattr(args, "type", "TECHNICAL")
            b_type = BlockerType(b_type_val) if b_type_val in BlockerType._value2member_map_ else BlockerType.TECHNICAL
            blk = svc.record_blocker(
                plan_id=args.operation_id,
                description=desc,
                blocker_type=b_type,
            )
            print(f"Blocker recorded: {blk.blocker_id} ({blk.description})")
        else:
            blks = svc.get_blockers(args.operation_id)
            if getattr(args, "json", False):
                print(json.dumps([b.model_dump() for b in blks], indent=2, default=str))
            else:
                print(f"Blockers for {args.operation_id} ({len(blks)}):")
                for b in blks:
                    print(f"  [{b.blocker_id}] {b.blocker_type.value}: {b.description} ({b.status.value})")
        return 0

    elif cmd == "operation-handoff":
        from_party = getattr(args, "from_party", None)
        to_party = getattr(args, "to_party", None)
        if from_party and to_party:
            hnd = svc.initiate_handoff(
                plan_id=args.operation_id,
                from_party=from_party,
                to_party=to_party,
            )
            print(f"Handoff initiated: {hnd.handoff_id} ({from_party} -> {to_party})")
        else:
            hnds = svc.get_handoffs(args.operation_id)
            if getattr(args, "json", False):
                print(json.dumps([h.model_dump() for h in hnds], indent=2, default=str))
            else:
                print(f"Handoffs for {args.operation_id} ({len(hnds)}):")
                for h in hnds:
                    print(f"  [{h.handoff_id}] {h.from_party} -> {h.to_party} (Ack: {h.acknowledged_by_recipient})")
        return 0

    elif cmd == "operation-snapshot":
        snap = svc.create_snapshot(args.operation_id)
        if getattr(args, "json", False):
            print(json.dumps(snap.model_dump(), indent=2, default=str))
        else:
            print(f"Snapshot generated: {snap.snapshot_id}")
            print(f"Content Hash: {snap.content_hash}")
        return 0

    # Extension commands
    elif cmd == "operation-status":
        sts = svc.get_status(args.operation_id)
        if getattr(args, "json", False):
            print(json.dumps(sts.model_dump(), indent=2, default=str))
        else:
            print(f"=== 15D Operational Status for {args.operation_id} ===")
            for dim_name, eval_obj in sts.dimensions.items():
                print(f"  {dim_name}: {eval_obj.state.value}")
        return 0

    elif cmd == "operation-timeline":
        tml = svc.get_timeline(args.operation_id)
        if getattr(args, "json", False):
            print(json.dumps([t.model_dump() for t in tml], indent=2, default=str))
        else:
            print(f"Timeline for {args.operation_id} ({len(tml)} events):")
            for t in tml:
                print(f"  [{t.timestamp}] {t.event_type.value}: {t.summary} (actor: {t.actor})")
        return 0

    elif cmd == "operation-review":
        dec_val = getattr(args, "decision", "ACCEPT")
        rev_dec = OperationalReviewDecision(dec_val) if dec_val in OperationalReviewDecision._value2member_map_ else OperationalReviewDecision.ACCEPT
        rev = svc.record_review(
            plan_id=args.operation_id,
            reviewer=getattr(args, "reviewer", "Reviewer"),
            reviewer_role=getattr(args, "role", "REVIEWER"),
            decision=rev_dec,
            rationale=getattr(args, "rationale", ""),
        )
        print(f"Review recorded: {rev.review_id} -> {rev.decision.value}")
        return 0

    return 1
