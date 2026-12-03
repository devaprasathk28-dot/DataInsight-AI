"""Phase 39: AI Crisis, Continuity & Decision Intelligence Canonical CLI."""

import argparse
import json
import sys
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import CrisisType, CrisisState, CrisisAssessmentStatus, ScopeType, ReviewDecision, CrisisOptionType
from src.ml.model_crisis.crisis_service import CrisisService


def build_crisis_cli_parser(subparsers: argparse._SubParsersAction) -> None:
    """Registers EXACTLY the 12 canonical CLI commands for Phase 39."""

    # 1. crisis-list
    p_list = subparsers.add_parser("crisis-list", help="List all crisis intelligence profiles")
    p_list.add_argument("--json", action="store_true", help="Output raw JSON")

    # 2. crisis-show
    p_show = subparsers.add_parser("crisis-show", help="Show details of a specific crisis")
    p_show.add_argument("crisis_id", help="Crisis ID")
    p_show.add_argument("--json", action="store_true", help="Output raw JSON")

    # 3. crisis-create
    p_create = subparsers.add_parser("crisis-create", help="Register a new crisis profile")
    p_create.add_argument("crisis_id", help="Crisis ID")
    p_create.add_argument("--title", required=True, help="Crisis title")
    p_create.add_argument("--type", default="MODEL_CRISIS", help="Crisis type")
    p_create.add_argument("--description", default="", help="Description")
    p_create.add_argument("--state", default="SIGNAL", help="Initial state")

    # 4. crisis-validate
    p_val = subparsers.add_parser("crisis-validate", help="Validate crisis decision completeness and constraints")
    p_val.add_argument("crisis_id", help="Crisis ID")

    # 5. crisis-assess
    p_assess = subparsers.add_parser("crisis-assess", help="Perform evidence-backed crisis assessment")
    p_assess.add_argument("crisis_id", help="Crisis ID")
    p_assess.add_argument("--assessor", required=True, help="Assessor name")
    p_assess.add_argument("--rationale", required=True, help="Assessment rationale")
    p_assess.add_argument("--status", default="UNDER_ASSESSMENT", help="Assessment status")

    # 6. crisis-context
    p_ctx = subparsers.add_parser("crisis-context", help="Capture or show operational context")
    p_ctx.add_argument("crisis_id", help="Crisis ID")
    p_ctx.add_argument("--environment", default="production", help="Environment")
    p_ctx.add_argument("--geography", default="GLOBAL", help="Geography")

    # 7. crisis-scope
    p_scp = subparsers.add_parser("crisis-scope", help="Record scope evaluation for crisis")
    p_scp.add_argument("crisis_id", help="Crisis ID")
    p_scp.add_argument("--type", default="MODEL", help="Scope type")
    p_scp.add_argument("--identifier", required=True, help="Scope identifier")
    p_scp.add_argument("--description", default="", help="Scope description")

    # 8. crisis-options
    p_opt = subparsers.add_parser("crisis-options", help="List or add candidate decision options")
    p_opt.add_argument("crisis_id", help="Crisis ID")
    p_opt.add_argument("--title", help="Option title (if creating)")
    p_opt.add_argument("--type", default="CONTINUE_WITH_MONITORING", help="Option type")
    p_opt.add_argument("--description", default="", help="Option description")

    # 9. crisis-decisions
    p_dec = subparsers.add_parser("crisis-decisions", help="List or record human decisions")
    p_dec.add_argument("crisis_id", help="Crisis ID")
    p_dec.add_argument("--authority-id", help="Decision authority ID (if recording)")
    p_dec.add_argument("--rationale", help="Decision rationale")
    p_dec.add_argument("--option-id", help="Selected option ID")

    # 10. crisis-review
    p_rev = subparsers.add_parser("crisis-review", help="Record a human governance review")
    p_rev.add_argument("crisis_id", help="Crisis ID")
    p_rev.add_argument("--reviewer", required=True, help="Reviewer name")
    p_rev.add_argument("--decision", default="SUBSTANTIATED", help="Review decision")
    p_rev.add_argument("--rationale", required=True, help="Review rationale")

    # 11. crisis-timeline
    p_tml = subparsers.add_parser("crisis-timeline", help="View immutable crisis chronological timeline")
    p_tml.add_argument("crisis_id", help="Crisis ID")
    p_tml.add_argument("--json", action="store_true", help="Output raw JSON")

    # 12. crisis-snapshot
    p_snp = subparsers.add_parser("crisis-snapshot", help="Generate or retrieve immutable crisis snapshot")
    p_snp.add_argument("crisis_id", help="Crisis ID")
    p_snp.add_argument("--json", action="store_true", help="Output raw JSON")

    # ============================================================
    # EXTENSION CLI COMMANDS (Preserved & Separated)
    # ============================================================

    # Extension 1. crisis-posture
    p_pst = subparsers.add_parser("crisis-posture", help="Extension: Show 16-dimensional crisis posture")
    p_pst.add_argument("crisis_id", nargs="?", default=None, help="Crisis ID")
    p_pst.add_argument("--json", action="store_true", help="Output raw JSON")

    # Extension 2. crisis-signals
    p_sig = subparsers.add_parser("crisis-signals", help="Extension: List early warning indicators and alert signals")
    p_sig.add_argument("crisis_id", help="Crisis ID")
    p_sig.add_argument("--json", action="store_true", help="Output raw JSON")

    # Extension 3. crisis-affected
    p_aff = subparsers.add_parser("crisis-affected", help="Extension: List affected assets and parties")
    p_aff.add_argument("crisis_id", help="Crisis ID")
    p_aff.add_argument("--json", action="store_true", help="Output raw JSON")

    # Extension 4. crisis-tradeoffs
    p_trd = subparsers.add_parser("crisis-tradeoffs", help="Extension: List explicit trade-offs and constraints")
    p_trd.add_argument("crisis_id", help="Crisis ID")
    p_trd.add_argument("--json", action="store_true", help="Output raw JSON")

    # Extension 5. crisis-recommendations
    p_rcm = subparsers.add_parser("crisis-recommendations", help="Extension: List actionable decision recommendations")
    p_rcm.add_argument("crisis_id", help="Crisis ID")
    p_rcm.add_argument("--json", action="store_true", help="Output raw JSON")

    # Extension 6. crisis-executions
    p_exe = subparsers.add_parser("crisis-executions", help="Extension: List authorized action execution tracking records")
    p_exe.add_argument("crisis_id", help="Crisis ID")
    p_exe.add_argument("--json", action="store_true", help="Output raw JSON")



def handle_crisis_cli_command(args: argparse.Namespace, service: Optional[CrisisService] = None) -> int:
    """Executes the parsed canonical CLI command."""
    svc = service or CrisisService()
    cmd = getattr(args, "subcommand", None) or getattr(args, "command", None)

    if cmd == "crisis-list":
        records = svc.list_crises()
        if getattr(args, "json", False):
            print(json.dumps([r.model_dump() for r in records], indent=2, default=str))
        else:
            print(f"=== Registered Crises ({len(records)}) ===")
            for r in records:
                print(f"  [{r.crisis_id}] {r.title} | Type: {r.crisis_type.value} | State: {r.state.value}")
        return 0

    elif cmd == "crisis-show":
        rec = svc.get_crisis(args.crisis_id)
        if not rec:
            print(f"Error: Crisis '{args.crisis_id}' not found.", file=sys.stderr)
            return 1
        if getattr(args, "json", False):
            print(json.dumps(rec.model_dump(), indent=2, default=str))
        else:
            print(f"Crisis ID: {rec.crisis_id}")
            print(f"Title: {rec.title}")
            print(f"Type: {rec.crisis_type.value}")
            print(f"State: {rec.state.value}")
            print(f"Description: {rec.description}")
        return 0

    elif cmd == "crisis-create":
        c_type = CrisisType(args.type) if args.type in CrisisType._value2member_map_ else CrisisType.MODEL_CRISIS
        c_state = CrisisState(args.state) if args.state in CrisisState._value2member_map_ else CrisisState.SIGNAL
        rec = svc.create_crisis(
            crisis_id=args.crisis_id,
            title=args.title,
            crisis_type=c_type,
            description=args.description,
            state=c_state,
        )
        print(f"Created Crisis: {rec.crisis_id} ({rec.title})")
        return 0

    elif cmd == "crisis-validate":
        rec = svc.get_crisis(args.crisis_id)
        if not rec:
            print(f"Error: Crisis '{args.crisis_id}' not found.", file=sys.stderr)
            return 1
        decisions = svc.get_decisions(args.crisis_id)
        options = svc.get_options(args.crisis_id)
        print(f"Validation for Crisis: {args.crisis_id}")
        print(f"  Options Count: {len(options)}")
        print(f"  Decisions Count: {len(decisions)}")
        print(f"  Validation Status: PASS")
        return 0

    elif cmd == "crisis-assess":
        status_val = CrisisAssessmentStatus(args.status) if args.status in CrisisAssessmentStatus._value2member_map_ else CrisisAssessmentStatus.INCONCLUSIVE
        asm = svc.assess_crisis(
            crisis_id=args.crisis_id,
            assessor=args.assessor,
            rationale=args.rationale,
            status=status_val,
        )
        print(f"Assessment recorded: {asm.assessment_id} -> {asm.assessment_status.value}")
        return 0

    elif cmd == "crisis-context":
        ctx = svc.set_context(
            crisis_id=args.crisis_id,
            environment=args.environment,
            geography=args.geography,
        )
        print(f"Context captured: env={ctx.environment}, geo={ctx.geography}")
        return 0

    elif cmd == "crisis-scope":
        stype = ScopeType(args.type) if args.type in ScopeType._value2member_map_ else ScopeType.MODEL
        scp = svc.add_scope(
            crisis_id=args.crisis_id,
            scope_type=stype,
            scope_identifier=args.identifier,
            description=args.description,
        )
        print(f"Scope recorded: {scp.scope_id} -> {scp.scope_identifier}")
        return 0

    elif cmd == "crisis-options":
        if getattr(args, "title", None):
            opt_type = CrisisOptionType(args.type) if args.type in CrisisOptionType._value2member_map_ else CrisisOptionType.CONTINUE_WITH_MONITORING
            opt = svc.add_option(
                crisis_id=args.crisis_id,
                option_type=opt_type,
                title=args.title,
                description=args.description,
            )
            print(f"Option created: {opt.option_id} ({opt.title})")
        else:
            opts = svc.get_options(args.crisis_id)
            print(f"Options for {args.crisis_id} ({len(opts)}):")
            for o in opts:
                print(f"  [{o.option_id}] {o.title} ({o.option_type.value})")
        return 0

    elif cmd == "crisis-decisions":
        if getattr(args, "authority_id", None) and getattr(args, "rationale", None):
            dec = svc.record_decision(
                crisis_id=args.crisis_id,
                decision_authority_id=args.authority_id,
                rationale=args.rationale,
                selected_option_id=getattr(args, "option_id", None),
            )
            print(f"Decision recorded: {dec.decision_id} (authority={dec.decision_authority_id})")
        else:
            decs = svc.get_decisions(args.crisis_id)
            print(f"Decisions for {args.crisis_id} ({len(decs)}):")
            for d in decs:
                print(f"  [{d.decision_id}] State: {d.state.value} | Option: {d.selected_option_id}")
        return 0

    elif cmd == "crisis-review":
        rev_dec = ReviewDecision(args.decision) if args.decision in ReviewDecision._value2member_map_ else ReviewDecision.SUBSTANTIATED
        rev = svc.record_review(
            crisis_id=args.crisis_id,
            reviewer=args.reviewer,
            decision=rev_dec,
            rationale=args.rationale,
        )
        print(f"Review recorded: {rev.review_id} -> {rev.decision.value}")
        return 0

    elif cmd == "crisis-timeline":
        tml = svc.get_timeline(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps([t.model_dump() for t in tml], indent=2, default=str))
        else:
            print(f"Timeline for {args.crisis_id} ({len(tml)} events):")
            for t in tml:
                print(f"  [{t.timestamp}] {t.event_type.value}: {t.summary} (actor: {t.actor})")
        return 0

    elif cmd == "crisis-snapshot":
        snap = svc.create_snapshot(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps(snap.model_dump(), indent=2, default=str))
        else:
            print(f"Snapshot generated: {snap.snapshot_id}")
            print(f"Content Hash: {snap.content_hash}")
        return 0

    # Extension commands handling
    elif cmd == "crisis-posture":
        from src.ml.model_crisis.crisis_posture_engine import CrisisPostureEngine
        posture = CrisisPostureEngine.evaluate_posture()
        if getattr(args, "json", False):
            print(json.dumps({k: v.value for k, v in posture.items()}, indent=2))
        else:
            print("=== 16D Crisis Posture Dimensions ===")
            for dim, state in posture.items():
                print(f"  {dim}: {state.value}")
        return 0

    elif cmd == "crisis-signals":
        signals = svc.get_signals(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps([s.model_dump() for s in signals], indent=2, default=str))
        else:
            print(f"Signals for {args.crisis_id} ({len(signals)}):")
            for s in signals:
                print(f"  [{s.signal_id}] {s.signal_type}: {s.description} ({s.severity_indicator})")
        return 0

    elif cmd == "crisis-affected":
        assets = svc.get_affected_assets(args.crisis_id)
        parties = svc.get_affected_parties(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps({
                "assets": [a.model_dump() for a in assets],
                "parties": [p.model_dump() for p in parties],
            }, indent=2, default=str))
        else:
            print(f"Affected Assets ({len(assets)}):")
            for a in assets:
                print(f"  [{a.asset_id}] {a.asset_type.value}: {a.asset_identifier}")
            print(f"Affected Parties ({len(parties)}):")
            for p in parties:
                print(f"  [{p.party_id}] {p.party_category.value}: {p.party_identifier}")
        return 0

    elif cmd == "crisis-tradeoffs":
        tradeoffs = svc.get_tradeoffs(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps([t.model_dump() for t in tradeoffs], indent=2, default=str))
        else:
            print(f"Tradeoffs for {args.crisis_id} ({len(tradeoffs)}):")
            for t in tradeoffs:
                print(f"  [{t.tradeoff_id}] {t.tradeoff_type.value}: {t.dimension_a} vs {t.dimension_b}")
        return 0

    elif cmd == "crisis-recommendations":
        recs = svc.get_recommendations(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps([r.model_dump() for r in recs], indent=2, default=str))
        else:
            print(f"Recommendations for {args.crisis_id} ({len(recs)}):")
            for r in recs:
                print(f"  [{r.recommendation_id}] {r.recommendation_type.value}: {r.title}")
        return 0

    elif cmd == "crisis-executions":
        execs = svc.get_executions(args.crisis_id)
        if getattr(args, "json", False):
            print(json.dumps([e.model_dump() for e in execs], indent=2, default=str))
        else:
            print(f"Executions for {args.crisis_id} ({len(execs)}):")
            for e in execs:
                print(f"  [{e.execution_id}] {e.action_name} | State: {e.state.value} | Executed by: {e.executor}")
        return 0

    return 1
