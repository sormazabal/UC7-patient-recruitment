"""UC7 CLI entry point.

Usage (run from UC7/ directory):
    python cli.py --indication "Parkinson disease" --phase "Phase 2" --target-n 200
    python cli.py --indication "Epilepsy" --target-n 150 --json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Allow running from UC7/ root
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from recruit.pipeline import optimize_recruitment


def _print_report(report, as_json: bool) -> None:
    if as_json:
        print(json.dumps(asdict(report), indent=2, default=str))
        return

    sep = "-" * 60
    print(f"\n{'='*60}")
    print(f"UC7 RECRUITMENT & DIVERSITY REPORT")
    print(f"{'='*60}")
    print(f"Indication : {report.indication}")
    print(f"Phase      : {report.phase}")
    print(f"Target N   : {report.target_n}")

    print(f"\n{sep}")
    print("STEP 1 — PRECEDENT TRIALS")
    print(f"  Trials found : {report.n_trials_found}")
    if report.hist_completion_rate is not None:
        pct = report.hist_completion_rate * 100
        stats = report.hist_stats
        print(f"  Completion   : {pct:.0f}% ({stats.get('completed')}/{stats.get('terminal_total')} terminal trials)")
    else:
        print("  Completion   : N/A (no terminal trials in dataset)")

    print(f"\n{sep}")
    print("STEP 2 — SITE RANKING")
    print(f"  {report.sites_note}")
    top = report.ranked_sites[:5]
    if top:
        print(f"  Top 5 geographies:")
        for i, s in enumerate(top, 1):
            geo = s.get("state", s.get("country", "—"))
            score = s.get("score", 0)
            n = s.get("n_trials", 0)
            cr = s.get("completion_rate", 0)
            print(f"    {i}. {geo:25s}  score={score:.1f}  trials={n}  compl.={cr:.0%}")
            rationale = s.get("rationale", "")
            if rationale:
                print(f"       {rationale}")

    print(f"\n{sep}")
    print("STEP 3 — ENROLLMENT PROJECTION")
    e = report.enrollment
    print(f"  Screen needed     : {e.get('screen_needed', 'N/A'):,}")
    print(f"  Months to target  : {e.get('months_to_target', 'N/A')}")
    print(f"  Eligibility rate  : {e.get('eligibility_rate', 0):.0%}")
    print(f"  Note: {e.get('note', '')}")

    print(f"\n{sep}")
    print("STEP 4 — DIVERSITY GAP (GEOGRAPHY-LINKED)")
    d = report.diversity
    score = d.get("overall_score")
    print(f"  Projected representativeness : {score:.3f}" if score is not None else "  Score: N/A")
    if d.get("covered_states"):
        print(f"  Geographies projected : {', '.join(d['covered_states'])}")
    regions = d.get("regions", [])
    if len(regions) > 1:
        print("  Per country (vs own national census):")
        for blk in regions:
            rs = blk.get("overall_score")
            rs_txt = f"{rs:.3f}" if rs is not None else "N/A"
            print(f"    - {blk['label']}: {rs_txt}  [{', '.join(blk['covered'])}]")
    if d.get("excluded_geographies"):
        print(f"  Excluded (no benchmark): {', '.join(sorted(set(d['excluded_geographies'])))}")
    underserved = d.get("underserved_groups", [])
    if underserved:
        print(f"  Underrepresented groups ({len(underserved)}):")
        for g in underserved:
            loc = f" [{g['country']}]" if g.get("country") else ""
            print(
                f"    - {g['dimension']}/{g['group']}{loc}: "
                f"projected {g['pool_pct']*100:.1f}% vs benchmark {g['benchmark_pct']*100:.1f}%"
            )
    else:
        note = d.get("note", "")
        if note:
            print(f"  {note}")
        else:
            print("  Pool appears broadly representative.")

    print(f"\n{sep}")
    print("STEP 5 — OUTREACH RECOMMENDATIONS")
    o = report.outreach
    strategies = o.get("strategies", [])
    if strategies:
        for s in strategies:
            print(f"  [{s.get('dimension')}/{s.get('group')}]")
            channels = ", ".join(s.get("channels", []))
            print(f"    Channels  : {channels}")
            print(f"    Messaging : {s.get('messaging', '')[:120]}")
            partners = ", ".join(s.get("partners", []))
            print(f"    Partners  : {partners}")
            print(f"    Compliance: {s.get('compliance_note', '')[:120]}")
    else:
        for rec in o.get("general_recommendations", []):
            print(f"  - {rec}")
    if "error" in o:
        print(f"  LLM error: {o['error']}")

    print(f"\n{'='*60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UC7 — Patient Recruitment & Diversity Optimization CLI"
    )
    parser.add_argument("--indication", required=True, help="Disease or condition name")
    parser.add_argument("--phase", default="Phase 2", help="Trial phase (default: Phase 2)")
    parser.add_argument("--target-n", type=int, default=200, dest="target_n",
                        help="Required enrollment count (default: 200)")
    parser.add_argument("--top-k", type=int, default=10, dest="top_k",
                        help="Top sites to rank (default: 10)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="Output full report as JSON")
    parser.add_argument("--out", default=None,
                        help="Write a shareable Markdown brief to this path")
    args = parser.parse_args()

    report = optimize_recruitment(
        indication=args.indication,
        phase=args.phase,
        target_n=args.target_n,
        top_k_sites=args.top_k,
    )
    _print_report(report, args.as_json)

    if args.out:
        from recruit.report_export import to_markdown
        Path(args.out).write_text(to_markdown(report), encoding="utf-8")
        print(f"Markdown brief written to {args.out}")


if __name__ == "__main__":
    main()
