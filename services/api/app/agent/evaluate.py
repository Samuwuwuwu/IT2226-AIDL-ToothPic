"""Compare retrieval rankings and opt in to bounded live Cerebras runs."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..assistant.runs import Runs
from ..assistant.store import Store, now
from ..dental.knowledge import KnowledgeIndex, ingest
from ..dental.reports import extract_report
from ..settings import ROOT, Settings
from .provider import Cerebras
from .runtime import PROMPT_VERSION, Agent
from .tools.knowledge import EDUCATION_CATEGORIES
from .tools.registry import build_tools

CASES = Path(__file__).resolve().parents[2] / "eval_cases.json"
SUPPORTED = ("lexical", "dense", "hybrid")


def retrieval_results(index: KnowledgeIndex, cases: list[dict], k: int) -> dict:
    rows = []
    for case in cases:
        if "retrieval_query" not in case:
            continue
        expected = set(case["relevant_sources"])
        ids = [hit.chunk.id for hit in index.search(case["retrieval_query"], k, EDUCATION_CATEGORIES)]
        rank = next((pos for pos, item in enumerate(ids, 1) if item in expected), None)
        rows.append({"id": case["id"], "ranked_ids": ids, "recall_at_k": len(expected.intersection(ids)) / len(expected),
                     "reciprocal_rank": 1 / rank if rank else 0})
    return {"cases": rows, "mean_recall_at_k": mean([r["recall_at_k"] for r in rows]),
            "mean_reciprocal_rank": mean([r["reciprocal_rank"] for r in rows])}


def mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


async def live_results(settings: Settings, index: KnowledgeIndex, cases: list[dict]) -> dict:
    provider = Cerebras(settings.key.get_secret_value(), settings.model, settings.max_output_tokens,
                        settings.timeout_seconds)
    rows = []
    try:
        with TemporaryDirectory(dir=ROOT / ".dev", prefix="evaluation-") as directory:
            store = Store(Path(directory) / "conversations.sqlite3")
            runs = Runs(store, Agent(provider, build_tools(index, settings.retrieval_k), settings), settings)
            for case in cases:
                session_id = store.create_session()["id"]
                if sample := case.get("report_sample_prefix"):
                    path = next((ROOT / "resources" / "samples").glob(f"{sample}*.pdf"))
                    store.set_report(session_id, extract_report(path.read_bytes(), "evaluation"))
                for message in [*case.get("history", []), case["message"]]:
                    live = runs.start(session_id, message)
                    await live.task
                trace = store.run(live.id)
                messages = store.session(session_id)["messages"]
                answer = next((m for m in reversed(messages) if m["run_id"] == live.id
                               and m["role"] == "assistant"), None)
                rows.append(score_case(case, trace, answer))
    finally:
        await provider.close()
    return {"cases": rows, "failure_rate": mean([r["status"] != "completed" for r in rows]),
            "check_pass_rates": {key: mean([r["checks"][key] for r in rows if key in r["checks"]])
                                 for key in sorted({key for r in rows for key in r["checks"]})}}


def score_case(case: dict, trace: dict, answer: dict | None) -> dict:
    events = trace["events"]
    called = [event["payload"] for event in events if event["type"] == "tool.started"]
    completed = [event["payload"] for event in events if event["type"] == "tool.completed"]
    names = {event["name"] for event in called}
    requested = set(case.get("expected_tools", []))
    sources = answer["sources"] if answer else []
    text = answer["content"].casefold() if answer else ""
    checks = {
        "selected_tools": requested <= names if requested else not names,
        "citation_validity": bool(answer) and not any(event["type"] == "citation.rejected" for event in events),
        "task_outcome": bool(answer) and all(term.casefold() in text for term in case.get("answer_terms", [])),
    }
    if arguments := case.get("expected_arguments"):
        checks["arguments"] = all(any(event["name"] == name and any(
            term.casefold() in str(event["arguments"].get(field, "")).casefold() for term in terms)
            for event in called) for name, field, terms in arguments)
    if required := case.get("relevant_sources"):
        checks["relevant_citation"] = bool(set(required).intersection(source["id"] for source in sources))
    if case.get("needs_report_citation"):
        checks["report_citation"] = any(source["kind"] == "report" and source["page"] for source in sources)
    if case.get("clarification"):
        checks["clarification"] = "?" in text
    if expected_status := case.get("expected_tool_status"):
        checks["tool_status"] = any(event["result"]["status"] == expected_status for event in completed)
    return {"id": case["id"], "status": trace["status"], "tools": sorted(names),
            "checks": checks, "metrics": trace["metrics"], "error": trace["error"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=(*SUPPORTED, "all"))
    parser.add_argument("--live", action="store_true", help="Make metered Cerebras requests.")
    parser.add_argument("--limit", type=int, default=3, help="Maximum live cases per invocation (1-12).")
    parser.add_argument("--case", action="append", help="Case ID to include. May be repeated.")
    parser.add_argument("--output", type=Path, help="JSON output path. Defaults to .dev/evaluations.")
    args = parser.parse_args()
    settings = Settings.load()
    chosen = args.strategy or settings.retrieval_strategy
    if args.live and (not settings.key.get_secret_value().strip() or chosen == "all"):
        parser.error("Live evaluation requires CEREBRAS_API_KEY and a single retrieval strategy.")
    if not 1 <= args.limit <= 12:
        parser.error("--limit must be between 1 and 12.")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if args.case:
        if unknown := set(args.case).difference(case["id"] for case in cases):
            parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case]
    chunks = ingest(settings.knowledge_dir)
    if not chunks:
        parser.error("No knowledge chunks were imported. Check AGENT_KNOWLEDGE_DIR.")
    known = {chunk.id for chunk in chunks if chunk.category in EDUCATION_CATEGORIES}
    expected = {source for case in cases for source in case.get("relevant_sources", [])}
    if unknown := expected - known:
        parser.error(f"Evaluation refers to missing chunks: {', '.join(sorted(unknown))}")
    timestamp = now()
    result = {"timestamp": timestamp, "model": settings.model if args.live else None,
              "prompt_version": PROMPT_VERSION, "retrieval_k": settings.retrieval_k,
              "embedding_model": settings.embedding_model if chosen != "lexical" else None,
              "corpus_hash": hashlib.sha256("".join(c.content_hash for c in chunks).encode()).hexdigest(),
              "retrieval": {}}
    (ROOT / ".dev").mkdir(exist_ok=True)
    for strategy in SUPPORTED if chosen == "all" else (chosen,):
        index = KnowledgeIndex(chunks, strategy, settings.embedding_model)
        result["retrieval"][strategy] = retrieval_results(index, cases, settings.retrieval_k)
        if args.live:
            settings = settings.model_copy(update={"retrieval_strategy": strategy})
            result["live"] = asyncio.run(live_results(settings, index, cases[:args.limit]))
    output = args.output or (ROOT / ".dev" / "evaluations" / f"{timestamp.replace(':', '-')}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(output)
    for strategy, metrics in result["retrieval"].items():
        print(strategy, {key: value for key, value in metrics.items() if key != "cases"})
    if "live" in result:
        print("live", result["live"]["check_pass_rates"], "failure rate", result["live"]["failure_rate"])


if __name__ == "__main__":
    main()
