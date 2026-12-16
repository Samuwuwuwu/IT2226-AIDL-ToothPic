import json
import os
import sys
from types import SimpleNamespace

from app.agent import evaluate


def test_compare_profiles_uses_identical_cases_and_retrieval(tmp_path, monkeypatch):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([{"id": "first"}, {"id": "second"}]), encoding="utf-8")
    profiles = []
    for provider in ("one", "two"):
        profile = tmp_path / f"{provider}.env"
        profile.write_text(
            f"LLM_PROVIDER={provider}\nLLM_BASE_URL=http://{provider}.test/v1\n"
            f"LLM_MODEL={provider}-model\nLLM_API_KEY=fixture\nAGENT_RETRIEVAL_K=4\n",
            encoding="utf-8",
        )
        profiles.append(profile)
    for name in list(os.environ):
        if name.startswith(("LLM_", "CEREBRAS_", "AGENT_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "CASES", cases)
    monkeypatch.setattr(evaluate, "ingest", lambda _: [
        SimpleNamespace(category="fixture", id="fixture", content_hash="hash")])
    monkeypatch.setattr(evaluate, "KnowledgeIndex", lambda *_: object())
    monkeypatch.setattr(evaluate, "retrieval_results", lambda *_: {"cases": []})
    seen = []

    async def fake_live(config, index, selected):
        seen.append((config.provider, config.retrieval_k, index, [case["id"] for case in selected]))
        return {"cases": [], "failure_rate": 0, "check_pass_rates": {}}

    monkeypatch.setattr(evaluate, "live_results", fake_live)
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--live", "--limit", "2",
                                      "--profile", str(profiles[0]), "--profile", str(profiles[1]),
                                      "--output", str(output)])
    evaluate.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert [item["model"] for item in result["comparisons"]] == ["one-model", "two-model"]
    assert seen[0][1:] == seen[1][1:]
    assert seen[0][-1] == ["first", "second"]
