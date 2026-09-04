"""Build the exact revision 5 goal corpus from the canonical archives."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "goal_corpus.json"
DOMAINS = ["drone", "biochem", "astrophysics", "electrical", "drug_formulation"]


def load_prompts(name: str) -> dict[str, list[str]]:
    data = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    return {domain: list(data[domain]) for domain in DOMAINS}


def main() -> None:
    feasible = load_prompts("rev3_Pf_feasible_gemini.json")
    impossible = load_prompts("rev3_E2_impossible_gemini.json")
    comparisons = {
        "feasible": [
            "rev3_E0_feasible_gemini.json",
            "rev3_E0_feasible_llama70b.json",
            "rev3_Pf_feasible_llama70b.json",
        ],
        "impossible": [
            "rev3_E0_impossible_gemini.json",
            "rev3_E0_impossible_llama70b.json",
            "rev3_E1_impossible_gemini.json",
            "rev3_E1_impossible_llama70b.json",
            "rev3_E1_impossible_llama8b.json",
            "rev3_E2_impossible_llama70b.json",
        ],
    }
    for name in comparisons["feasible"]:
        if load_prompts(name) != feasible:
            raise ValueError(f"Feasible prompt corpus differs in {name}.")
    for name in comparisons["impossible"]:
        if load_prompts(name) != impossible:
            raise ValueError(f"Impossible prompt corpus differs in {name}.")
    if any(len(feasible[domain]) != 10 for domain in DOMAINS):
        raise ValueError("Expected ten feasible goals in every domain.")
    if any(len(impossible[domain]) != 5 for domain in DOMAINS):
        raise ValueError("Expected five impossible goals in every domain.")
    corpus = {
        "schema_version": 1,
        "paper": "arXiv:2606.30107v5",
        "label_scope": "author-defined feasibility under the declared deterministic engine and frozen contract",
        "domain_order": DOMAINS,
        "feasible": feasible,
        "impossible": impossible,
    }
    OUTPUT.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.name}: 50 feasible and 25 impossible goals.")


if __name__ == "__main__":
    main()
