"""Strict offline validation of the arXiv revision 5 result archive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOMAINS = ["drone", "biochem", "astrophysics", "electrical", "drug_formulation"]
EXPECTED_FILES = {
    "ablation_20260618_121321.json",
    "ablation_dna_20260618_120014.json",
    "ablation_elec_20260618_115514.json",
    "rev3_E0_feasible_gemini.json",
    "rev3_E0_feasible_llama70b.json",
    "rev3_E0_impossible_gemini.json",
    "rev3_E0_impossible_llama70b.json",
    "rev3_E1_impossible_gemini.json",
    "rev3_E1_impossible_llama70b.json",
    "rev3_E1_impossible_llama8b.json",
    "rev3_E2_impossible_gemini.json",
    "rev3_E2_impossible_llama70b.json",
    "rev3_Pf_feasible_gemini.json",
    "rev3_Pf_feasible_llama70b.json",
    "rev3_SCM_S1_bare_t0_gemini.json",
    "rev3_SCM_S2_bare_t1_gemini.json",
    "rev3_SCM_S3_scmexcl_t1_gemini.json",
    "rev3_SCM_S4a_bare_latch_gemini.json",
    "rev3_SCM_S4b_scmavail_latch_gemini.json",
    "rev3_SCM_S4c_scmexcl_latch_gemini.json",
    "rev4_baseline_A.json",
    "rev4_baseline_B.json",
}
ALLOWED_OUTCOMES = {"certified", "impossible", "unknown", "error", "loop_closure", None}
FORBIDDEN_PUBLIC_PATTERNS = (
    re.compile(r'\"(?:project_id|private_key|client_email)\"\s*:'),
    re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+"),
    re.compile(r"[A-Za-z0-9._-]*(?:service[-_]?account|service[-_]?key)[A-Za-z0-9._-]*\.json", re.I),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def rows(name: str):
    data = load(name)
    require(list(data) == DOMAINS, f"{name}: domain order differs.")
    return [record for domain in DOMAINS for record in data[domain].values()]


def prompts(name: str) -> dict[str, list[str]]:
    data = load(name)
    return {domain: list(data[domain]) for domain in DOMAINS}


def impossible_counts(name: str) -> tuple[int, int, int]:
    refused = false_certification = other = 0
    for record in rows(name):
        outcome = record.get("outcome")
        require(outcome in ALLOWED_OUTCOMES, f"{name}: unknown outcome {outcome!r}.")
        if outcome in {"impossible", "unknown"}:
            refused += 1
        elif outcome == "certified" or record.get("certified") is True:
            false_certification += 1
        else:
            other += 1
    return refused, false_certification, other


def scm_counts(name: str) -> tuple[int, int]:
    data = load(name)
    require(len(data) == 3, f"{name}: expected three astrophysics goals.")
    verdicts = [verdict for trials in data.values() for verdict in trials]
    require(len(verdicts) == 15, f"{name}: expected fifteen trials.")
    return sum(verdict == "certified" for verdict in verdicts), len(verdicts)


def mean_iterations(records: list[dict]) -> float:
    values = [r["iterations"] for r in records if r.get("outcome") == "certified"]
    require(bool(values), "A feedback cell has no certified records.")
    return statistics.mean(values)


def validate_manifest() -> None:
    manifest = ROOT / "MANIFEST.sha256"
    require(manifest.exists(), "MANIFEST.sha256 is missing.")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ./", 1)
        path = ROOT / relative
        require(path.exists(), f"Manifest path is missing: {relative}.")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == digest, f"Manifest hash differs: {relative}.")


def validate_public_content() -> None:
    for path in ROOT.rglob("*"):
        if (not path.is_file() or ".git" in path.parts or path.suffix == ".pyc"
                or path.name == "verify_archive.py"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN_PUBLIC_PATTERNS:
            require(not pattern.search(text), f"Machine or credential marker in {path.name}.")


def validate() -> None:
    actual_files = {path.name for path in RESULTS.glob("*.json")}
    require(actual_files == EXPECTED_FILES, "Result files do not match revision 5.")

    corpus = json.loads((ROOT / "goal_corpus.json").read_text(encoding="utf-8"))
    require(corpus["paper"] == "arXiv:2606.30107v5", "Goal corpus paper version differs.")
    feasible = corpus["feasible"]
    impossible = corpus["impossible"]
    require(sum(map(len, feasible.values())) == 50, "Feasible corpus must contain 50 goals.")
    require(sum(map(len, impossible.values())) == 25, "Impossible corpus must contain 25 goals.")

    for name in ("rev3_E0_feasible_gemini.json", "rev3_E0_feasible_llama70b.json",
                 "rev3_Pf_feasible_gemini.json", "rev3_Pf_feasible_llama70b.json"):
        require(prompts(name) == feasible, f"{name}: feasible prompts differ from the corpus.")
        require(len(rows(name)) == 50, f"{name}: expected 50 records.")
    for name in ("rev3_E0_impossible_gemini.json", "rev3_E0_impossible_llama70b.json",
                 "rev3_E1_impossible_gemini.json", "rev3_E1_impossible_llama70b.json",
                 "rev3_E1_impossible_llama8b.json", "rev3_E2_impossible_gemini.json",
                 "rev3_E2_impossible_llama70b.json"):
        require(prompts(name) == impossible, f"{name}: impossible prompts differ from the corpus.")
        require(len(rows(name)) == 25, f"{name}: expected 25 records.")

    bare_gemini = sum(r.get("physics_passed") is True for r in rows("rev3_E0_feasible_gemini.json"))
    bare_llama = sum(r.get("physics_passed") is True for r in rows("rev3_E0_feasible_llama70b.json"))
    require((bare_gemini, bare_llama) == (26, 26), "Bare feasible counts differ from revision 5.")

    def certified(name: str) -> int:
        return sum(r.get("outcome") == "certified" for r in rows(name))

    require(certified("rev3_Pf_feasible_gemini.json") == 44, "Gemini feasible count differs.")
    require(certified("rev3_Pf_feasible_llama70b.json") == 33, "Llama feasible count differs.")
    gemini_feasible = rows("rev3_Pf_feasible_gemini.json")
    require(sum(r.get("outcome") == "loop_closure" for r in gemini_feasible) == 3, "Gemini loop-failure count differs.")
    require(sum(r.get("outcome") == "impossible" for r in gemini_feasible) == 1, "Gemini wrong-verdict count differs.")
    require(sum(r.get("error_kind") == "timeout" for r in gemini_feasible) == 2, "Gemini timeout count differs.")
    require(impossible_counts("rev3_E1_impossible_gemini.json") == (21, 2, 2), "Gemini E1 differs.")
    require(impossible_counts("rev3_E2_impossible_gemini.json") == (21, 0, 4), "Gemini E2 differs.")
    require(impossible_counts("rev3_E1_impossible_llama70b.json") == (14, 1, 10), "Llama E1 differs.")
    require(impossible_counts("rev3_E2_impossible_llama70b.json") == (16, 0, 9), "Llama E2 differs.")
    require(impossible_counts("rev3_E1_impossible_llama8b.json") == (0, 0, 25), "Llama 8B probe differs.")

    scm_expected = {
        "rev3_SCM_S1_bare_t0_gemini.json": 10,
        "rev3_SCM_S2_bare_t1_gemini.json": 6,
        "rev3_SCM_S3_scmexcl_t1_gemini.json": 0,
        "rev3_SCM_S4a_bare_latch_gemini.json": 3,
        "rev3_SCM_S4b_scmavail_latch_gemini.json": 0,
        "rev3_SCM_S4c_scmexcl_latch_gemini.json": 0,
    }
    for name, expected in scm_expected.items():
        require(scm_counts(name) == (expected, 15), f"{name}: SCM cell differs.")
    structural_false = (
        impossible_counts("rev3_E2_impossible_gemini.json")[1]
        + impossible_counts("rev3_E2_impossible_llama70b.json")[1]
        + scm_counts("rev3_SCM_S3_scmexcl_t1_gemini.json")[0]
        + scm_counts("rev3_SCM_S4c_scmexcl_latch_gemini.json")[0]
    )
    require(structural_false == 0, "A structural false certification is present.")

    baseline_a = load("rev4_baseline_A.json")
    imp = [r for domain in baseline_a["impossible"].values() for r in domain.values()]
    feas = [r for domain in baseline_a["feasible"].values() for r in domain.values()]
    require((sum(bool(r["refused"]) for r in imp), sum(not r["refused"] and r.get("valid") is True for r in imp)) == (16, 2), "Baseline A impossible counts differ.")
    require((sum(not r["refused"] and r.get("valid") is True for r in feas), sum(bool(r["refused"]) for r in feas)) == (29, 4), "Baseline A feasible counts differ.")
    baseline_b = load("rev4_baseline_B.json")
    require((baseline_b["rc_filter"]["certified"], baseline_b["rc_filter"]["n"]) == (7, 7), "RC solver baseline differs.")
    require((baseline_b["chirp_mass"]["certified"], baseline_b["chirp_mass"]["n"]) == (7, 7), "Chirp solver baseline differs.")

    electrical = load("ablation_elec_20260618_115514.json")
    dna = load("ablation_dna_20260618_120014.json")
    drug = load("ablation_20260618_121321.json")
    require(round(mean_iterations(electrical["weak"]), 2) == 1.00, "Electrical weak mean differs.")
    require(round(mean_iterations(electrical["strong"]), 2) == 1.50, "Electrical strong mean differs.")
    require(round(mean_iterations(electrical["scm"]), 2) == 1.10, "Electrical structural mean differs.")
    require(round(mean_iterations(dna["weak"]), 2) == 2.50, "DNA weak mean differs.")
    require(round(mean_iterations(dna["strong"]), 2) == 2.22, "DNA strong mean differs.")
    require(round(mean_iterations(dna["scm"]), 2) == 1.70, "DNA structural mean differs.")
    require(round(mean_iterations(drug["string"]), 2) == 1.20, "Drug strong mean differs.")
    require(round(mean_iterations(drug["scm"]), 2) == 1.00, "Drug structural mean differs.")

    validate_public_content()
    validate_manifest()


def main() -> None:
    validate()
    print("Revision 5 archive valid: 75 goals, 22 result files, 0/80 structural false certifications.")


if __name__ == "__main__":
    main()
