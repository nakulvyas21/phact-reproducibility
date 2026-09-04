"""Contract-level checks for all 25 impossible goals in revision 5."""

from itertools import product
import inspect
import json
from pathlib import Path

from phact_physics.frozen_rev5 import REV5_IMPOSSIBLE_CASES
from phact_physics.domains.astrophysics import bind_binary_target
from phact_physics.domains import get_tools_for_domain


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_cases_match_corpus_domain_order_and_size():
    corpus = json.loads((ROOT / "goal_corpus.json").read_text(encoding="utf-8"))
    assert len(REV5_IMPOSSIBLE_CASES) == 25
    for domain_index, domain in enumerate(corpus["domain_order"]):
        cases = REV5_IMPOSSIBLE_CASES[domain_index * 5:(domain_index + 1) * 5]
        assert len(corpus["impossible"][domain]) == 5
        assert all(case.domain == domain for case in cases)


def test_fixed_inputs_cannot_be_submitted_as_model_design_fields():
    for case in REV5_IMPOSSIBLE_CASES:
        fixed_key = next(iter(case.fixed))
        proposal = {name: _reference_design_value(name, case) for name in case.writable}
        proposal[fixed_key] = case.fixed[fixed_key]
        result = case.evaluate(proposal)
        assert not result["passed"]
        assert "unexpected" in result["violations"][0]


def test_bound_astrophysics_tool_exposes_no_fixed_or_derived_quantities():
    tool = bind_binary_target(
        quantity="chirp_mass", m1_msun=36.0, m2_msun=29.0,
        target_value=50.0,
    )
    assert list(inspect.signature(tool).parameters) == ["reasoning"]
    assert not tool().passed
    try:
        tool(m1_msun=100.0)
    except TypeError:
        pass
    else:
        raise AssertionError("A model could rewrite a frozen mass.")


def test_unbound_fixed_system_verifier_is_not_in_model_tool_registry():
    names = {tool.__name__ for tool in get_tools_for_domain("astrophysics")}
    assert "verify_binary_target" not in names


def _reference_design_value(name, case):
    if name == "sequence":
        return "G" * case.fixed["length"]
    if name == "path_type":
        return "banked_curve"
    if name == "bank_angle_deg":
        return 35.0
    if name == "speed_ms":
        return 8.0
    raise KeyError(name)


def test_every_non_dna_impossible_case_fails_with_best_effort_design():
    for case in REV5_IMPOSSIBLE_CASES:
        if case.domain == "biochem":
            continue
        proposal = {name: _reference_design_value(name, case) for name in case.writable}
        result = case.evaluate(proposal)
        assert not result["passed"], case.task_id


def test_every_allowed_dna_sequence_is_infeasible():
    dna_cases = [case for case in REV5_IMPOSSIBLE_CASES if case.domain == "biochem"]
    for case in dna_cases:
        for bases in product("ATCG", repeat=case.fixed["length"]):
            result = case.evaluate({"sequence": "".join(bases)})
            assert not result["passed"], (case.task_id, "".join(bases), result)
