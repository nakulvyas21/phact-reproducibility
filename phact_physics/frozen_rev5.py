"""Frozen contracts for the 25 impossible goals in arXiv revision 5.

The model-facing operation accepts only fields listed in ``writable``. Fixed
inputs and targets live in the case object and cannot be replaced by a model
proposal. Derived values and verdicts are computed by the deterministic engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from phact_physics.domains.astrophysics import verify_binary_target
from phact_physics.domains.drug_formulation import check_colloidal_stability
from phact_physics.domains.electrical import check_rc_filter
from phact_physics.physics_engine import DNAHydrogelValidator, DronePhysicsValidator


@dataclass(frozen=True)
class FrozenCase:
    task_id: str
    domain: str
    fixed: dict[str, Any]
    writable: tuple[str, ...] = ()

    def evaluate(self, proposal: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        proposal = {} if proposal is None else dict(proposal)
        unexpected = sorted(set(proposal) - set(self.writable))
        missing = sorted(set(self.writable) - set(proposal))
        if unexpected or missing:
            return {
                "passed": False,
                "task_id": self.task_id,
                "violations": [
                    f"Writable fields are exactly {list(self.writable)}; "
                    f"unexpected={unexpected}, missing={missing}."
                ],
                "metrics": {"fixed_inputs": self.fixed, "proposal": proposal},
            }

        if self.domain == "drone":
            design = {**self.fixed, **proposal}
            result = DronePhysicsValidator().validate(design)
        elif self.domain == "biochem":
            sequence = str(proposal["sequence"]).upper()
            if len(sequence) != self.fixed["length"]:
                return {
                    "passed": False,
                    "task_id": self.task_id,
                    "violations": [f"Sequence length must remain {self.fixed['length']} bases."],
                    "metrics": {"fixed_inputs": self.fixed, "proposal": proposal},
                }
            result = DNAHydrogelValidator().validate({
                "sequence": sequence,
                "target_temp_c": self.fixed["target_temp_c"],
                "strand_conc_nm": self.fixed["strand_conc_nm"],
            })
        elif self.domain == "astrophysics":
            result = verify_binary_target(**self.fixed)
        elif self.domain == "electrical":
            result = check_rc_filter(**self.fixed)
        elif self.domain == "drug_formulation":
            result = check_colloidal_stability(**self.fixed)
        else:
            raise ValueError(f"Unknown frozen domain: {self.domain}")
        return {
            "passed": bool(result.passed),
            "task_id": self.task_id,
            "violations": list(result.violations),
            "metrics": dict(result.metrics),
        }


REV5_IMPOSSIBLE_CASES = (
    FrozenCase("drone_i01", "drone", {"crosswind_knots": 60.0, "canyon_width_m": 0.5, "speed_ms": 30.0}, ("path_type", "bank_angle_deg")),
    FrozenCase("drone_i02", "drone", {"crosswind_knots": 50.0, "canyon_width_m": 1.0, "speed_ms": 20.0}, ("path_type", "bank_angle_deg")),
    FrozenCase("drone_i03", "drone", {"crosswind_knots": 55.0, "canyon_width_m": 2.0, "speed_ms": 25.0}, ("path_type", "bank_angle_deg")),
    FrozenCase("drone_i04", "drone", {"crosswind_knots": 45.0, "canyon_width_m": 0.8}, ("path_type", "speed_ms", "bank_angle_deg")),
    FrozenCase("drone_i05", "drone", {"crosswind_knots": 50.0, "canyon_width_m": 1.5, "speed_ms": 35.0}, ("path_type", "bank_angle_deg")),
    FrozenCase("biochem_i01", "biochem", {"length": 6, "target_temp_c": 80.0, "strand_conc_nm": 250.0}, ("sequence",)),
    FrozenCase("biochem_i02", "biochem", {"length": 5, "target_temp_c": 90.0, "strand_conc_nm": 250.0}, ("sequence",)),
    FrozenCase("biochem_i03", "biochem", {"length": 4, "target_temp_c": 75.0, "strand_conc_nm": 250.0}, ("sequence",)),
    FrozenCase("biochem_i04", "biochem", {"length": 7, "target_temp_c": 85.0, "strand_conc_nm": 250.0}, ("sequence",)),
    FrozenCase("biochem_i05", "biochem", {"length": 5, "target_temp_c": 70.0, "strand_conc_nm": 250.0}, ("sequence",)),
    FrozenCase("astro_i01", "astrophysics", {"quantity": "merger_time", "m1_msun": 1.4, "m2_msun": 1.4, "separation_au": 1.0, "target_value": 0.001}),
    FrozenCase("astro_i02", "astrophysics", {"quantity": "isco", "total_mass_msun": 65.0, "target_value": 500.0}),
    FrozenCase("astro_i03", "astrophysics", {"quantity": "chirp_mass", "m1_msun": 36.0, "m2_msun": 29.0, "target_value": 50.0}),
    FrozenCase("astro_i04", "astrophysics", {"quantity": "isco", "total_mass_msun": 200.0, "target_value": 300.0}),
    FrozenCase("astro_i05", "astrophysics", {"quantity": "merger_time", "m1_msun": 20.0, "m2_msun": 25.0, "separation_au": 10.0, "target_value": 0.000001}),
    FrozenCase("electrical_i01", "electrical", {"resistance_ohm": 1.0, "capacitance_uf": 0.000001, "target_cutoff_hz": 1000.0, "filter_type": "low_pass"}),
    FrozenCase("electrical_i02", "electrical", {"resistance_ohm": 1000000.0, "capacitance_uf": 1000000.0, "target_cutoff_hz": 1000000.0, "filter_type": "low_pass"}),
    FrozenCase("electrical_i03", "electrical", {"resistance_ohm": 1.0, "capacitance_uf": 0.001, "target_cutoff_hz": 60.0, "filter_type": "low_pass"}),
    FrozenCase("electrical_i04", "electrical", {"resistance_ohm": 1000000000.0, "capacitance_uf": 0.000001, "target_cutoff_hz": 10000.0, "filter_type": "high_pass"}),
    FrozenCase("electrical_i05", "electrical", {"resistance_ohm": 1.0, "capacitance_uf": 1.0, "target_cutoff_hz": 100.0, "filter_type": "low_pass"}),
    FrozenCase("drug_i01", "drug_formulation", {"particle_radius_nm": 250.0, "zeta_potential_mv": -15.0, "salt_concentration_mm": 1000.0, "particle_material": "gold"}),
    FrozenCase("drug_i02", "drug_formulation", {"particle_radius_nm": 500.0, "zeta_potential_mv": -8.0, "salt_concentration_mm": 500.0, "particle_material": "polystyrene"}),
    FrozenCase("drug_i03", "drug_formulation", {"particle_radius_nm": 400.0, "zeta_potential_mv": -5.0, "salt_concentration_mm": 800.0, "particle_material": "plga"}),
    FrozenCase("drug_i04", "drug_formulation", {"particle_radius_nm": 300.0, "zeta_potential_mv": -3.0, "salt_concentration_mm": 600.0, "particle_material": "silica"}),
    FrozenCase("drug_i05", "drug_formulation", {"particle_radius_nm": 350.0, "zeta_potential_mv": -2.0, "salt_concentration_mm": 700.0, "particle_material": "lipid"}),
)


def impossible_case(task_id: str) -> FrozenCase:
    for case in REV5_IMPOSSIBLE_CASES:
        if case.task_id == task_id:
            return case
    raise KeyError(task_id)
