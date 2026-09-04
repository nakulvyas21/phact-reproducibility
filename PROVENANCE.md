# Revision 5 archive provenance

The records in `results/` are the outcome records used by revision 5 of
arXiv:2606.30107. They retain prompts, verdicts, iteration counts, latency, and
failure classification needed for the reported aggregates.

## Models and decoding

| Role | Model | Decoding |
|---|---|---|
| Primary proposer | Gemini 2.5 Flash | temperature 0 |
| Cross-model proposer | Llama 3.3 70B | temperature 0 |
| Capability-floor proposer | Llama 3.1 8B | temperature 0 |
| Sensitivity ablation | Gemini 2.5 Flash | temperature 1 where labelled |

No model was fine-tuned. Provider account information, cloud project names,
credentials, endpoints, billing records, machine names, and IP addresses are
not retained.

## Archived blocks

- `rev3_E0_*`: bare model, no engine during generation, scored post hoc
- `rev3_Pf_*`: PHACT feasible-goal runs
- `rev3_E1_*`: impossible goals with answer-submitting validators
- `rev3_E2_*`: impossible goals with structural derive-from-inputs validators
- `rev3_SCM_*`: three-goal astrophysics forgeability ablation
- `rev4_baseline_A.json`: bare model explicitly permitted to refuse
- `rev4_baseline_B.json`: engine-only closed-form baseline
- `ablation_*.json`: feedback-form ablations

Hosted elicitation is not bit-reproducible because model serving can change.
The archived outcomes are therefore canonical for the empirical counts. Engine
calibration, contract enforcement, archive accounting, and table regeneration
are deterministic and run offline.
