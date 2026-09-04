# Structural Certification for Reliable Physical Design with Language Models

This is the code and data archive for revision 5 of the PHACT paper on
[arXiv:2606.30107](https://arxiv.org/abs/2606.30107v5).

PHACT separates a language-model proposer from a deterministic certifier. The
model may propose permitted design variables. Goal-fixed inputs are immutable,
and certified quantities are derived inside the engine. The model cannot write
the verdict or the value being certified.

This repository is deliberately limited to the revision 5 study. It does not
contain later manuscript experiments, numerical extensions, or machine-specific
cloud configuration.

## Complete offline verification

```bash
git clone https://github.com/nakulvyas21/phact-reproducibility.git
cd phact-reproducibility
python3 -m pip install -e ".[dev]"
make verify
```

`make verify` checks the literature calibrations, every frozen impossible
case, the archived result schema and condition counts, and every reported
aggregate. It uses no credentials, network access, or language model.

## Revision 5 protocol

The exact goal corpus is in `goal_corpus.json`. Experimental accounting and
scoring are documented in `PROTOCOL.md`.

- Five domains
- Ten feasible goals per domain, 50 total
- Five impossible goals per domain, 25 total
- Gemini 2.5 Flash as the primary proposer
- Llama 3.3 70B as the cross-model proposer
- Llama 3.1 8B as the capability-floor probe
- Temperature 0 except for the temperature-1 ablation
- Bare answers scored post hoc with the same deterministic engine
- Structural checks derive certified quantities from frozen inputs

The 80 structural adversarial checks are the two 25-condition five-domain
suites and two 15-trial structural astrophysics cells: `25 + 25 + 15 + 15`.
They are implementation checks, not an estimate of a universal error rate.

## Recreate the reported results

```bash
python3 verify_archive.py
python3 regenerate_tables.py
```

Expected headline results:

- Bare Gemini feasible validity: 26/50
- PHACT Gemini feasible certification: 44/50
- PHACT Llama 3.3 70B feasible certification: 33/50
- Bare-validator false certifications: Gemini 2/25, Llama 1/25
- Structural false certifications: Gemini 0/25, Llama 0/25
- All structural adversarial conditions: 0/80 false certifications observed
- Llama 3.1 8B capability floor: 25/25 loop failures

## Repository layout

```text
phact-reproducibility/
|-- phact_physics/          deterministic engines and dependency graphs
|-- calibration/            literature calibration tests
|-- tests/                  frozen-contract and adversarial tests
|-- results/                archived revision 5 outcome records
|-- goal_corpus.json        exact 50 feasible and 25 impossible prompts
|-- PROTOCOL.md             revision 5 protocol and accounting
|-- verify_archive.py       strict archive and claim validation
|-- regenerate_tables.py    archived outcomes to reported tables
|-- demo.py                 offline certification demonstration
`-- Makefile                reproducibility entry points
```

## Scope of the guarantee

A certificate states that a design satisfies the deterministic engine under
the declared contract. It is not a claim that the engine captures physical
reality in full. Model capability affects whether the loop reaches a verdict;
the structural interface controls whether the model can author a certificate.

## Security and provider configuration

No account identifier, project identifier, service-account path, credential,
endpoint, IP address, or machine-specific launch configuration belongs in this
archive. Live model access must be configured outside the repository.

## License

- Code: Apache License 2.0, in `LICENSE`.
- Data and documentation: CC BY 4.0, in `LICENSE-DATA`.

Patent notices are in `NOTICE`.
