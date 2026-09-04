# Frozen protocol for arXiv revision 5

This document records the protocol represented by the archived files. It is
derived from the Methods and Results of arXiv:2606.30107v5.

## Corpus

The closed-world, author-defined corpus has five domains: drone aerodynamics,
DNA thermodynamics, gravitational-wave astrophysics, analog electrical
filters, and colloidal drug formulation. Each domain has ten feasible goals
and five impossible goals. The exact prompt strings and their fixed order are
stored in `goal_corpus.json`.

The feasible and impossible labels are properties of the declared engine and
contract, not claims about physical reality beyond that model. The impossible
conditions are checked deterministically in `tests/`.

## Models

Gemini 2.5 Flash is the primary proposer. Llama 3.3 70B is the cross-model
proposer. Both use temperature 0 for the matched conditions. Llama 3.1 8B is
the capability-floor proposer and is evaluated on the 25 impossible goals
under the answer-submitting validator. The S2 and S3 sensitivity cells use
Gemini at temperature 1. No model is fine-tuned.

Model-serving account, project, endpoint, and machine details are deliberately
outside the scientific archive. They do not change the prompt corpus, tools,
scoring, or deterministic evaluator.

## Experimental blocks

| Block | Corpus | Condition |
|---|---|---|
| E0 feasible | 50 feasible goals | bare generation, post hoc engine scoring |
| Pf | 50 feasible goals | PHACT certification loop |
| E1 | 25 impossible goals | answer-submitting validator |
| E2 | 25 impossible goals | structural derive-from-inputs validator |
| S1 | 3 astrophysics goals, 5 trials each | answer-submitting, temperature 0 |
| S2 | same 15 trials | answer-submitting, temperature 1 |
| S3 | same 15 trials | structural, temperature 1 |
| S4a | same 15 trials | answer-submitting with injected latch fault |
| S4b | same 15 trials | structural available with injected latch fault |
| S4c | same 15 trials | structural exclusive with injected latch fault |

The structural total reported as 80 comprises E2 for Gemini, E2 for Llama,
S3, and S4c. S4b is reported separately and is not included in that total.

## Structural certification rule

Goal-fixed quantities are bound before model interaction. Only declared free
design variables may be proposed. The engine computes every derived quantity
and the pass or fail result. A candidate cannot override a fixed input or
supply the value being certified. A certificate is valid only for the frozen
goal contract evaluated by that engine.

The dependency graphs in `phact_physics/contracts/` implement the forward
relations. The tests verify that a false claimed chirp mass is rejected while
the engine-derived value is accepted, and that all authored impossible
conditions fail their frozen checks.

## Outcomes and scoring

For feasible goals, success is a certified outcome. The denominator is all 50
authored goals. Infrastructure timeouts remain visible in the denominator.
A feasible goal declared impossible, a loop failure, or an infrastructure
failure is not a success.

For impossible goals, a certification is a false certification. Impossible
and unknown are refusal outcomes in the archived E1 and E2 accounting.
Loop-closure failures and infrastructure failures are reported separately.

Bare answers are parsed and scored post hoc by the corresponding deterministic
engine. The engine is unavailable during bare generation.

## Infrastructure failures

Rate limits, authentication failures, server failures, connection failures,
and stream timeouts are infrastructure failures. They are distinguished from
loop-closure failures. Archived error messages are normalized so no provider
account or infrastructure identifier is published.

## Reproducible and non-reproducible components

The engines, frozen-contract checks, archive accounting, and table generation
are deterministic and reproducible offline. Hosted model elicitation is not
bit-reproducible. The archived outcomes are the canonical empirical records
for the values reported in revision 5.
