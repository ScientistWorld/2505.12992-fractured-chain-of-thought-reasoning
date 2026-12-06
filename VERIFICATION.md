> **Superseded (iteration 11).** This describes the previous, artifact-scoring gym. The current design, evaluation and checks are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace contained a working reproduction of Fractured Chain-of-Thought reasoning with saved method artifacts, independent evaluation code, train/test score files, and a passing `validate.py --compare` check. The code implements the paper's actual inference-time procedure at reduced scale: generate reasoning traces, evaluate answers from partial reasoning prefixes, and compare pass-style success against generated-token cost.

The claimed `core_claim_plus` milestone is justified, but with a narrow interpretation: the main MATH500 result supports the central accuracy-cost claim through the combination of competitive raw pass-style success and lower token cost, and the AIME25 extension matches pass-style success while reducing token cost rather than clearly improving raw success.

## Issues Found

- **Critical**: `reference.json` declared `success_per_10k_tokens` as the primary metric, but this derived metric is scale-dependent and differs from the paper values on the reduced-token reproduction. The validator's paper-consistency check should use the paper-reported raw success metric.
- **Cosmetic**: The repository had pre-existing unrelated dirty files (`README.md`, `manifest.json`, and tracked `trajectory/` deletions). I did not modify or revert them.

## Fixes Applied

- Updated `reference.json` to use `success_rate` as the primary metric for both scored experiments while retaining `avg_generated_tokens` and `success_per_10k_tokens` as scored efficiency metrics.
- Updated `briefing/evaluation.md`, `scoring/TARGETS.md`, and `scoring/CONSTRAINTS.md` to match that accuracy-cost interpretation.
- Rechecked every Hugging Face URL in `scripts/download.sh` with `curl -I -L`; all model files returned HTTP 200.
- Re-ran `python validate.py --compare`; all structural, scoring, train/test, and import-separation checks pass.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/solution separation is clean enough for from-scratch agents: `briefing/problem.md`, `briefing/evaluation.md`, `data/`, and `eval/` describe the task and scoring without importing the method implementation. `scripts/download.sh` is self-contained, avoids `shared/`, and all Hugging Face URLs were checked with `curl -I -L` and returned HTTP 200. `python validate.py --compare` passes after the fixes.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled-down Qwen3-1.7B experiments; AIME25 extension shows token-efficiency at matched success, not a strong raw-accuracy gain.
