# FinXplore Git Phase Version Map

Updated: 2026-05-20

## Rules

- Code, configs, tests, and small reproducibility scripts are committed.
- `results/` is not committed; it is a local experiment artifact directory.
- `data/processed/news_covered_18_5/` is not committed because it is a large generated dataset. Keep it local and reference it by path in configs.
- Literature PDFs under `01_materials/papers/` are not committed.
- Do not mix Risk Gate work into the encoder branch unless it is explicitly part of an encoder comparison.
- Do not push from Codex. Push manually after reviewing local commits.

## Branches

| Branch | Purpose | Status |
|---|---|---|
| `main` | Clean base workspace | Keep as stable base |
| `codex/phase2-coverage-encoder` | Current encoder line: P0 configs, coverage-aware candidate encoder, parameter-matched MLP baseline | Active |
| `codex/phase2.5-coverage-film` | Coverage-FiLM candidate encoder experiment | Checkpoint after tests; result is diagnostic failure |
| `codex/phase2.6-film-dqn-only` | FiLM DQN-only protocol repair and fair controls | Active |
| `codex/risk-gate-experiments` | Historical mixed commit containing risk-gate and encoder files plus many unrelated assets | Do not use as main working branch |

## Phase Tags

| Tag | Meaning | Content |
|---|---|---|
| `finxplore/phase0-clean-base` | Clean project base before news-covered/encoder changes | Points to the initial cleaned workspace commit |
| `finxplore/phase2-encoder-code` | Current encoder-code checkpoint | P0 configs, P1/P2 encoder configs, coverage-aware candidate encoder, parameter-matched MLP baseline, tests |
| `finxplore/phase2.5-coverage-film` | Coverage-FiLM code checkpoint | Adds true `gamma * news_content_emb + beta` FiLM encoder, coverage recency features, smoke/full configs, and tests |

## Experiment Phase Map

| Phase | Experiment Scope | Code Version | Artifact Location |
|---|---|---|---|
| Phase 0 | Dataset/config contract and news-covered setup | `finxplore/phase2-encoder-code` after rerun, or historical local artifacts before checkpoint | `data/processed/news_covered_18_5/` |
| Phase 1 | P0 baseline and negative controls: `01-14` | Historical local results; rerun on `finxplore/phase2-encoder-code` for formal claims | `results/01_*` to `results/14_*` |
| Phase 2 | Coverage-aware candidate event encoder implementation | `finxplore/phase2-encoder-code` | `configs/p1_coverage_candidate_event_encoder*.yaml` |
| Phase 3 | Encoder experiments: deterministic features, coverage encoder, parameter-matched MLP | Run from `finxplore/phase2-encoder-code` | `results/20_*` to `results/24_*` |
| Phase 2.5 | Coverage-FiLM candidate event encoder | `finxplore/phase2.5-coverage-film` | `results/18_*`, `results/25_*` |
| Phase 2.6 | FiLM DQN-only protocol repair | New branch from phase2.5 checkpoint | `results/26_*` |
| Risk Gate | Risk-control diagnostics | Separate branch only; not part of current encoder mainline | `results/07_*`, `results/08_*` as diagnostic only |

## Next Commit Policy

Use one commit per phase-level change:

1. `chore(finxplore): checkpoint phase2 encoder baseline`
2. `exp(finxplore): add phase3 encoder result summaries`
3. `docs(finxplore): record phase3 case study findings`
4. `feat(finxplore): add coverage film encoder experiment`
5. `fix(finxplore): isolate film encoder to dqn candidate state`

Before every new full experiment run:

```powershell
git status --short
git tag --list "finxplore/*"
```

After each phase finishes, create or move forward a new tag only after tests pass and the result table is written.
