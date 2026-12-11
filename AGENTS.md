# Repository Guidelines for Agents

## Overview

`ursabits-tools` (`https://tools.ursabits.dev`) is a bilingual (EN / ZH) static MLSys & AI infrastructure workbench built on Vite 6, React 19, TypeScript 5.8, Tailwind CSS v4, self-hosted KaTeX, and Vitest. It ships 53 models, 33 accelerators, and 52 interconnect/storage tiers across four tabs: Model & KV, Hardware Atlas, Bandwidth & Collectives, and Roofline.

## Commands & Verification

- Package manager: `pnpm` (`packageManager` pinned in `package.json`; Node `>= 22` pinned in `.node-version`).
- Dev / preview servers: `pnpm dev` / `pnpm preview` (do not leave background dev or preview servers running after verification).
- Before finishing code, data, or copy changes, run:

```bash
pnpm format && pnpm lint && pnpm test && pnpm build
```

- CI enforces `pnpm test`, `pnpm lint`, `pnpm format:check`, and `pnpm build` (`tsc -b && vite build`, emitting static assets to `dist/`).

## Architecture & MLSys Conventions

- **Pure math in `src/core/`**: keep all weight, KV cache, bandwidth/collective, Roofline, HuggingFace `config.json` parser, and report calculations in `src/core/`. UI components under `src/components/` must consume `core/` helpers rather than duplicating formulas.
- **Verified datasets (`src/data/`)**: verify `models.ts`, `gpus.ts`, and `interconnects.ts` entries against primary sources (HuggingFace `config.json`, safetensors sizes, vendor datasheets). Mark unverified or estimated entries with `specStatus: "preview"`. Never report 2:4 sparse TFLOPS as dense compute — set `fp4SparseTflops` / `fp8SparseTflops` explicitly whenever 2:4 sparsity does not double those precisions.
- **Strict unit discipline**: distinguish binary capacity (`GiB`, `1024^3`) from decimal bandwidth and transfer rates (`GB/s`, `TB/s`, `10^9` / `10^12`), and always keep unidirectional vs bidirectional interconnect bandwidth explicit.
- **Local assets & strict CSP**: never hotlink external image, font, or CSS CDNs. Fonts (`Google Sans Code` latin/latin-ext/math subsets, lazy-loaded `LXGW WenKai` for ZH) and KaTeX are self-hosted and must comply with the strict CSP in `public/_headers` (`script-src 'self'`, `font-src 'self'`).
- **Bilingual i18n**: maintain full EN and ZH parity in `src/i18n/locales.ts` with concise, natural Chinese phrasing rather than literal translations, and avoid hardcoded UI copy in components.
- **Tests & invariants**: keep `src/core/__tests__/` (including `dataIntegrity.test.ts` and `DEFAULT_WORKBENCH_STATE` alignment) updated whenever adding or modifying models, GPUs, interconnects, or formulas.

## Git Commit Conventions

- Follow **Conventional Commits**: `<type>(<optional-scope>): <short description>` (e.g. `feat(models): add qwen3.5 hybrid family`, `fix(roofline): cap sparse attention decode kv reads`, `chore: add agents guide and gitignore comments`).
- Allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`, `ci`.
- **Single-line subject only**: concise, lowercase imperative, no trailing period.
- **No commit body**: never add multi-line descriptions, explanations, or bullet lists below the subject line.
- **No trailers**: never include `Co-Authored-By`, `Signed-off-by`, or any AI/tool attribution trailers.
