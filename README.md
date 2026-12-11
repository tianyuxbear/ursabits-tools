# UrsaBits Tools (`tools.ursabits.dev`)

First-principles bilingual (EN / 中文) MLSys & LLM systems workbench paired with [ursabits.dev](https://ursabits.dev).

## Modules

1. **Model & KV (53 Models)** — Static weights across BF16 / FP8 / MXFP8 / NVFP4 / MXFP4 / INT4 with microscaling metadata, conditional-memory host offloading (Engram / PLE), TP vs DP-Attn + EP parallelism, per-token active parameters, MoE decode weight-traffic saturation (`E_hit(B)`), KV Cache & fixed recurrent state across GQA / CSA-HCA / MLA / CED / Hybrid KDA·GDN·Mamba / Asymmetric SWA architectures, local HuggingFace `config.json` importer, and HBM capacity reverse-solver.
2. **Hardware Atlas (33 Accelerators)** — Strict dense vs 2:4 sparse / adaptive peak compute (FP4 / FP8 / BF16), HBM4 / HBM3e / GDDR7 capacity & bandwidth, L2 / SRAM per SM, Ops:Byte Roofline ridge points, scale-up domains, and on-demand 2–4 card side-by-side comparison.
3. **Bandwidth Hierarchy (52 Interconnects)** — Unified log-scale bandwidth & latency ladder from on-chip SRAM and HBM4 to NVLink 6 / UALink / UnifiedBus 2.0 / ICI, PCIe 4–7 / CXL 3, 1.6T IB/RoCE, and Gen4–6 NVMe, with active-GPU tier pinning, Uni/Bi & Nominal/Goodput toggles, 1-way payload transfer timer (`α + M/BW`), and NCCL/HCCL Collective Communication estimator (`algbw` vs `busbw` + EP All-to-All Top-k / Dispatch+Combine / DeepEP dedup).
4. **Roofline Workbench** — Interactive log-log hardware Roofline plot separating linear weight precision from FlashAttention precision, causal prefill & absorbed MLA decode modeling, optional TP AllReduce communication floor, theoretical TTFT/TPOT/throughput bounds, keyboard-accessible batch scaling sweep, and shared-axis Prefix KV Offload vs Prefill Recompute breakeven with TTFB latency.

## Local Development

```bash
pnpm install
pnpm dev
```

## Verification

```bash
pnpm test
pnpm lint
pnpm format:check
pnpm build
```

## Cloudflare Pages Deployment

- Build command: `pnpm build`
- Output directory: `dist`
- Custom domain: `tools.ursabits.dev`
