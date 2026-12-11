import { describe, expect, it } from "vitest";
import {
  calculateKvCache,
  computeClusterHbmSummary,
  solveMaxKvCapacity,
} from "../kvCache";
import { GIB, MIB } from "../format";
import { getGpuById } from "../../data/gpus";
import { getModelById } from "../../data/models";

describe("calculateKvCache (2026 architectures & physics)", () => {
  it("matches exact MLA formula for DeepSeek-V3 / R1 (576 elems/layer/token)", () => {
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const bf16 = calculateKvCache({
      model: dsv3,
      seqLen: 1024,
      batchSize: 1,
      kvPrecision: "bf16",
    });
    expect(bf16.effectiveBytesPerToken).toBe(61 * 576 * 2);
    expect(bf16.marginalBytesPerToken).toBe(61 * 576 * 2);
    expect(bf16.isReplicatedAcrossTp).toBe(false);
    expect(bf16.tpExceedsQueryHeads).toBe(false);

    const tp8 = calculateKvCache({
      model: dsv3,
      seqLen: 1024,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 8,
    });
    expect(tp8.isReplicatedAcrossTp).toBe(true);
    expect(tp8.perGpuBytes).toBe(bf16.perGpuBytes);
  });

  it("models CSA+HCA (DeepSeek-V4 Pro) and CED+CSA2 (DeepSeek-V4.1 Flash) compressed KV", () => {
    const v4Pro = getModelById("deepseek-v4-pro")!;
    const v41 = getModelById("deepseek-v4.1-flash")!;

    const proFp8 = calculateKvCache({
      model: v4Pro,
      seqLen: 8192,
      batchSize: 1,
      kvPrecision: "fp8",
    });
    expect(proFp8.marginalBytesPerToken).toBe(3480);
    expect(proFp8.isReplicatedAcrossTp).toBe(false);
    const proTp8 = calculateKvCache({
      model: v4Pro,
      seqLen: 8192,
      batchSize: 1,
      kvPrecision: "fp8",
      tpDegree: 8,
    });
    expect(proTp8.isReplicatedAcrossTp).toBe(true);

    const v41Fp8 = calculateKvCache({
      model: v41,
      seqLen: 8192,
      batchSize: 1,
      kvPrecision: "fp8",
    });
    const v41Int4 = calculateKvCache({
      model: v41,
      seqLen: 8192,
      batchSize: 1,
      kvPrecision: "int4",
    });
    expect(v41Fp8.effectiveBytesPerToken).toBe(1780);
    expect(v41Int4.effectiveBytesPerToken).toBe(890);
  });

  it("shards KDA linear state across TP while replicating MLA latent on Kimi-K3, and supports FP32 vs BF16 state", () => {
    const k3 = getModelById("kimi-k3")!;
    const fp32 = calculateKvCache({
      model: k3,
      seqLen: 16384,
      batchSize: 64,
      kvPrecision: "fp8",
      tpDegree: 8,
      statePrecision: "fp32",
      pagedOverheadPct: 0,
    });
    const bf16 = calculateKvCache({
      model: k3,
      seqLen: 16384,
      batchSize: 64,
      kvPrecision: "fp8",
      tpDegree: 8,
      statePrecision: "bf16",
      pagedOverheadPct: 0,
    });

    expect(fp32.marginalBytesPerToken).toBe(24 * 576 * 1);
    expect(fp32.isReplicatedAcrossTp).toBe(true);
    // MLA part is replicated across TP=8; KDA 96 linear heads shard 8-way across TP=8
    expect(fp32.variableKvPerGpuBytes).toBe(fp32.variableKvBatchBytes);
    expect(fp32.fixedStatePerGpuBytes).toBeCloseTo(fp32.fixedStateBatchBytes / 8, 2);
    // FP32 recurrent state (4B) is larger than BF16 (2B) (almost 2x, slightly less due to BF16 Conv1D state)
    expect(fp32.fixedStateBytesPerSequence).toBeGreaterThan(
      bf16.fixedStateBytesPerSequence * 1.9
    );
  });

  it("shards hybrid-linear GDN/Mamba-2 recurrent state by linearNumHeads independently of numKvHeads", () => {
    const q4 = getModelById("qwen4-35b-a3b")!;
    const res = calculateKvCache({
      model: q4,
      seqLen: 65536,
      batchSize: 16,
      kvPrecision: "bf16",
      tpDegree: 8,
      statePrecision: "fp32",
      pagedOverheadPct: 0,
    });
    // 10 full attention layers × 2 KV heads × head_dim=256 × 2 (K,V) × 2B (BF16)
    expect(res.marginalBytesPerToken).toBe(2 * 10 * 2 * 256 * 2);
    // Variable GQA KV caps TP sharding at numKvHeads = 2
    expect(res.variableKvPerGpuBytes).toBeCloseTo(res.variableKvBatchBytes / 2, 2);
    // Fixed GDN state (32 value heads) shards full 8-way across TP=8
    expect(res.fixedStatePerGpuBytes).toBeCloseTo(res.fixedStateBatchBytes / 8, 2);
  });

  it("applies PagedAttention overhead ONLY to variable paged KV, never fixed recurrent state", () => {
    const ultra = getModelById("nemotron-3-ultra")!;
    const noPaged = calculateKvCache({
      model: ultra,
      seqLen: 4096,
      batchSize: 8,
      kvPrecision: "fp8",
      pagedOverheadPct: 0,
    });
    const withPaged = calculateKvCache({
      model: ultra,
      seqLen: 4096,
      batchSize: 8,
      kvPrecision: "fp8",
      pagedOverheadPct: 10,
    });
    expect(withPaged.fixedStateBatchBytes).toBe(noPaged.fixedStateBatchBytes);
    expect(withPaged.variableKvBatchBytes).toBeCloseTo(
      noPaged.variableKvBatchBytes * 1.1,
      2
    );
  });

  it("models Gemma-4 asymmetric Dual SWA (K=V global, global_head_dim=512, E4B shared KV) and exact prefix reuse flush", () => {
    const gemma31 = getModelById("gemma-4-31b")!;
    // 10 global layers: K=V (factor 1) × 4 KV heads × 512 dim × 2B = 40,960 B/tok
    // 50 local SWA layers: 2 × 16 KV heads × 256 dim × 2B = 819,200 B/tok
    const atWindow = calculateKvCache({
      model: gemma31,
      seqLen: 1024,
      batchSize: 1,
      kvPrecision: "bf16",
    });
    const underWindow = calculateKvCache({
      model: gemma31,
      seqLen: 512,
      batchSize: 1,
      kvPrecision: "bf16",
    });
    // At seqLen === window (1024), next token evicts oldest SWA token -> marginal is global only
    expect(atWindow.marginalBytesPerToken).toBe(10 * 1 * 4 * 512 * 2);
    expect(underWindow.marginalBytesPerToken).toBe(
      10 * 1 * 4 * 512 * 2 + 50 * 2 * 16 * 256 * 2
    );

    // Asymmetric TP=8 sharding: global (4 KV heads) shards 4-way, local SWA (16 KV heads) shards 8-way
    const tp8 = calculateKvCache({
      model: gemma31,
      seqLen: 4096,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 8,
    });
    const expectedGlobal = 10 * 1 * 4 * 512 * 2 * 4096;
    const expectedSwa = 50 * 2 * 16 * 256 * 2 * 1024;
    expect(tp8.perGpuBytes).toBeCloseTo(expectedGlobal / 4 + expectedSwa / 8, 2);

    // Exact SWA prefix reuse: S=4096, W=1024, reuse=0.75 => unique suffix = 1024 >= W => 0 SWA tokens shared!
    const reuse75 = calculateKvCache({
      model: gemma31,
      seqLen: 4096,
      batchSize: 64,
      kvPrecision: "bf16",
      prefixReuseRatio: 0.75,
    });
    const expectedGlobalBatch = 10 * 1 * 4 * 512 * 2 * (3072 + 64 * 1024);
    const expectedSwaBatch = 64 * expectedSwa;
    expect(reuse75.totalBatchBytes).toBeCloseTo(
      expectedGlobalBatch + expectedSwaBatch,
      2
    );

    // Gemma-4-E4B: 42 layers - 18 kvSharedLayers = 24 KV-storing layers (4 global + 20 SWA)
    const e4b = getModelById("gemma-4-e4b")!;
    const e4bRes = calculateKvCache({
      model: e4b,
      seqLen: 4096,
      batchSize: 1,
      kvPrecision: "bf16",
    });
    expect(e4bRes.marginalBytesPerToken).toBe(4 * 2 * 2 * 512 * 2);
  });

  it("supports DP-Attention + EP mode splitting MLA KV across DP replicas", () => {
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const tp8 = calculateKvCache({
      model: dsv3,
      seqLen: 65536,
      batchSize: 128,
      kvPrecision: "fp8",
      tpDegree: 8,
      parallelismMode: "tp",
    });
    const dp8 = calculateKvCache({
      model: dsv3,
      seqLen: 65536,
      batchSize: 128,
      kvPrecision: "fp8",
      tpDegree: 8,
      parallelismMode: "dp-ep",
    });
    expect(tp8.isReplicatedAcrossTp).toBe(true);
    expect(dp8.isReplicatedAcrossTp).toBe(false);
    expect(dp8.effectiveDp).toBe(8);
    expect(dp8.effectiveTp).toBe(1);
    expect(dp8.perGpuBytes).toBeCloseTo(tp8.perGpuBytes / 8, 2);
  });

  it("uses exact integer head ceiling for non-divisible TP degrees", () => {
    const m25 = getModelById("minimax-m2.5")!; // 8 KV heads
    const tp3 = calculateKvCache({
      model: m25,
      seqLen: 1024,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 3,
    });
    // ceil(8 / 3) = 3 heads on the heaviest GPU -> 3/8 of total KV
    expect(tp3.perGpuBytes).toBeCloseTo((tp3.totalBatchBytes * 3) / 8, 2);
  });

  it("solveMaxKvCapacity handles fixed recurrent state, SWA, prefixReuse, insufficient budget, and NaN cleanly", () => {
    const qwen235 = getModelById("qwen3-235b-a22b")!;
    // 188 KiB/token BF16 -> 1024 tokens = 188 MiB/seq; TP=4 -> 47 MiB/GPU
    const solved = solveMaxKvCapacity(47 * MIB * 10, {
      model: qwen235,
      seqLen: 1024,
      kvPrecision: "bf16",
      tpDegree: 4,
    });
    expect(solved.maxConcurrentSequences).toBe(10);
    expect(solved.maxTotalTokens).toBe(10240);

    // Kimi-K3 with budget < 1 sequence fixed state must return 0 seqs AND 0 tokens!
    const k3 = getModelById("kimi-k3")!;
    const tiny = solveMaxKvCapacity(100 * MIB, {
      model: k3,
      seqLen: 1024,
      kvPrecision: "fp8",
      tpDegree: 1,
      statePrecision: "fp32",
    });
    expect(tiny.maxConcurrentSequences).toBe(0);
    expect(tiny.maxTotalTokens).toBe(0);

    // Kimi-K3 with 10 GiB budget: maxTotalTokens must equal maxConcurrentSequences * seqLen
    const tenG = solveMaxKvCapacity(10 * GIB, {
      model: k3,
      seqLen: 1024,
      kvPrecision: "fp8",
      tpDegree: 1,
      statePrecision: "fp32",
    });
    expect(tenG.maxConcurrentSequences).toBeGreaterThan(0);
    expect(tenG.maxTotalTokens).toBe(tenG.maxConcurrentSequences * 1024);

    // Prefix reuse increases maxConcurrentSequences cleanly
    const noReuse = solveMaxKvCapacity(10 * GIB, {
      model: qwen235,
      seqLen: 4096,
      kvPrecision: "fp8",
      tpDegree: 4,
      prefixReuseRatio: 0,
    });
    const reuse80 = solveMaxKvCapacity(10 * GIB, {
      model: qwen235,
      seqLen: 4096,
      kvPrecision: "fp8",
      tpDegree: 4,
      prefixReuseRatio: 0.8,
    });
    expect(reuse80.maxConcurrentSequences).toBeGreaterThan(
      noReuse.maxConcurrentSequences * 4
    );

    // Zero / negative / NaN guards
    expect(
      solveMaxKvCapacity(0, { model: qwen235, seqLen: 1024, kvPrecision: "bf16" })
    ).toEqual({ maxConcurrentSequences: 0, maxTotalTokens: 0 });
    expect(
      solveMaxKvCapacity(Number.NaN, {
        model: qwen235,
        seqLen: 1024,
        kvPrecision: "bf16",
      })
    ).toEqual({ maxConcurrentSequences: 0, maxTotalTokens: 0 });
  });

  it("computeClusterHbmSummary produces unified HBM fit metrics across ContextBar & Calculator", () => {
    const v4Pro = getModelById("deepseek-v4-pro")!;
    const gb300 = getGpuById("gb300-nvl72")!;
    const summary = computeClusterHbmSummary({
      model: v4Pro,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      batchSize: 16,
      seqLen: 16384,
      pagedOverheadPct: 4,
      parallelismMode: "tp",
    });
    expect(summary.perGpuHbmBytes).toBe(288 * GIB);
    expect(summary.fitsInHbm).toBe(true);
    expect(summary.totalPerGpuUsedBytes).toBeCloseTo(
      summary.weights.perGpuWeightBytes +
        summary.kv.perGpuBytes +
        summary.runtimeOverheadBytes,
      2
    );
    expect(summary.capacity.maxConcurrentSequences).toBeGreaterThan(100);
  });

  it("flags isReplicatedAcrossTp when TP > numKvHeads (GQA/SWA/Hybrid) and tpExceedsQueryHeads when TP > numAttentionHeads", () => {
    // Qwen3.5-397B (hybrid-linear, 2 KV heads) at TP=8 -> 4x KV replication
    const q35 = getModelById("qwen3.5-397b-a17b")!;
    const q35Tp2 = calculateKvCache({
      model: q35,
      seqLen: 4096,
      batchSize: 4,
      kvPrecision: "fp8",
      tpDegree: 2,
    });
    const q35Tp8 = calculateKvCache({
      model: q35,
      seqLen: 4096,
      batchSize: 4,
      kvPrecision: "fp8",
      tpDegree: 8,
    });
    expect(q35Tp2.isReplicatedAcrossTp).toBe(false);
    expect(q35Tp8.isReplicatedAcrossTp).toBe(true);
    expect(q35Tp8.tpExceedsQueryHeads).toBe(false);

    // Gemma-4-12B Unified (hybrid-swa, 8 SWA KV heads, 1 global KV head) at TP=8 -> global KV replicated
    const gemma12 = getModelById("gemma-4-12b-unified")!;
    const gemma12Tp8 = calculateKvCache({
      model: gemma12,
      seqLen: 4096,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 8,
    });
    expect(gemma12Tp8.isReplicatedAcrossTp).toBe(true);

    // Qwen3.8-2.4T (64 Q heads, 4 KV heads) at TP=72 -> tpExceedsQueryHeads = true
    const q38 = getModelById("qwen3.8-2.4t-a95b")!;
    const q38Tp72 = calculateKvCache({
      model: q38,
      seqLen: 4096,
      batchSize: 64,
      kvPrecision: "fp8",
      tpDegree: 72,
      parallelismMode: "tp",
    });
    expect(q38Tp72.isReplicatedAcrossTp).toBe(true);
    expect(q38Tp72.tpExceedsQueryHeads).toBe(true);
  });

  it("uses integer per-replica sizing in DP-EP mode (prevents false FITS and phantom capacity)", () => {
    // 1. Llama-4-Scout 10M context at B=1 on 8x H200 DP-EP: 1 seq (~250 GiB) CANNOT fit on 141 GiB H200!
    const scout = getModelById("llama-4-scout")!;
    const h200 = getGpuById("h200-sxm")!;
    const scoutDp = computeClusterHbmSummary({
      model: scout,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 1,
      seqLen: 10_485_760,
      parallelismMode: "dp-ep",
    });
    expect(scoutDp.fitsInHbm).toBe(false);
    expect(scoutDp.kv.perGpuBytes).toBeGreaterThan(240 * GIB);
    expect(scoutDp.capacity.maxConcurrentSequences).toBe(0);

    // 2. Qwen3.8-2.4T at B=64 on 72x GB300 DP-EP: worst-case GPU holds ceil(64/72)=1 full seq (not 64/72!)
    const q38 = getModelById("qwen3.8-2.4t-a95b")!;
    const gb300 = getGpuById("gb300-nvl72")!;
    const oneSeq = calculateKvCache({
      model: q38,
      seqLen: 65536,
      batchSize: 1,
      kvPrecision: "fp8",
      tpDegree: 1,
      pagedOverheadPct: 4,
    });
    const dp72 = computeClusterHbmSummary({
      model: q38,
      gpu: gb300,
      gpuCount: 72,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 64,
      seqLen: 65536,
      parallelismMode: "dp-ep",
      pagedOverheadPct: 4,
    });
    expect(dp72.kv.perGpuBytes).toBeCloseTo(oneSeq.perGpuBytes, 1);
    // Exact integer packing per replica: 51 seqs/GPU * 72 GPUs = 3,672 (never 3,726 from fractional packing!)
    expect(dp72.capacity.maxConcurrentSequences % 72).toBe(0);
    expect(dp72.capacity.maxConcurrentSequences).toBe(3672);

    // 3. Budget < 1 full sequence on DP-EP must ALWAYS yield 0 sequences
    const q35 = getModelById("qwen3.5-397b-a17b")!;
    const q35One = calculateKvCache({
      model: q35,
      seqLen: 131072,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
    });
    const halfCap = solveMaxKvCapacity(q35One.perGpuBytes * 0.5, {
      model: q35,
      seqLen: 131072,
      kvPrecision: "bf16",
      tpDegree: 8,
      parallelismMode: "dp-ep",
    });
    expect(halfCap.maxConcurrentSequences).toBe(0);
    expect(halfCap.maxTotalTokens).toBe(0);

    // 4. Explicit dpDegree + tpDegree > 1 in DP-EP mode
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const hybridDpTp = calculateKvCache({
      model: dsv3,
      seqLen: 8192,
      batchSize: 10,
      kvPrecision: "fp8",
      parallelismMode: "dp-ep",
      tpDegree: 2,
      dpDegree: 4,
    });
    expect(hybridDpTp.effectiveTp).toBe(2);
    expect(hybridDpTp.effectiveDp).toBe(4);
    expect(hybridDpTp.isReplicatedAcrossTp).toBe(true);
    // ceil(10 / 4) = 3 sequences on heaviest DP replica (replicated across intra-replica TP=2)
    expect(hybridDpTp.perGpuBytes).toBeCloseTo(3 * hybridDpTp.bytesPerSequenceRaw, 1);
  });

  it("handles SWA partial prefix overlap, mla-shared without kvCompressedElemsPerToken, and OOM summary", () => {
    const gemma31 = getModelById("gemma-4-31b")!;
    // S=2048, W=1024, reuse=0.75 => uniqueSuffix = 512 < W => sharedSwaTokens = 512 > 0!
    const partialOverlap = calculateKvCache({
      model: gemma31,
      seqLen: 2048,
      batchSize: 8,
      kvPrecision: "bf16",
      prefixReuseRatio: 0.75,
    });
    const noReuse = calculateKvCache({
      model: gemma31,
      seqLen: 2048,
      batchSize: 8,
      kvPrecision: "bf16",
      prefixReuseRatio: 0,
    });
    expect(partialOverlap.totalBatchBytes).toBeLessThan(noReuse.totalBatchBytes * 0.6);

    // mla-shared without kvCompressedElemsPerToken falls back to mlaLayers * (d_c + d_R)
    const v41 = getModelById("deepseek-v4.1-flash")!;
    const syntheticMlaShared = {
      ...v41,
      kvCompressedElemsPerToken: undefined,
      kvLoraRank: 512,
      qkRopeHeadDim: 64,
      mlaLayers: 20,
    };
    const mlaSharedRes = calculateKvCache({
      model: syntheticMlaShared,
      seqLen: 1024,
      batchSize: 1,
      kvPrecision: "fp8",
    });
    expect(mlaSharedRes.marginalBytesPerToken).toBe(20 * (512 + 64));

    // OOM summary sets fitsInHbm=false and kvBudgetPerGpuBytes=0
    const q38 = getModelById("qwen3.8-2.4t-a95b")!;
    const b200 = getGpuById("b200-sxm")!;
    const oom = computeClusterHbmSummary({
      model: q38,
      gpu: b200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 64,
      seqLen: 65536,
    });
    expect(oom.fitsInHbm).toBe(false);
    expect(oom.kvBudgetPerGpuBytes).toBe(0);
    expect(oom.capacity.maxConcurrentSequences).toBe(0);
  });
});
