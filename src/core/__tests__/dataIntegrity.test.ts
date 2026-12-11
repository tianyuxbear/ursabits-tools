import { describe, expect, it } from "vitest";
import { MODELS } from "../../data/models";
import { GPUS } from "../../data/gpus";
import { BANDWIDTH_ENTRIES } from "../../data/interconnects";
import { calculateKvCache, solveMaxKvCapacity } from "../kvCache";
import { calculateWeightsAndActivations } from "../modelParams";
import { analyzeInferenceRoofline, getGpuComputeAndRidge } from "../roofline";
import { DEFAULT_WORKBENCH_STATE } from "../urlState";
import { GIB } from "../format";

describe("dataset integrity & cross-core mathematical invariants", () => {
  it("default workbench model, GPU IDs, and native precision align with datasets", () => {
    const defaultModel = MODELS.find(m => m.id === DEFAULT_WORKBENCH_STATE.modelId);
    expect(defaultModel).toBeDefined();
    expect(DEFAULT_WORKBENCH_STATE.weightPrecision).toBe(defaultModel!.nativePrecision);
    expect(GPUS.some(g => g.id === DEFAULT_WORKBENCH_STATE.gpuId)).toBe(true);
    expect(MODELS.length).toBe(53);
    expect(GPUS.length).toBe(33);
    expect(BANDWIDTH_ENTRIES.length).toBe(52);
    expect(GPUS.some(g => g.id === "h20-sxm-141g")).toBe(true);
    expect(BANDWIDTH_ENTRIES.some(e => e.id === "hbm2e-ascend-910c")).toBe(true);
    expect(BANDWIDTH_ENTRIES.some(e => e.id === "hbm2e-a100")).toBe(true);
    const tpuV7 = GPUS.find(g => g.id === "tpu-v7-ironwood")!;
    const tpuV7Hbm = BANDWIDTH_ENTRIES.find(e => e.id === "hbm3e-tpu-v7")!;
    expect(tpuV7Hbm.bwUniGbs).toBe(tpuV7.memoryBandwidthTbs * 1000);
  });

  it("spot-checks exact KV cache and PLE offload invariants for expanded 2025-2026 models", () => {
    const byId = (id: string) => {
      const found = MODELS.find(m => m.id === id);
      expect(found, `missing model ${id}`).toBeDefined();
      return found!;
    };

    // 1. Qwen4-35B-A3B: 55.5B total = 35B MoE backbone + 20.5B offloadable N-gram PLE
    const qwen4 = byId("qwen4-35b-a3b");
    const qwen4Offload = calculateWeightsAndActivations({
      model: qwen4,
      weightPrecision: "bf16",
      batchSize: 1,
      gpuCount: 1,
      offloadConditionalMemory: true,
    });
    expect(qwen4Offload.offloadableParamsB).toBeCloseTo(20.5, 6);
    expect(qwen4Offload.hostOffloadedBytes).toBeCloseTo(20.5e9 * 2, -5);
    expect(qwen4Offload.gpuClusterWeightBytes).toBeCloseTo(35e9 * 2, -5);

    // 2. Gemma-4-E2B: 2.8B PLE offload + 20 shared-KV layers (3 cached global + 12 cached SWA -> 6 KiB/tok BF16 marginal KV)
    const gemmaE2b = byId("gemma-4-e2b");
    const gemmaE2bWeights = calculateWeightsAndActivations({
      model: gemmaE2b,
      weightPrecision: "bf16",
      batchSize: 1,
      gpuCount: 1,
      offloadConditionalMemory: true,
    });
    expect(gemmaE2bWeights.hostOffloadedBytes).toBeCloseTo(2.8e9 * 2, -5);
    expect(gemmaE2bWeights.gpuClusterWeightBytes).toBeCloseTo(2.3e9 * 2, -5);
    const gemmaE2bKv = calculateKvCache({
      model: gemmaE2b,
      seqLen: 32768,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
    });
    // 3 cached global layers * (2 * 1 * 512) * 2 B = 6,144 B/tok (6.0 KiB/tok)
    expect(gemmaE2bKv.marginalBytesPerToken).toBe(6144);

    // 3. Llama-4-Scout: 10M context iRoPE (12 global + 36 local 8K-chunked -> 48 KiB/tok BF16 marginal KV)
    const scout = byId("llama-4-scout");
    expect(scout.maxContext).toBe(10485760);
    const scoutKv = calculateKvCache({
      model: scout,
      seqLen: 10485760,
      batchSize: 1,
      kvPrecision: "fp8",
      tpDegree: 8,
    });
    // 12 global * 2 * 8 KV heads * 128 head_dim * 1 B = 24,576 B/tok FP8 (48 KiB/tok BF16)
    expect(scoutKv.marginalBytesPerToken).toBe(24576);
    expect(Number.isFinite(scoutKv.totalBatchBytes)).toBe(true);
    expect(scoutKv.totalBatchBytes).toBeGreaterThan(200 * GIB);

    // 4. MiniMax-M1: 70 Lightning linear layers (zero Conv1D) + 10 GQA layers (40 KiB/tok BF16 marginal KV)
    const m1 = byId("minimax-m1");
    const m1Kv = calculateKvCache({
      model: m1,
      seqLen: 65536,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
      statePrecision: "fp32",
    });
    expect(m1Kv.marginalBytesPerToken).toBe(10 * 2 * 8 * 128 * 2);
    expect(m1Kv.fixedStateBytesPerSequence).toBe(70 * (64 * 128 * 128 * 4));

    // 5. Kimi-Linear-48B-A3B: 7 MLA layers (d_c=512, d_R=64 unrotated NoPE MQA key -> 7.875 KiB/tok BF16) + 20 KDA layers with Conv1D
    const kimiLin = byId("kimi-linear-48b-a3b");
    const kimiLinKv = calculateKvCache({
      model: kimiLin,
      seqLen: 65536,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
      statePrecision: "fp32",
    });
    expect(kimiLinKv.marginalBytesPerToken).toBe(7 * (512 + 64) * 2);
    expect(kimiLinKv.fixedStateBytesPerSequence).toBe(
      20 * (32 * 128 * 128 * 4 + 3 * 3 * 32 * 128 * 2)
    );

    // 5b. GLM-5.3-Flash: 11 NoPE MLA layers (d_c=512, d_R=0 -> 11 KiB/tok BF16) + 34 KDA layers (64 heads + short Conv1D)
    const glm53 = byId("glm-5.3-flash");
    const glm53Kv = calculateKvCache({
      model: glm53,
      seqLen: 65536,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
      statePrecision: "fp32",
    });
    expect(glm53Kv.marginalBytesPerToken).toBe(11 * 512 * 2);
    expect(glm53Kv.fixedStateBytesPerSequence).toBe(
      34 * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2)
    );

    // 5c. Nemotron-H-56B: 54 Mamba-2 layers (256 heads × 64 × 256) + 10 GQA layers
    const nemH = byId("nemotron-h-56b");
    const nemHKv = calculateKvCache({
      model: nemH,
      seqLen: 8192,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
      statePrecision: "fp32",
    });
    expect(nemHKv.marginalBytesPerToken).toBe(10 * 2 * 8 * 128 * 2);
    expect(nemHKv.fixedStateBytesPerSequence).toBe(
      54 * (256 * 64 * 256 * 4 + (256 * 64 + 2 * 8 * 256) * 3 * 2)
    );

    // 6. GLM-4.7-Flash: asymmetric MLA (d_c=512, d_R=64, d_nope=192, d_v=256, 47L)
    const glm47 = byId("glm-4.7-flash");
    const glm47Kv = calculateKvCache({
      model: glm47,
      seqLen: 65536,
      batchSize: 1,
      kvPrecision: "bf16",
      tpDegree: 1,
    });
    expect(glm47Kv.marginalBytesPerToken).toBe(47 * (512 + 64) * 2);
    const refGpu = GPUS.find(g => g.id === "gb300-nvl72")!;
    const glm47Roof = analyzeInferenceRoofline({
      model: glm47,
      gpu: refGpu,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 32768,
    });
    expect(Number.isFinite(glm47Roof.ttftSeconds)).toBe(true);
    expect(glm47Roof.ttftSeconds).toBeGreaterThan(0);
  });

  it("all MODELS have unique IDs, valid architectural dimensions, and finite core outputs", () => {
    const ids = new Set<string>();
    const refGpu = GPUS.find(g => g.id === "gb300-nvl72")!;

    for (const m of MODELS) {
      expect(ids.has(m.id)).toBe(false);
      ids.add(m.id);

      expect(m.totalParamsB).toBeGreaterThan(0);
      expect(m.activeParamsB).toBeGreaterThan(0);
      expect(m.activeParamsB).toBeLessThanOrEqual(m.totalParamsB);
      expect(m.numLayers).toBeGreaterThan(0);
      expect(m.hiddenSize).toBeGreaterThan(0);
      expect(m.numAttentionHeads).toBeGreaterThan(0);
      expect(m.numKvHeads).toBeGreaterThan(0);
      expect(m.headDim).toBeGreaterThan(0);
      expect(m.maxContext).toBeGreaterThan(0);

      if (m.offloadableParamsB !== undefined) {
        expect(m.offloadableParamsB).toBeGreaterThan(0);
        expect(m.offloadableParamsB).toBeLessThan(m.totalParamsB);
      }
      if (m.loopActiveFlopsParamsB !== undefined) {
        expect(m.loopActiveFlopsParamsB).toBeGreaterThanOrEqual(m.activeParamsB);
      }
      if (m.isMoe) {
        expect(m.totalExperts).toBeGreaterThan(1);
        expect(m.activeExperts).toBeGreaterThan(0);
        expect(m.activeExperts!).toBeLessThan(m.totalExperts!);
      }

      const kv = calculateKvCache({
        model: m,
        seqLen: 16384,
        batchSize: 8,
        kvPrecision: "fp8",
        tpDegree: 8,
      });
      expect(Number.isFinite(kv.totalBatchBytes)).toBe(true);
      expect(kv.totalBatchBytes).toBeGreaterThan(0);
      expect(Number.isFinite(kv.perGpuBytes)).toBe(true);
      expect(kv.perGpuBytes).toBeGreaterThan(0);

      const cap = solveMaxKvCapacity(100 * GIB, {
        model: m,
        seqLen: 16384,
        kvPrecision: "fp8",
        tpDegree: 8,
      });
      expect(cap.maxTotalTokens).toBe(cap.maxConcurrentSequences * 16384);

      const w = calculateWeightsAndActivations({
        model: m,
        weightPrecision: m.nativePrecision,
        batchSize: 8,
        gpuCount: 8,
      });
      expect(Number.isFinite(w.totalWeightBytes)).toBe(true);
      expect(w.uniqueParamsReadAtBatchB).toBeLessThanOrEqual(m.totalParamsB + 1e-6);

      const roof = analyzeInferenceRoofline({
        model: m,
        gpu: refGpu,
        gpuCount: 8,
        weightPrecision: m.nativePrecision,
        kvPrecision: "fp8",
        batchSize: 8,
        promptLen: 16384,
      });
      expect(Number.isFinite(roof.ttftSeconds)).toBe(true);
      expect(roof.ttftSeconds).toBeGreaterThan(0);
      expect(Number.isFinite(roof.tpotMs)).toBe(true);
      expect(roof.tpotMs).toBeGreaterThan(0);
    }
  });

  it("all GPUS have unique IDs, consistent compute/bandwidth/sparsity specs, and valid ridge points", () => {
    const ids = new Set<string>();
    for (const g of GPUS) {
      expect(ids.has(g.id)).toBe(false);
      ids.add(g.id);

      expect(g.memoryGb).toBeGreaterThan(0);
      expect(g.memoryBandwidthTbs).toBeGreaterThan(0);
      expect(g.bf16Tflops).toBeGreaterThan(0);
      expect(g.tdpW).toBeGreaterThan(0);
      expect(g.scaleUpDomainMaxGpus).toBeGreaterThanOrEqual(1);

      if (g.fp8Tflops !== null) {
        expect(g.fp8Tflops).toBeGreaterThanOrEqual(g.bf16Tflops);
      }
      if (g.fp4Tflops !== null && g.fp8Tflops !== null) {
        expect(g.fp4Tflops).toBeGreaterThanOrEqual(g.fp8Tflops);
      }
      if (g.fp8SparseTflops != null && g.fp8Tflops !== null) {
        expect(g.fp8SparseTflops).toBeGreaterThanOrEqual(g.fp8Tflops);
      }
      if (g.fp4SparseTflops != null && g.fp4Tflops !== null) {
        expect(g.fp4SparseTflops).toBeGreaterThanOrEqual(g.fp4Tflops);
      }

      for (const prec of ["fp4", "fp8", "bf16", "fp32"] as const) {
        const dense = getGpuComputeAndRidge(g, prec, false);
        const sparse = getGpuComputeAndRidge(g, prec, true);
        expect(Number.isFinite(dense.ridgeOpsPerByte)).toBe(true);
        expect(dense.ridgeOpsPerByte).toBeGreaterThan(0);
        expect(sparse.peakTflops).toBeGreaterThanOrEqual(dense.peakTflops);
      }
    }
  });

  it("all BANDWIDTH_ENTRIES have unique IDs, valid duplex symmetry, goodput ratios, and positive latencyNs", () => {
    const ids = new Set<string>();
    for (const e of BANDWIDTH_ENTRIES) {
      expect(ids.has(e.id)).toBe(false);
      ids.add(e.id);

      expect(e.bwUniGbs).toBeGreaterThan(0);
      expect(e.effectiveRatio).toBeGreaterThan(0);
      expect(e.effectiveRatio).toBeLessThanOrEqual(1);
      expect(e.latencyNs).toBeGreaterThan(0);

      if (e.duplexMode === "shared") {
        expect(e.bwBiGbs).toBeCloseTo(e.bwUniGbs, 4);
      } else {
        expect(e.bwBiGbs).toBeCloseTo(e.bwUniGbs * 2, 1);
      }
    }
  });
});
