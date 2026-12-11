import { describe, expect, it } from "vitest";
import {
  calculateWeightsAndActivations,
  expectedUniqueExpertsHit,
  QUANT_SCALE_EXTRA_BYTES,
} from "../modelParams";
import { getModelById, type ModelSpec } from "../../data/models";

describe("calculateWeightsAndActivations (microscaling, PLE/Engram, Looped, DP-EP & MoE)", () => {
  it("computes exact FP8, MXFP8, NVFP4, MXFP4, and INT4 AWQ g=128 scale metadata sizes", () => {
    const v4 = getModelById("deepseek-v4-pro")!;
    const fp8 = calculateWeightsAndActivations({
      model: v4,
      weightPrecision: "fp8",
      batchSize: 1,
      includeQuantScaleOverhead: true,
    });
    const mxfp8 = calculateWeightsAndActivations({
      model: v4,
      weightPrecision: "mxfp8",
      batchSize: 1,
      includeQuantScaleOverhead: true,
    });
    const nvfp4 = calculateWeightsAndActivations({
      model: v4,
      weightPrecision: "nvfp4",
      batchSize: 1,
      includeQuantScaleOverhead: true,
    });
    const mxfp4 = calculateWeightsAndActivations({
      model: v4,
      weightPrecision: "mxfp4",
      batchSize: 1,
      includeQuantScaleOverhead: true,
    });
    const int4 = calculateWeightsAndActivations({
      model: v4,
      weightPrecision: "int4",
      batchSize: 1,
      includeQuantScaleOverhead: true,
    });

    expect(QUANT_SCALE_EXTRA_BYTES.fp8).toBeCloseTo(4 / 16384, 10);
    expect(QUANT_SCALE_EXTRA_BYTES.int4).toBeCloseTo(2.5 / 128, 10);
    expect(fp8.bytesPerParamEffective).toBeCloseTo(1 + 4 / 16384, 8);
    expect(mxfp8.bytesPerParamEffective).toBeCloseTo(1.03125, 6);
    expect(nvfp4.bytesPerParamEffective).toBeCloseTo(0.5625, 6);
    expect(mxfp4.bytesPerParamEffective).toBeCloseTo(0.53125, 6);
    expect(int4.bytesPerParamEffective).toBeCloseTo(0.5 + 2.5 / 128, 8);
    expect(nvfp4.totalWeightBytes).toBeCloseTo(1600e9 * 0.5625, -5);
  });

  it("handles offloadable conditional memory (PLE / Engram) for both non-MoE and MoE models", () => {
    // Non-MoE Gemma-4-E4B (8.0B total, 4.5B active, 3.5B PLE)
    const e4b = getModelById("gemma-4-e4b")!;
    const offloaded = calculateWeightsAndActivations({
      model: e4b,
      weightPrecision: "bf16",
      batchSize: 1,
      offloadConditionalMemory: true,
    });
    const resident = calculateWeightsAndActivations({
      model: e4b,
      weightPrecision: "bf16",
      batchSize: 1,
      offloadConditionalMemory: false,
    });

    // Decode HBM weight read streams ONLY 4.5B active params (not 8.0B!) regardless of host offload
    expect(offloaded.uniqueParamsReadAtBatchB).toBeCloseTo(4.5, 6);
    expect(resident.uniqueParamsReadAtBatchB).toBeCloseTo(4.5, 6);
    expect(offloaded.hostOffloadedBytes).toBeCloseTo(3.5e9 * 2, -3);
    expect(offloaded.perGpuWeightBytes).toBeCloseTo(4.5e9 * 2, -3);
    expect(resident.hostOffloadedBytes).toBe(0);
    expect(resident.perGpuWeightBytes).toBeCloseTo(8.0e9 * 2, -3);

    // MoE DeepSeek-V4.1 Flash (748B total = 552B MoE + 196B Engram, 16B active)
    const v41 = getModelById("deepseek-v4.1-flash")!;
    const v41Res = calculateWeightsAndActivations({
      model: v41,
      weightPrecision: "fp8",
      batchSize: 512,
      includeQuantScaleOverhead: false,
      offloadConditionalMemory: true,
    });
    expect(v41Res.hostOffloadedBytes).toBeCloseTo(196e9, -5);
    expect(v41Res.gpuClusterWeightBytes).toBeCloseTo(552e9, -5);
    // Even at huge batch B=512, MoE decode weight read converges to 552B (never streams 196B Engram table)
    expect(v41Res.uniqueParamsReadAtBatchB).toBeLessThanOrEqual(552.001);
    expect(v41Res.uniqueParamsReadAtBatchB).toBeGreaterThan(540);
  });

  it("honors loopActiveFlopsParamsB for looped transformers (Inkling 2 Mini)", () => {
    const mini = getModelById("inkling-2-mini")!;
    const b1 = calculateWeightsAndActivations({
      model: mini,
      weightPrecision: "bf16",
      batchSize: 1,
      includeQuantScaleOverhead: false,
    });
    // Unique weights read = 3.4B active, while compute FLOPs use 5.4B effective looped active params
    // and decode HBM weight read accounts for looped middle layers re-streamed from HBM (5.4B at B=1, >26.4B at B=64).
    expect(b1.uniqueParamsReadAtBatchB).toBeCloseTo(3.4, 3);
    expect(b1.effectiveActiveFlopsParamsB).toBeCloseTo(5.4, 3);
    expect(b1.decodeHbmWeightReadParamsB).toBeCloseTo(5.4, 3);
    expect(b1.linearFlopsPerToken).toBeCloseTo(2 * 5.4e9, -3);

    const b64 = calculateWeightsAndActivations({
      model: mini,
      weightPrecision: "bf16",
      batchSize: 64,
      includeQuantScaleOverhead: false,
    });
    expect(b64.uniqueParamsReadAtBatchB).toBeLessThanOrEqual(26.401);
    expect(b64.decodeHbmWeightReadParamsB).toBeGreaterThan(45);
  });

  it("uses realistic Host DRAM table precision (FP8 for quantized models, BF16 for unquantized) without corrupting GPU weight bytes", () => {
    const q4 = getModelById("qwen4-35b-a3b")!;
    const nvfp4Offload = calculateWeightsAndActivations({
      model: q4,
      weightPrecision: "nvfp4",
      batchSize: 1,
      includeQuantScaleOverhead: true,
      offloadConditionalMemory: true,
    });
    expect(nvfp4Offload.hostTablePrecision).toBe("fp8");
    expect(nvfp4Offload.hostOffloadedBytes).toBeCloseTo(20.5e9 * 1, -5);
    expect(nvfp4Offload.gpuClusterWeightBytes).toBeCloseTo(35e9 * 0.5625, -5);
    expect(nvfp4Offload.totalWeightBytes).toBeCloseTo(
      nvfp4Offload.gpuClusterWeightBytes + nvfp4Offload.hostOffloadedBytes,
      -3
    );

    const bf16Offload = calculateWeightsAndActivations({
      model: q4,
      weightPrecision: "bf16",
      batchSize: 1,
      offloadConditionalMemory: true,
    });
    expect(bf16Offload.hostTablePrecision).toBe("bf16");
    expect(bf16Offload.hostOffloadedBytes).toBeCloseTo(20.5e9 * 2, -5);
    expect(bf16Offload.gpuClusterWeightBytes).toBeCloseTo(35e9 * 2, -5);
  });

  it("covers DP-EP explicit tpDegree, dense models, resident offloadable memory, sharedExperts=0, and degenerate MoE", () => {
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const dpEpTp2 = calculateWeightsAndActivations({
      model: dsv3,
      weightPrecision: "fp8",
      batchSize: 16,
      includeQuantScaleOverhead: false,
      gpuCount: 8,
      parallelismMode: "dp-ep",
      tpDegree: 2,
    });
    expect(dpEpTp2.perGpuWeightBytes).toBeCloseTo(
      (dpEpTp2.sharedParamsB / 2 + dpEpTp2.routedExpertPoolParamsB / 8) * 1e9,
      -4
    );

    // Dense model under DP-EP replicates full weights on every DP GPU
    const q32 = getModelById("qwen3-32b")!;
    const denseDp = calculateWeightsAndActivations({
      model: q32,
      weightPrecision: "bf16",
      batchSize: 8,
      gpuCount: 4,
      parallelismMode: "dp-ep",
    });
    expect(denseDp.perGpuWeightBytes).toBeCloseTo(32.8e9 * 2, -4);
    expect(denseDp.clusterWeightBytesReadAtBatch).toBeCloseTo(4 * 32.8e9 * 2, -4);

    // DP-EP with offloadConditionalMemory=false replicates offloadable table per DP replica
    const v41 = getModelById("deepseek-v4.1-flash")!;
    const residentDp = calculateWeightsAndActivations({
      model: v41,
      weightPrecision: "fp8",
      batchSize: 8,
      includeQuantScaleOverhead: false,
      gpuCount: 8,
      parallelismMode: "dp-ep",
      offloadConditionalMemory: false,
    });
    expect(residentDp.hostOffloadedBytes).toBe(0);
    expect(residentDp.perGpuWeightBytes).toBeGreaterThan(200e9);

    // sharedExperts=0 model (Qwen3-30B-A3B) decomposes cleanly
    const q30 = getModelById("qwen3-30b-a3b")!;
    const q30Res = calculateWeightsAndActivations({
      model: q30,
      weightPrecision: "bf16",
      batchSize: 1,
    });
    expect(q30Res.sharedParamsB).toBeGreaterThan(0);
    expect(q30Res.uniqueParamsReadAtBatchB).toBeCloseTo(q30.activeParamsB, 3);

    // Degenerate MoE where totalExperts === activeExperts behaves like dense
    const degenMoe: ModelSpec = {
      ...q30,
      id: "degen-moe",
      totalExperts: 8,
      activeExperts: 8,
      activeParamsB: 30.5,
    };
    const degenRes = calculateWeightsAndActivations({
      model: degenMoe,
      weightPrecision: "bf16",
      batchSize: 4,
    });
    expect(degenRes.totalRoutedExperts).toBe(0);
    expect(degenRes.uniqueParamsReadAtBatchB).toBe(30.5);
  });

  it("satisfies exact MoE boundary conditions on Kimi-K3 (896E-16A) and models DP-EP vs TP weight layout", () => {
    const k3 = getModelById("kimi-k3")!;
    const b1 = calculateWeightsAndActivations({
      model: k3,
      weightPrecision: "fp8",
      batchSize: 1,
      includeQuantScaleOverhead: false,
    });
    expect(b1.expectedHitExperts).toBeCloseTo(16, 5);
    expect(b1.uniqueParamsReadAtBatchB).toBeCloseTo(104, 3);

    const b64 = calculateWeightsAndActivations({
      model: k3,
      weightPrecision: "fp8",
      batchSize: 64,
      includeQuantScaleOverhead: false,
    });
    expect(b64.expectedHitExperts).toBeGreaterThan(550);
    expect(b64.uniqueParamsReadAtBatchB).toBeGreaterThan(1800);
    expect(b64.uniqueParamsReadAtBatchB).toBeLessThan(2800);

    // DP-EP replicates sharedParamsB on every DP rank and shards routedExpertPoolParamsB across all GPUs
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const tp8 = calculateWeightsAndActivations({
      model: dsv3,
      weightPrecision: "fp8",
      batchSize: 64,
      includeQuantScaleOverhead: false,
      gpuCount: 8,
      parallelismMode: "tp",
    });
    const dpEp8 = calculateWeightsAndActivations({
      model: dsv3,
      weightPrecision: "fp8",
      batchSize: 64,
      includeQuantScaleOverhead: false,
      gpuCount: 8,
      parallelismMode: "dp-ep",
    });
    expect(tp8.perGpuWeightBytes).toBeCloseTo((671e9 * 1) / 8, -4);
    expect(dpEp8.perGpuWeightBytes).toBeCloseTo(
      (dpEp8.sharedParamsB + dpEp8.routedExpertPoolParamsB / 8) * 1e9,
      -4
    );
    expect(dpEp8.perGpuWeightBytes).toBeGreaterThan(tp8.perGpuWeightBytes);
  });

  it("clamps routedExpertPoolParamsB <= totalParamsB when activeParamsB < (k/E)*totalParamsB", () => {
    const weirdMoe: ModelSpec = {
      id: "weird-moe",
      name: "Weird MoE",
      family: "Custom",
      releaseYear: 2026,
      specStatus: "preview",
      architectureTag: "GQA · MoE",
      totalParamsB: 100,
      activeParamsB: 4,
      numLayers: 32,
      hiddenSize: 4096,
      numAttentionHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      maxContext: 32768,
      attentionType: "gqa",
      isMoe: true,
      totalExperts: 16,
      activeExperts: 1,
      nativePrecision: "bf16",
    };
    const res = calculateWeightsAndActivations({
      model: weirdMoe,
      weightPrecision: "bf16",
      batchSize: 1024,
    });
    expect(res.routedExpertPoolParamsB).toBeLessThanOrEqual(100);
    expect(res.sharedParamsB).toBeGreaterThanOrEqual(0);
    expect(res.uniqueParamsReadAtBatchB).toBeLessThanOrEqual(100);
  });

  it("keeps dense model read params constant regardless of batch size", () => {
    const gemma31 = getModelById("gemma-4-31b")!;
    const b1 = calculateWeightsAndActivations({
      model: gemma31,
      weightPrecision: "bf16",
      batchSize: 1,
    });
    const b64 = calculateWeightsAndActivations({
      model: gemma31,
      weightPrecision: "bf16",
      batchSize: 64,
    });
    expect(b1.uniqueParamsReadAtBatchB).toBe(31);
    expect(b64.uniqueParamsReadAtBatchB).toBe(31);
    expect(b64.linearFlopsAtBatch).toBeCloseTo(64 * b1.linearFlopsAtBatch, 0);
  });

  it("computes expectedUniqueExpertsHit accurately and guards invalid inputs", () => {
    expect(expectedUniqueExpertsHit(8, 2, 1)).toBeCloseTo(2, 6);
    expect(expectedUniqueExpertsHit(8, 2, 2)).toBeCloseTo(8 * (1 - 0.75 * 0.75), 6);
    expect(expectedUniqueExpertsHit(0, 2, 4)).toBe(0);
    expect(expectedUniqueExpertsHit(8, Number.NaN, 4)).toBe(0);
  });
});
