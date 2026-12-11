import { describe, expect, it } from "vitest";
import {
  analyzeInferenceRoofline,
  analyzeSingleSeqPrefill,
  getEffectiveGpuPeakTflops,
  getGpuComputeAndRidge,
  mapKvToAttentionPrecision,
  mapWeightToComputePrecision,
} from "../roofline";
import { getGpuById } from "../../data/gpus";
import { getModelById } from "../../data/models";
import { calculateKvCache } from "../kvCache";
import { calculateWeightsAndActivations } from "../modelParams";

describe("roofline analysis (causal FLOPs, MLA absorption, precision separation & sparsity)", () => {
  it("computes accurate dense & explicit sparse FP4/FP8/BF16 ridge points", () => {
    const gb300 = getGpuById("gb300-nvl72")!;
    const b300 = getGpuById("b300-sxm")!;
    const rubin = getGpuById("rubin-vr200")!;
    const h200 = getGpuById("h200-sxm")!;
    const ascend950dt = getGpuById("ascend-950dt")!;

    expect(getGpuComputeAndRidge(gb300, "fp4").ridgeOpsPerByte).toBeCloseTo(1875, 1);
    expect(getGpuComputeAndRidge(b300, "fp4").ridgeOpsPerByte).toBeCloseTo(1687.5, 1);
    expect(getGpuComputeAndRidge(rubin, "fp4").ridgeOpsPerByte).toBeCloseTo(
      35000 / 22.0,
      1
    );
    expect(getGpuComputeAndRidge(h200, "bf16").ridgeOpsPerByte).toBeCloseTo(206.15, 1);
    expect(getGpuComputeAndRidge(ascend950dt, "fp4").ridgeOpsPerByte).toBeCloseTo(
      2007 / 4.0,
      2
    );

    // Explicit non-2x fp4SparseTflops honored (never falsely doubling 15->30 PF or 35->70 PF!)
    expect(getGpuComputeAndRidge(gb300, "fp4", true).peakTflops).toBe(20000);
    expect(getGpuComputeAndRidge(b300, "fp4", true).peakTflops).toBe(18000);
    expect(getGpuComputeAndRidge(rubin, "fp4", true).peakTflops).toBe(50000);
    // Standard 2:4 sparse doubling on GB200 (10 PF -> 20 PF)
    const gb200 = getGpuById("gb200-nvl72")!;
    expect(getGpuComputeAndRidge(gb200, "fp4", true).peakTflops).toBe(20000);
    // Non-sparse hardware stays dense
    expect(getGpuComputeAndRidge(ascend950dt, "fp4", true).peakTflops).toBe(2007);
  });

  it("handles FP4->FP8->BF16 and TPU FP32 fallbacks cleanly", () => {
    const tpuV7 = getGpuById("tpu-v7-ironwood")!;
    const info = getGpuComputeAndRidge(tpuV7, "fp4");
    expect(info.effectiveComputePrecision).toBe("fp8");
    expect(info.fallbackFrom).toBe("fp4");
    expect(info.peakTflops).toBe(4614);

    // TPU has null fp32Tflops -> falls back to BF16
    const tpuFp32 = getGpuComputeAndRidge(tpuV7, "fp32");
    expect(tpuFp32.effectiveComputePrecision).toBe("bf16");
    expect(tpuFp32.fallbackFrom).toBe("fp32");
    expect(getEffectiveGpuPeakTflops(tpuV7, "fp32")).toBeNull();

    // A100 double fallback FP4 -> BF16
    const a100 = getGpuById("a100-sxm-80g")!;
    const a100Fp4 = getGpuComputeAndRidge(a100, "fp4");
    expect(a100Fp4.effectiveComputePrecision).toBe("bf16");
    expect(a100Fp4.fallbackFrom).toBe("fp4");
    expect(a100Fp4.peakTflops).toBe(312);
  });

  it("maps INT4 (W4A16) to BF16 Tensor Cores and separates attention precision from NVFP4 weights", () => {
    expect(mapWeightToComputePrecision("int4")).toBe("bf16");
    expect(mapWeightToComputePrecision("nvfp4")).toBe("fp4");
    expect(mapWeightToComputePrecision("mxfp4")).toBe("fp4");
    expect(mapWeightToComputePrecision("fp8")).toBe("fp8");
    expect(mapWeightToComputePrecision("fp32")).toBe("fp32");
    expect(mapKvToAttentionPrecision("bf16")).toBe("bf16");
    expect(mapKvToAttentionPrecision("fp8")).toBe("fp8");
    expect(mapKvToAttentionPrecision("int4")).toBe("bf16");

    const dsv3 = getModelById("deepseek-v3-r1")!;
    const gb300 = getGpuById("gb300-nvl72")!;

    // DeepSeek-V3 NVFP4 weights + BF16 KV vs FP8 KV at long context (attention-dominated prefill)
    const prefillBf16Kv = analyzeSingleSeqPrefill({
      model: dsv3,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "nvfp4",
      kvPrecision: "bf16",
      promptLen: 131072,
    });
    const prefillFp8Kv = analyzeSingleSeqPrefill({
      model: dsv3,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      promptLen: 131072,
    });
    expect(prefillBf16Kv.ridge.effectiveComputePrecision).toBe("fp4");
    expect(prefillBf16Kv.attnRidge.effectiveComputePrecision).toBe("bf16");
    expect(prefillFp8Kv.attnRidge.effectiveComputePrecision).toBe("fp8");
    // BF16 attention (20 PF cluster) takes ~2x longer than FP8 attention (40 PF cluster)
    expect(prefillBf16Kv.ttftSeconds).toBeGreaterThan(prefillFp8Kv.ttftSeconds * 1.7);
  });

  it("uses exact causal 2*L*B*S^2*D prefill FLOPs and MLA d_qk=192 / d_v=128", () => {
    const qwen235 = getModelById("qwen3-235b-a22b")!;
    const h200 = getGpuById("h200-sxm")!;
    const S = 131072;
    const qRes = analyzeSingleSeqPrefill({
      model: qwen235,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      promptLen: S,
    });
    // Exact causal GQA attention: 2 * 94 * S^2 * (64 * 128)
    expect(qRes.prefill.attnFlops).toBeCloseTo(2 * 94 * S * S * 64 * 128, -6);

    const dsv3 = getModelById("deepseek-v3-r1")!;
    const dsRes = analyzeSingleSeqPrefill({
      model: dsv3,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      promptLen: S,
    });
    // Exact causal MLA prefill: 61 * S^2 * 128 * (128 + 64 + 128) = 61 * S^2 * 128 * 320
    expect(dsRes.prefill.attnFlops).toBeCloseTo(61 * S * S * 128 * 320, -6);
  });

  it("captures MLA decode matrix absorption (4.25x higher FLOPs -> compute-bound on H20)", () => {
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const h20 = getGpuById("h20-sxm")!;
    const res = analyzeInferenceRoofline({
      model: dsv3,
      gpu: h20,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 128,
      promptLen: 131072,
      parallelismMode: "dp-ep",
    });
    // Exact absorbed MLA decode attention: 2 * 128 * 61 * 131072 * 128 * (2*512 + 64)
    expect(res.decode.attnFlops).toBeCloseTo(2 * 128 * 61 * 131072 * 128 * 1088, -6);
    // H20 FP8 ridge is 74 Ops/B -> absorbed MLA decode at B=128, S=128K is strictly compute-bound!
    expect(res.decode.bound).toBe("compute");
    expect(res.decode.arithmeticIntensity).toBeGreaterThan(150);
  });

  it("accounts for TP-replicated MLA KV traffic vs DP-EP sharded KV traffic and hybrid 2x state R+W", () => {
    const dsv3 = getModelById("deepseek-v3-r1")!;
    const h200 = getGpuById("h200-sxm")!;
    const tp8 = analyzeInferenceRoofline({
      model: dsv3,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 64,
      promptLen: 65536,
      parallelismMode: "tp",
    });
    const dpEp8 = analyzeInferenceRoofline({
      model: dsv3,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 64,
      promptLen: 65536,
      parallelismMode: "dp-ep",
    });
    // Under TP=8, replicated MLA KV moves much more aggregate HBM traffic than DP-EP
    expect(tp8.decode.bytesMoved).toBeGreaterThan(dpEp8.decode.bytesMoved * 1.5);
    expect(tp8.tpotMs).toBeGreaterThan(dpEp8.tpotMs);

    // TP AllReduce communication floor strictly increases TPOT when enabled with TP > 1
    const withComm = analyzeInferenceRoofline({
      model: getModelById("qwen3-235b-a22b")!,
      gpu: getGpuById("gb300-nvl72")!,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 4096,
      parallelismMode: "tp",
      includeTpCommFloor: true,
    });
    const noComm = analyzeInferenceRoofline({
      model: getModelById("qwen3-235b-a22b")!,
      gpu: getGpuById("gb300-nvl72")!,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 4096,
      parallelismMode: "tp",
      includeTpCommFloor: false,
    });
    expect(withComm.decode.commTimeSeconds).toBeGreaterThan(0);
    expect(withComm.tpotMs).toBeGreaterThan(noComm.tpotMs);

    // Sub-block hybrid-linear models (Nemotron-3 Ultra: 12 Attn + 48 Mamba + 48 MoE = 108 blocks)
    // incur 1 AllReduce per sub-block (108), whereas fused hybrid-linear (Qwen4: 10+30=40) incur 2*L (80).
    const ultra = getModelById("nemotron-3-ultra")!;
    const qwen4 = getModelById("qwen4-35b-a3b")!;
    const gb300 = getGpuById("gb300-nvl72")!;
    const ultraComm = analyzeInferenceRoofline({
      model: ultra,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 4096,
      parallelismMode: "tp",
      includeTpCommFloor: true,
    });
    const qwen4Comm = analyzeInferenceRoofline({
      model: qwen4,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 4096,
      parallelismMode: "tp",
      includeTpCommFloor: true,
    });
    // At B=1 on NVLink 5 (latency-dominated, ~10.8 us/AR): 108 ARs ≈ 1.17 ms (not 216 ≈ 2.34 ms)
    expect(ultraComm.decode.commTimeSeconds).toBeGreaterThan(0.001);
    expect(ultraComm.decode.commTimeSeconds).toBeLessThan(0.0015);
    // 80 ARs on Qwen4 ≈ 0.86 ms -> ratio ultra/qwen4 ≈ 108/80 = 1.35 (not 216/80 = 2.70!)
    const ratio = ultraComm.decode.commTimeSeconds / qwen4Comm.decode.commTimeSeconds;
    expect(ratio).toBeGreaterThan(1.25);
    expect(ratio).toBeLessThan(1.5);
  });

  it("caps quadratic attention with dsaTopK on DeepSeek-V4 Pro & matches analyzeSingleSeqPrefill", () => {
    const v4 = getModelById("deepseek-v4-pro")!;
    const gb300 = getGpuById("gb300-nvl72")!;
    const full = analyzeInferenceRoofline({
      model: v4,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 131072,
    });
    const light = analyzeSingleSeqPrefill({
      model: v4,
      gpu: gb300,
      gpuCount: 8,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      promptLen: 131072,
    });
    expect(light.ttftSeconds).toBeCloseTo(full.ttftSeconds, 9);
    // With dsaTopK=1024, 128K prefill attention is O(S*1024), NOT O(S^2) -> well under 2 seconds on 8x GB300
    expect(full.ttftSeconds).toBeLessThan(2.0);
    expect(full.batchSweep).toHaveLength(10);
  });

  it("crops decode HBM KV read traffic by dsaTopK across GQA, MLA, Hybrid-MLA, and CSA-HCA sparse models", () => {
    const b200 = getGpuById("b200-sxm")!;
    for (const id of [
      "minimax-m3",
      "deepseek-v3.2",
      "kimi-k3.1-pro",
      "deepseek-v4-pro",
    ]) {
      const m = getModelById(id)!;
      const at16k = analyzeInferenceRoofline({
        model: m,
        gpu: b200,
        gpuCount: 8,
        weightPrecision: m.nativePrecision,
        kvPrecision: "fp8",
        batchSize: 32,
        promptLen: 16384,
        parallelismMode: "dp-ep",
      });
      const at131k = analyzeInferenceRoofline({
        model: m,
        gpu: b200,
        gpuCount: 8,
        weightPrecision: m.nativePrecision,
        kvPrecision: "fp8",
        batchSize: 32,
        promptLen: 131072,
        parallelismMode: "dp-ep",
      });
      // Both 16K and 131K exceed dsaTopK (1024/2048), so decode HBM read bytes & TPOT must be invariant!
      expect(at131k.decode.bytesMoved).toBeCloseTo(at16k.decode.bytesMoved, -3);
      expect(at131k.tpotMs).toBeCloseTo(at16k.tpotMs, 4);
    }
  });

  it("caps active DP replicas when B < DP (fixes 72x singleSeqPrefill bug on GB300 NVL72)", () => {
    const q38 = getModelById("qwen3.8-2.4t-a95b")!;
    const gb300 = getGpuById("gb300-nvl72")!;
    const singleDp72 = analyzeSingleSeqPrefill({
      model: q38,
      gpu: gb300,
      gpuCount: 72,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      promptLen: 65536,
      parallelismMode: "dp-ep",
    });
    const single1Gpu = analyzeSingleSeqPrefill({
      model: q38,
      gpu: gb300,
      gpuCount: 1,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      promptLen: 65536,
      parallelismMode: "tp",
    });
    // Single-sequence prefill in DP-EP runs on 1 active DP replica, NOT 72 GPUs in parallel!
    expect(singleDp72.ttftSeconds).toBeCloseTo(single1Gpu.ttftSeconds, 4);

    // At B=64 on 72x GB300 DP-EP, 64 active GPUs process 1 seq each -> same TTFT as 1 seq on 1 GPU
    const b64Dp72 = analyzeInferenceRoofline({
      model: q38,
      gpu: gb300,
      gpuCount: 72,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 64,
      promptLen: 65536,
      parallelismMode: "dp-ep",
    });
    expect(b64Dp72.ttftSeconds).toBeCloseTo(single1Gpu.ttftSeconds, 4);
  });

  it("honors explicit fp8SparseTflops on MI455X while still doubling FP8/BF16 on 2:4 GPUs", () => {
    const mi455 = getGpuById("mi450-mi455x")!;
    expect(getGpuComputeAndRidge(mi455, "fp4", true).peakTflops).toBe(40300);
    expect(getGpuComputeAndRidge(mi455, "fp8", true).peakTflops).toBe(20100);
    expect(getGpuComputeAndRidge(mi455, "bf16", true).peakTflops).toBe(10000);

    const h200 = getGpuById("h200-sxm")!;
    expect(getGpuComputeAndRidge(h200, "fp8", true).peakTflops).toBe(3958);
    expect(getGpuComputeAndRidge(h200, "bf16", true).peakTflops).toBe(1979);

    const a910c = getGpuById("ascend-910c")!;
    const a910cFp8 = getGpuComputeAndRidge(a910c, "fp8", false);
    expect(a910cFp8.effectiveComputePrecision).toBe("bf16");
    expect(a910cFp8.fallbackFrom).toBe("fp8");
    expect(a910cFp8.peakTflops).toBe(800);
  });

  it("scales looped transformer (Inkling 2 Mini) attention FLOPs, TP comm, and HBM reads by logicalLayers", () => {
    const mini = getModelById("inkling-2-mini")!;
    const unlooped = {
      ...mini,
      logicalLayers: mini.numLayers,
      loopActiveFlopsParamsB: undefined,
    };
    const h200 = getGpuById("h200-sxm")!;
    const loopedRes = analyzeInferenceRoofline({
      model: mini,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 16384,
      includeTpCommFloor: true,
    });
    const unloopedRes = analyzeInferenceRoofline({
      model: unlooped,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 16384,
      includeTpCommFloor: true,
    });
    expect(loopedRes.prefill.attnFlops).toBeCloseTo(
      unloopedRes.prefill.attnFlops * 2,
      -3
    );
    expect(loopedRes.decode.attnFlops).toBeCloseTo(
      unloopedRes.decode.attnFlops * 2,
      -3
    );
    expect(loopedRes.decode.commTimeSeconds).toBeCloseTo(
      unloopedRes.decode.commTimeSeconds * 2,
      6
    );
    expect(loopedRes.decode.bytesMoved).toBeGreaterThan(
      unloopedRes.decode.bytesMoved * 1.4
    );
  });

  it("charges unshared HBM decode reads for cross-layer KV sharing when per-layer KV exceeds L2 cache", () => {
    const e2b = getModelById("gemma-4-e2b")!;
    const rtx5090 = getGpuById("rtx-5090")!; // 96 MB L2
    // At S=131072 BF16, 1 global layer KV = 256 MiB > 96 MB L2 -> all 7 global layers re-read from HBM
    const longCtx = analyzeInferenceRoofline({
      model: e2b,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 131072,
    });
    const unsharedModel = { ...e2b, kvSharedLayers: 0 };
    const longCtxUnshared = analyzeInferenceRoofline({
      model: unsharedModel,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 131072,
    });
    expect(longCtx.decode.bytesMoved).toBeCloseTo(
      longCtxUnshared.decode.bytesMoved,
      -3
    );

    // At S=2048 BF16, 1 global layer KV = 4 MiB < 96 MB L2 -> shared KV stays L2-resident (3 cached global layers)
    const shortCtx = analyzeInferenceRoofline({
      model: e2b,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 2048,
    });
    const shortCtxUnshared = analyzeInferenceRoofline({
      model: unsharedModel,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 2048,
    });
    expect(shortCtx.decode.bytesMoved).toBeLessThan(shortCtxUnshared.decode.bytesMoved);
  });

  it("surfaces hostOffloadInfo for PLE/Engram models, verifies 2x hybrid state R+W, and respects PCIe-only TP fallback", () => {
    const q4 = getModelById("qwen4-35b-a3b")!;
    const rtx5090 = getGpuById("rtx-5090")!;
    const offOn = analyzeInferenceRoofline({
      model: q4,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 16384,
      offloadConditionalMemory: true,
    });
    const offOff = analyzeInferenceRoofline({
      model: q4,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 16384,
      offloadConditionalMemory: false,
    });
    expect(offOn.hostOffloadInfo).not.toBeNull();
    expect(offOn.hostOffloadInfo!.offloadParamsB).toBeCloseTo(20.5, 4);
    expect(offOn.hostOffloadInfo!.hostTablePrecision).toBe("fp8");
    expect(offOn.hostOffloadInfo!.pcieBwUniGbs).toBe(63);
    expect(offOff.hostOffloadInfo).toBeNull();

    // Explicit 2x fixed recurrent state R+W check on hybrid-linear (MiniMax-M1)
    const m1 = getModelById("minimax-m1")!;
    const h200 = getGpuById("h200-sxm")!;
    const m1Fp32 = analyzeInferenceRoofline({
      model: m1,
      gpu: h200,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 1024,
      statePrecision: "fp32",
    });
    const m1Bf16 = analyzeInferenceRoofline({
      model: m1,
      gpu: h200,
      gpuCount: 1,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 1,
      promptLen: 1024,
      statePrecision: "bf16",
    });
    // FP32 state (70*64*128*128*4 = 293.6 MB) vs BF16 (146.8 MB): delta with 2x R+W = 2 * 146.8 MB = 293.6 MB!
    const expectedStateDelta = 2 * (70 * 64 * 128 * 128 * 2);
    expect(m1Fp32.decode.bytesMoved - m1Bf16.decode.bytesMoved).toBeCloseTo(
      expectedStateDelta,
      -2
    );

    // Hybrid-MLA-Linear with qkRopeHeadDim=0 (GLM-5.3-Flash) uses exact d_R=0 in FLOPs
    const glm53 = getModelById("glm-5.3-flash")!;
    const glm53Res = analyzeInferenceRoofline({
      model: glm53,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 1,
      promptLen: 2048,
    });
    const expectedMlaDecode = 2 * 1 * 11 * 2048 * 64 * (2 * 512 + 0);
    const expectedLinDecode = 4 * 1 * 34 * (64 * 128 * 128);
    expect(glm53Res.decode.attnFlops).toBeCloseTo(
      expectedMlaDecode + expectedLinDecode,
      -2
    );

    // PCIe 4.0 card without scaleOutNic (RTX 4090: 31.5 GB/s) uses 31.5 GB/s, not inflated 50 GB/s
    const rtx4090 = getGpuById("rtx-4090")!;
    const rtx5090Comm = analyzeInferenceRoofline({
      model: getModelById("qwen3-32b")!,
      gpu: rtx5090,
      gpuCount: 2,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 64,
      promptLen: 4096,
      includeTpCommFloor: true,
    });
    const rtx4090Comm = analyzeInferenceRoofline({
      model: getModelById("qwen3-32b")!,
      gpu: rtx4090,
      gpuCount: 2,
      weightPrecision: "bf16",
      kvPrecision: "bf16",
      batchSize: 64,
      promptLen: 4096,
      includeTpCommFloor: true,
    });
    // PCIe 4.0 (31.5 GB/s) is ~2x slower than PCIe 5.0 (63 GB/s) for bandwidth-dominated prefill AR
    expect(rtx4090Comm.prefill.commTimeSeconds).toBeGreaterThan(
      rtx5090Comm.prefill.commTimeSeconds * 1.85
    );
  });

  it("conserves true B-sequence cluster bytesMoved and monotonic AI across DP-EP B > DP boundaries", () => {
    // 1. Llama-4-Scout 1M context on 8x H200 DP-EP (B=8 -> B=9)
    const scout = getModelById("llama-4-scout")!;
    const h200 = getGpuById("h200-sxm")!;
    const scoutB8 = analyzeInferenceRoofline({
      model: scout,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 8,
      promptLen: 1_048_576,
      parallelismMode: "dp-ep",
    });
    const scoutB9 = analyzeInferenceRoofline({
      model: scout,
      gpu: h200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 9,
      promptLen: 1_048_576,
      parallelismMode: "dp-ep",
    });
    const scoutW9 = calculateWeightsAndActivations({
      model: scout,
      weightPrecision: "fp8",
      batchSize: 9,
      gpuCount: 8,
      parallelismMode: "dp-ep",
    });
    const scoutKv1 = calculateKvCache({
      model: scout,
      seqLen: 1_048_576,
      batchSize: 1,
      kvPrecision: "fp8",
      tpDegree: 1,
    });
    const expectedScoutDecodeBytes9 =
      scoutW9.clusterWeightBytesReadAtBatch + 9 * scoutKv1.variableKvPerGpuBytes;
    expect(scoutB9.decode.bytesMoved).toBeCloseTo(expectedScoutDecodeBytes9, -5);
    expect(scoutB9.decode.arithmeticIntensity).toBeGreaterThan(
      scoutB8.decode.arithmeticIntensity
    );
    expect(scoutB9.decode.attainableTflops).toBeLessThanOrEqual(
      scoutB9.decode.arithmeticIntensity * scoutB9.totalClusterBwTbs + 1e-6
    );
    // Prefill KV write bytes also conserve true B=9 sequences (not 16)
    const scoutPrefillW9 = calculateWeightsAndActivations({
      model: scout,
      weightPrecision: "fp8",
      batchSize: 9 * 1_048_576,
      gpuCount: 8,
      parallelismMode: "dp-ep",
    });
    const expectedScoutPrefillBytes9 =
      scoutPrefillW9.clusterWeightBytesReadAtBatch + 9 * scoutKv1.perGpuBytes;
    expect(scoutB9.prefill.bytesMoved).toBeCloseTo(expectedScoutPrefillBytes9, -5);

    // 2. Qwen3.8-2.4T-A95B on 72x GB300 DP-EP (B=72 -> B=73)
    const q38 = getModelById("qwen3.8-2.4t-a95b")!;
    const gb300 = getGpuById("gb300-nvl72")!;
    const q38B72 = analyzeInferenceRoofline({
      model: q38,
      gpu: gb300,
      gpuCount: 72,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 72,
      promptLen: 65536,
      parallelismMode: "dp-ep",
    });
    const q38B73 = analyzeInferenceRoofline({
      model: q38,
      gpu: gb300,
      gpuCount: 72,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 73,
      promptLen: 65536,
      parallelismMode: "dp-ep",
    });
    const q38W73 = calculateWeightsAndActivations({
      model: q38,
      weightPrecision: "fp8",
      batchSize: 73,
      gpuCount: 72,
      parallelismMode: "dp-ep",
    });
    const q38Kv1 = calculateKvCache({
      model: q38,
      seqLen: 65536,
      batchSize: 1,
      kvPrecision: "fp8",
      tpDegree: 1,
    });
    const expectedQ38DecodeBytes73 =
      q38W73.clusterWeightBytesReadAtBatch +
      73 * (q38Kv1.variableKvPerGpuBytes + 2 * q38Kv1.fixedStatePerGpuBytes);
    expect(q38B73.decode.bytesMoved).toBeCloseTo(expectedQ38DecodeBytes73, -5);
    expect(q38B73.decode.arithmeticIntensity).toBeGreaterThan(
      q38B72.decode.arithmeticIntensity
    );
    expect(q38B73.tpotMs).toBeGreaterThan(q38B72.tpotMs);
    expect(q38B73.decode.attainableTflops).toBeLessThanOrEqual(
      q38B73.decode.arithmeticIntensity * q38B73.totalClusterBwTbs + 1e-6
    );
  });
});
