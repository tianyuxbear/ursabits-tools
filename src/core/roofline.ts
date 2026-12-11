import type { GpuSpec } from "../data/gpus";
import type { KvPrecision, ModelSpec, WeightPrecision } from "../data/models";
import { calculateCollectiveComm } from "./bandwidth";
import {
  calculateKvCache,
  KV_BYTES_PER_ELEM,
  type ParallelismMode,
  type RecurrentStatePrecision,
} from "./kvCache";
import { calculateWeightsAndActivations } from "./modelParams";

export type ComputePrecision = "fp32" | "bf16" | "fp8" | "fp4";

export interface RidgePointInfo {
  peakTflops: number;
  bandwidthTbs: number;
  ridgeOpsPerByte: number;
  fallbackFrom?: ComputePrecision;
  effectiveComputePrecision: ComputePrecision;
}

function safeFinite(v: number | undefined, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

/**
 * Exact native peak TFLOPS for a given precision & sparsity toggle (returns null if unsupported natively).
 * Honors explicit non-2× `gpu.fp4SparseTflops` (e.g. GB300 20 PF sparse, B300 18 PF sparse, Rubin VR200 50 PF adaptive)
 * and `gpu.fp8SparseTflops` (e.g. MI455X 20.1 PF dense/sparse cap).
 */
export function getEffectiveGpuPeakTflops(
  gpu: GpuSpec,
  precision: ComputePrecision,
  useSparsity24 = false
): number | null {
  if (precision === "fp32") {
    return gpu.fp32Tflops !== null && gpu.fp32Tflops > 0 ? gpu.fp32Tflops : null;
  }
  if (precision === "bf16") {
    return useSparsity24 && gpu.supportsSparsity24
      ? gpu.bf16Tflops * 2
      : gpu.bf16Tflops;
  }
  if (precision === "fp8") {
    if (gpu.fp8Tflops === null || gpu.fp8Tflops <= 0) return null;
    if (!useSparsity24) return gpu.fp8Tflops;
    if (gpu.fp8SparseTflops != null && gpu.fp8SparseTflops > 0) {
      return gpu.fp8SparseTflops;
    }
    return gpu.supportsSparsity24 ? gpu.fp8Tflops * 2 : gpu.fp8Tflops;
  }
  // fp4
  if (gpu.fp4Tflops === null || gpu.fp4Tflops <= 0) return null;
  if (!useSparsity24) return gpu.fp4Tflops;
  if (gpu.fp4SparseTflops != null && gpu.fp4SparseTflops > 0) {
    return gpu.fp4SparseTflops;
  }
  return gpu.supportsSparsity24 ? gpu.fp4Tflops * 2 : gpu.fp4Tflops;
}

export function getGpuComputeAndRidge(
  gpu: GpuSpec,
  precision: ComputePrecision,
  useSparsity24 = false
): RidgePointInfo {
  let effectiveComputePrecision: ComputePrecision = "bf16";
  let fallbackFrom: ComputePrecision | undefined;
  let finalTflops =
    getEffectiveGpuPeakTflops(gpu, "bf16", useSparsity24) ?? gpu.bf16Tflops;

  if (precision === "fp4") {
    const fp4 = getEffectiveGpuPeakTflops(gpu, "fp4", useSparsity24);
    const fp8 = getEffectiveGpuPeakTflops(gpu, "fp8", useSparsity24);
    if (fp4 !== null) {
      finalTflops = fp4;
      effectiveComputePrecision = "fp4";
    } else if (fp8 !== null) {
      finalTflops = fp8;
      effectiveComputePrecision = "fp8";
      fallbackFrom = "fp4";
    } else {
      effectiveComputePrecision = "bf16";
      fallbackFrom = "fp4";
    }
  } else if (precision === "fp8") {
    const fp8 = getEffectiveGpuPeakTflops(gpu, "fp8", useSparsity24);
    if (fp8 !== null) {
      finalTflops = fp8;
      effectiveComputePrecision = "fp8";
    } else {
      effectiveComputePrecision = "bf16";
      fallbackFrom = "fp8";
    }
  } else if (precision === "fp32") {
    const fp32 = getEffectiveGpuPeakTflops(gpu, "fp32", false);
    if (fp32 !== null) {
      finalTflops = fp32;
      effectiveComputePrecision = "fp32";
    } else {
      effectiveComputePrecision = "bf16";
      fallbackFrom = "fp32";
    }
  }

  const safeBw = Math.max(0.001, safeFinite(gpu.memoryBandwidthTbs, 1));
  const ridgeOpsPerByte = finalTflops / safeBw;

  return {
    peakTflops: finalTflops,
    bandwidthTbs: safeBw,
    ridgeOpsPerByte,
    fallbackFrom,
    effectiveComputePrecision,
  };
}

/**
 * Map weight quantization format to linear GEMM Tensor Core compute precision:
 * - NVFP4 / MXFP4 -> FP4 Tensor Cores (W4A4)
 * - FP8 / MXFP8 -> FP8 Tensor Cores (W8A8)
 * - INT4 (AWQ/GPTQ W4A16) -> BF16/FP16 Tensor Cores (weights dequantized in registers)
 * - BF16 -> BF16 Tensor Cores
 * - FP32 -> FP32 ALU
 */
export function mapWeightToComputePrecision(w: WeightPrecision): ComputePrecision {
  if (w === "nvfp4" || w === "mxfp4") return "fp4";
  if (w === "fp8" || w === "mxfp8") return "fp8";
  if (w === "fp32") return "fp32";
  return "bf16";
}

/**
 * Self-attention (QK^T and PV) executes in BF16 or FP8 FlashAttention — never FP4.
 */
export function mapKvToAttentionPrecision(kv: KvPrecision): ComputePrecision {
  if (kv === "fp8") return "fp8";
  return "bf16";
}

/**
 * Exact causal lower-triangle attended (query, key) pair count for sequence length `seqLen`
 * with optional per-token span cap `spanCap` (sliding window W or DSA top-k):
 * - When S <= cap: S^2 / 2
 * - When S > cap: S * cap - cap^2 / 2
 */
function causalAttendedPairs(seqLen: number, spanCap: number): number {
  if (seqLen <= spanCap) {
    return (seqLen * seqLen) / 2;
  }
  return seqLen * spanCap - (spanCap * spanCap) / 2;
}

function isMlaFamily(model: ModelSpec): boolean {
  if (model.attentionType === "mla") {
    return true;
  }
  // mla-shared & csa-hca use MLA absorption when kvLoraRank is set; otherwise Shared-KV MQA with headDim
  return (
    (model.attentionType === "mla-shared" || model.attentionType === "csa-hca") &&
    model.kvLoraRank !== undefined
  );
}

function getLoopFactor(model: ModelSpec): number {
  if (
    typeof model.logicalLayers === "number" &&
    Number.isFinite(model.logicalLayers) &&
    model.logicalLayers > model.numLayers &&
    model.numLayers > 0
  ) {
    return model.logicalLayers / model.numLayers;
  }
  return 1;
}

function computePrefillAttentionFlops(
  model: ModelSpec,
  batchSize: number,
  promptLen: number
): number {
  const nq = Math.max(1, safeFinite(model.numAttentionHeads, 1));
  const dh = Math.max(1, safeFinite(model.headDim, 128));
  const loopFactor = getLoopFactor(model);
  const dsaCap =
    model.dsaTopK && model.dsaTopK > 0 ? Math.min(promptLen, model.dsaTopK) : promptLen;

  if (isMlaFamily(model)) {
    const dNope = safeFinite(model.qkNopeHeadDim, dh);
    const dRope = safeFinite(model.qkRopeHeadDim, 64);
    const dV = safeFinite(model.vHeadDim, dh);
    // Causal MLA prefill: 2 FLOPs/elem * pairs * n_q * (d_qk + d_v), where d_qk = d_nope + d_rope
    return (
      loopFactor *
      2 *
      model.numLayers *
      batchSize *
      causalAttendedPairs(promptLen, dsaCap) *
      nq *
      (dNope + dRope + dV)
    );
  }

  if (model.attentionType === "hybrid-mla-linear") {
    const mlaLayers = safeFinite(model.mlaLayers, Math.floor(model.numLayers / 4));
    const linearLayers = safeFinite(
      model.linearAttentionLayers,
      Math.max(0, model.numLayers - mlaLayers)
    );
    const dNope = safeFinite(model.qkNopeHeadDim, dh);
    const dRope = safeFinite(model.qkRopeHeadDim, 64);
    const dV = safeFinite(model.vHeadDim, dh);
    const linearHeads = Math.max(1, safeFinite(model.linearNumHeads, nq));
    const linearElems = safeFinite(
      model.linearStateElementsPerLayer,
      linearHeads * dh * dh
    );

    const mlaFlops =
      2 *
      mlaLayers *
      batchSize *
      causalAttendedPairs(promptLen, dsaCap) *
      nq *
      (dNope + dRope + dV);
    const linearFlops = 4 * linearLayers * batchSize * promptLen * linearElems;
    return loopFactor * (mlaFlops + linearFlops);
  }

  if (model.attentionType === "hybrid-swa") {
    const fullLayers = safeFinite(
      model.fullAttentionLayers,
      Math.floor(model.numLayers / 6)
    );
    const swaLayers = safeFinite(
      model.slidingWindowLayers,
      Math.max(0, model.numLayers - fullLayers)
    );
    const window = Math.max(1, safeFinite(model.slidingWindowSize, 1024));
    const globalDh = safeFinite(model.globalHeadDim, dh);
    const globalDim = nq * globalDh;
    const localDim = nq * dh;

    // Each causal pair costs 4 * D FLOPs (2*D for QK^T + 2*D for PV)
    const fullFlops =
      4 * fullLayers * batchSize * causalAttendedPairs(promptLen, dsaCap) * globalDim;
    const swaFlops =
      4 * swaLayers * batchSize * causalAttendedPairs(promptLen, window) * localDim;
    return loopFactor * (fullFlops + swaFlops);
  }

  if (model.attentionType === "hybrid-linear") {
    const fullLayers = safeFinite(
      model.fullAttentionLayers,
      Math.floor(model.numLayers / 4)
    );
    const linearLayers = safeFinite(
      model.linearAttentionLayers,
      Math.max(0, model.numLayers - fullLayers)
    );
    const fullDh = safeFinite(model.globalHeadDim, dh);
    const fullDim = nq * fullDh;
    const linearHeads = Math.max(1, safeFinite(model.linearNumHeads, nq));
    const linearElems = safeFinite(
      model.linearStateElementsPerLayer,
      linearHeads * dh * dh
    );

    const fullFlops =
      4 * fullLayers * batchSize * causalAttendedPairs(promptLen, dsaCap) * fullDim;
    const linearFlops = 4 * linearLayers * batchSize * promptLen * linearElems;
    return loopFactor * (fullFlops + linearFlops);
  }

  // Standard GQA / MHA / MQA causal self-attention: 4 * pairs * D = 2 * L * B * S^2 * D (when uncapped)
  const attnDim = nq * dh;
  return (
    loopFactor *
    4 *
    model.numLayers *
    batchSize *
    causalAttendedPairs(promptLen, dsaCap) *
    attnDim
  );
}

function computeDecodeAttentionFlops(
  model: ModelSpec,
  batchSize: number,
  contextLen: number
): number {
  const nq = Math.max(1, safeFinite(model.numAttentionHeads, 1));
  const dh = Math.max(1, safeFinite(model.headDim, 128));
  const loopFactor = getLoopFactor(model);
  const span =
    model.dsaTopK && model.dsaTopK > 0
      ? Math.min(contextLen, model.dsaTopK)
      : contextLen;

  if (isMlaFamily(model)) {
    const dc = safeFinite(model.kvLoraRank, 512);
    const dr = safeFinite(model.qkRopeHeadDim, 64);
    // Matrix-absorbed MLA decode: 2 * S * n_q * (d_c + d_R) for QK^T + 2 * S * n_q * d_c for PV
    return loopFactor * 2 * batchSize * model.numLayers * span * nq * (2 * dc + dr);
  }

  if (model.attentionType === "hybrid-mla-linear") {
    const mlaLayers = safeFinite(model.mlaLayers, Math.floor(model.numLayers / 4));
    const linearLayers = safeFinite(
      model.linearAttentionLayers,
      Math.max(0, model.numLayers - mlaLayers)
    );
    const dc = safeFinite(model.kvLoraRank, 512);
    const dr = safeFinite(model.qkRopeHeadDim, 64);
    const linearHeads = Math.max(1, safeFinite(model.linearNumHeads, nq));
    const linearElems = safeFinite(
      model.linearStateElementsPerLayer,
      linearHeads * dh * dh
    );

    const mlaFlops = 2 * batchSize * mlaLayers * span * nq * (2 * dc + dr);
    const linearFlops = 4 * batchSize * linearLayers * linearElems;
    return loopFactor * (mlaFlops + linearFlops);
  }

  if (model.attentionType === "hybrid-swa") {
    const fullLayers = safeFinite(
      model.fullAttentionLayers,
      Math.floor(model.numLayers / 6)
    );
    const swaLayers = safeFinite(
      model.slidingWindowLayers,
      Math.max(0, model.numLayers - fullLayers)
    );
    const window = Math.max(1, safeFinite(model.slidingWindowSize, 1024));
    const globalDh = safeFinite(model.globalHeadDim, dh);
    const globalDim = nq * globalDh;
    const localDim = nq * dh;

    return (
      loopFactor *
      (4 * batchSize * fullLayers * span * globalDim +
        4 * batchSize * swaLayers * Math.min(contextLen, window) * localDim)
    );
  }

  if (model.attentionType === "hybrid-linear") {
    const fullLayers = safeFinite(
      model.fullAttentionLayers,
      Math.floor(model.numLayers / 4)
    );
    const linearLayers = safeFinite(
      model.linearAttentionLayers,
      Math.max(0, model.numLayers - fullLayers)
    );
    const fullDh = safeFinite(model.globalHeadDim, dh);
    const fullDim = nq * fullDh;
    const linearHeads = Math.max(1, safeFinite(model.linearNumHeads, nq));
    const linearElems = safeFinite(
      model.linearStateElementsPerLayer,
      linearHeads * dh * dh
    );

    return (
      loopFactor *
      (4 * batchSize * fullLayers * span * fullDim +
        4 * batchSize * linearLayers * linearElems)
    );
  }

  return loopFactor * 4 * batchSize * model.numLayers * span * (nq * dh);
}

function estimateTpCommSeconds(
  model: ModelSpec,
  gpu: GpuSpec,
  effectiveTp: number,
  activeTokens: number
): number {
  if (effectiveTp <= 1) return 0;
  // Two TP AllReduces per layer (post-Attention and post-FFN/MoE) on BF16 activations
  const tensorBytes = Math.max(1, activeTokens) * model.hiddenSize * 2;
  const withinScaleUp =
    gpu.scaleUpBwBiGbs > 0 && effectiveTp <= gpu.scaleUpDomainMaxGpus;
  const linkBwUniGbs = withinScaleUp
    ? gpu.scaleUpBwBiGbs / 2
    : gpu.scaleOutNic
      ? Math.max(50, gpu.pcieBwUniGbs)
      : gpu.pcieBwUniGbs;
  const latencyNs = withinScaleUp ? 1800 : 5000;

  const oneAr = calculateCollectiveComm({
    op: "allreduce",
    tensorBytes,
    ranks: effectiveTp,
    linkBwUniGbs,
    efficiency: 0.82,
    latencyNs,
  });
  // Sub-block hybrid models (e.g. Nemotron-H / Nemotron-3) count Mamba, Attention, and MLP/MoE
  // as separate layers (1 AllReduce per sub-block), whereas fused Transformer layers use 2 per layer.
  // Looped transformers (logicalLayers > numLayers) execute AllReduces on every logical layer visit.
  const isSubBlockHybrid =
    model.attentionType === "hybrid-linear" &&
    model.fullAttentionLayers !== undefined &&
    model.linearAttentionLayers !== undefined &&
    model.fullAttentionLayers + model.linearAttentionLayers < model.numLayers;
  const effectiveLayers =
    typeof model.logicalLayers === "number" &&
    Number.isFinite(model.logicalLayers) &&
    model.logicalLayers > model.numLayers
      ? model.logicalLayers
      : model.numLayers;
  const arCount = isSubBlockHybrid ? effectiveLayers : 2 * effectiveLayers;
  return arCount * oneAr.timeSeconds;
}

export interface RooflineAnalysisInput {
  model: ModelSpec;
  gpu: GpuSpec;
  gpuCount: number;
  weightPrecision: WeightPrecision;
  kvPrecision: KvPrecision;
  batchSize: number;
  promptLen: number;
  computeEfficiency?: number;
  bandwidthEfficiency?: number;
  parallelismMode?: ParallelismMode;
  statePrecision?: RecurrentStatePrecision;
  includeQuantScaleOverhead?: boolean;
  offloadConditionalMemory?: boolean;
  useSparsity24?: boolean;
  /** Optional TP AllReduce latency+bandwidth floor per layer when effective TP > 1 */
  includeTpCommFloor?: boolean;
}

export interface PhasePoint {
  name: "prefill" | "decode";
  flops: number;
  linearFlops: number;
  attnFlops: number;
  bytesMoved: number;
  arithmeticIntensity: number;
  bound: "memory" | "compute";
  attainableTflops: number;
  timeSeconds: number;
  commTimeSeconds: number;
  computeUtil: number;
  bandwidthUtil: number;
}

export interface SingleSeqPrefillResult {
  ridge: RidgePointInfo;
  attnRidge: RidgePointInfo;
  totalClusterTflops: number;
  totalClusterAttnTflops: number;
  totalClusterBwTbs: number;
  prefill: PhasePoint;
  ttftSeconds: number;
}

export interface HostOffloadInfo {
  label: string;
  offloadParamsB: number;
  hostBytes: number;
  pcieBwUniGbs: number;
  hostTablePrecision: "bf16" | "fp8";
}

export interface RooflineAnalysisResult {
  ridge: RidgePointInfo;
  attnRidge: RidgePointInfo;
  totalClusterTflops: number;
  totalClusterAttnTflops: number;
  totalClusterBwTbs: number;
  prefill: PhasePoint;
  decode: PhasePoint;
  ttftSeconds: number;
  tpotMs: number;
  perUserTokPerSec: number;
  totalClusterTokPerSec: number;
  hostOffloadInfo: HostOffloadInfo | null;
  batchSweep: Array<{
    batchSize: number;
    arithmeticIntensity: number;
    tpotMs: number;
    totalTokPerSec: number;
    bound: "memory" | "compute";
  }>;
}

function buildPhasePoint(params: {
  name: "prefill" | "decode";
  linearFlops: number;
  attnFlops: number;
  bytesMoved: number;
  effectiveLinearTflops: number;
  effectiveAttnTflops: number;
  memoryTimeSec: number;
  commTimeSeconds: number;
}): PhasePoint {
  const {
    name,
    linearFlops,
    attnFlops,
    bytesMoved,
    effectiveLinearTflops,
    effectiveAttnTflops,
    memoryTimeSec,
    commTimeSeconds,
  } = params;

  const flops = linearFlops + attnFlops;
  const safeBytes = Math.max(1, bytesMoved);
  const arithmeticIntensity = flops / safeBytes;

  const computeTimeSec =
    linearFlops / (effectiveLinearTflops * 1e12) +
    attnFlops / (effectiveAttnTflops * 1e12);

  const bound: "memory" | "compute" =
    computeTimeSec >= memoryTimeSec ? "compute" : "memory";
  const timeSeconds = Math.max(computeTimeSec, memoryTimeSec) + commTimeSeconds;
  const attainableTflops = timeSeconds > 0 ? flops / (timeSeconds * 1e12) : 0;

  return {
    name,
    flops,
    linearFlops,
    attnFlops,
    bytesMoved: safeBytes,
    arithmeticIntensity,
    bound,
    attainableTflops,
    timeSeconds,
    commTimeSeconds,
    computeUtil: timeSeconds > 0 ? Math.min(1, computeTimeSec / timeSeconds) : 0,
    bandwidthUtil: timeSeconds > 0 ? Math.min(1, memoryTimeSec / timeSeconds) : 0,
  };
}

/**
 * Compute per-GPU variable KV HBM read bytes for a single decode step, honoring:
 * 1. Sparse attention span cropping (`dsaTopK`) for GQA/MLA/Hybrid-MLA/CSA-HCA/Hybrid-SWA;
 * 2. Cross-layer shared KV HBM re-reads (`kvSharedLayers` / `mla-shared`) when per-layer KV exceeds L2 cache.
 */
function computeDecodeVariableKvReadPerGpu(params: {
  model: ModelSpec;
  gpu: GpuSpec;
  seqLen: number;
  batchSize: number;
  kvPrecision: KvPrecision;
  tpDegree: number;
  parallelismMode: ParallelismMode;
  statePrecision: RecurrentStatePrecision;
}): {
  variableKvReadPerGpu: number;
  fixedStatePerGpu: number;
  effectiveTp: number;
  effectiveDp: number;
} {
  const {
    model,
    gpu,
    seqLen,
    batchSize,
    kvPrecision,
    tpDegree,
    parallelismMode,
    statePrecision,
  } = params;

  const hasDsa =
    typeof model.dsaTopK === "number" &&
    Number.isFinite(model.dsaTopK) &&
    model.dsaTopK > 0;
  const decodeGlobalSeq = hasDsa ? Math.min(seqLen, model.dsaTopK!) : seqLen;

  const evalKv = (m: ModelSpec, s: number) =>
    calculateKvCache({
      model: m,
      seqLen: s,
      batchSize,
      kvPrecision,
      tpDegree,
      parallelismMode,
      statePrecision,
    });

  // For hybrid-swa with dsaTopK < slidingWindowSize, keep SWA layers capped at min(S, window)
  // while capping global layers at min(S, dsaTopK).
  const evalSwaAwareKv = (m: ModelSpec) => {
    const window = Math.max(1, safeFinite(m.slidingWindowSize, 1024));
    if (
      m.attentionType === "hybrid-swa" &&
      hasDsa &&
      decodeGlobalSeq < Math.min(seqLen, window)
    ) {
      const globalOnly = evalKv({ ...m, slidingWindowLayers: 0 }, decodeGlobalSeq);
      const swaOnly = evalKv({ ...m, fullAttentionLayers: 0 }, seqLen);
      return {
        ...globalOnly,
        variableKvPerGpuBytes:
          globalOnly.variableKvPerGpuBytes + swaOnly.variableKvPerGpuBytes,
      };
    }
    return evalKv(m, decodeGlobalSeq);
  };

  const baseKv = evalSwaAwareKv(model);
  let variableKvReadPerGpu = baseKv.variableKvPerGpuBytes;

  const l2Bytes =
    gpu.l2CacheMb != null && gpu.l2CacheMb > 0 ? gpu.l2CacheMb * 1024 * 1024 : 0;

  if (model.kvSharedLayers && model.kvSharedLayers > 0) {
    const localBatch = Math.ceil(batchSize / baseKv.effectiveDp);
    let perLayerKvBytes: number;
    if (model.attentionType === "hybrid-swa") {
      const globalKvHeads = Math.max(
        1,
        safeFinite(model.globalNumKvHeads, model.numKvHeads)
      );
      const globalHDim = Math.max(1, safeFinite(model.globalHeadDim, model.headDim));
      const globalKvFactor = model.attentionKEqV ? 1 : 2;
      const globalShards =
        baseKv.effectiveTp <= 1
          ? 1
          : baseKv.effectiveTp >= globalKvHeads
            ? globalKvHeads
            : globalKvHeads / Math.ceil(globalKvHeads / baseKv.effectiveTp);
      perLayerKvBytes =
        (localBatch *
          globalKvFactor *
          globalKvHeads *
          globalHDim *
          KV_BYTES_PER_ELEM[kvPrecision] *
          decodeGlobalSeq) /
        globalShards;
    } else {
      const uniqueLayers = Math.max(1, model.numLayers - model.kvSharedLayers);
      perLayerKvBytes = baseKv.variableKvPerGpuBytes / uniqueLayers;
    }

    if (l2Bytes <= 0 || perLayerKvBytes > l2Bytes) {
      const unsharedKv = evalSwaAwareKv({ ...model, kvSharedLayers: 0 });
      variableKvReadPerGpu = unsharedKv.variableKvPerGpuBytes;
    }
  } else if (model.attentionType === "mla-shared") {
    const uniqueLayers = Math.max(
      1,
      safeFinite(model.mlaLayers, Math.ceil(model.numLayers / 2))
    );
    const perLayerKvBytes = baseKv.variableKvPerGpuBytes / uniqueLayers;
    if (model.numLayers > uniqueLayers && (l2Bytes <= 0 || perLayerKvBytes > l2Bytes)) {
      variableKvReadPerGpu =
        baseKv.variableKvPerGpuBytes * (model.numLayers / uniqueLayers);
    }
  }

  return {
    variableKvReadPerGpu,
    fixedStatePerGpu: baseKv.fixedStatePerGpuBytes,
    effectiveTp: baseKv.effectiveTp,
    effectiveDp: baseKv.effectiveDp,
  };
}

interface InternalPrefillResult extends SingleSeqPrefillResult {
  hostOffloadInfo: HostOffloadInfo | null;
}

function evalPrefillInternal(
  input: RooflineAnalysisInput,
  batchOverride?: number
): InternalPrefillResult {
  const {
    model,
    gpu,
    gpuCount,
    weightPrecision,
    kvPrecision,
    batchSize,
    promptLen,
    computeEfficiency = 1.0,
    bandwidthEfficiency = 1.0,
    parallelismMode = "tp",
    statePrecision = "fp32",
    includeQuantScaleOverhead = true,
    offloadConditionalMemory = true,
    useSparsity24 = false,
    includeTpCommFloor = false,
  } = input;

  const safeGpus = Math.max(1, Math.round(safeFinite(gpuCount, 1)));
  const safeBatch = Math.max(1, safeFinite(batchOverride ?? batchSize, 1));
  const safePrompt = Math.max(1, safeFinite(promptLen, 1));
  const safeCompEff = Math.min(1, Math.max(0.01, safeFinite(computeEfficiency, 1.0)));
  const safeBwEff = Math.min(1, Math.max(0.01, safeFinite(bandwidthEfficiency, 1.0)));

  const ridge = getGpuComputeAndRidge(
    gpu,
    mapWeightToComputePrecision(weightPrecision),
    useSparsity24
  );
  const attnRidge = getGpuComputeAndRidge(
    gpu,
    mapKvToAttentionPrecision(kvPrecision),
    false
  );

  const totalClusterTflops = ridge.peakTflops * safeGpus * safeCompEff;
  const totalClusterAttnTflops = attnRidge.peakTflops * safeGpus * safeCompEff;
  const totalClusterBwTbs = gpu.memoryBandwidthTbs * safeGpus * safeBwEff;

  const prefillWeightInfo = calculateWeightsAndActivations({
    model,
    weightPrecision,
    batchSize: safeBatch * safePrompt,
    includeQuantScaleOverhead,
    gpuCount: safeGpus,
    parallelismMode,
    offloadConditionalMemory,
  });
  const kvAtPrompt = calculateKvCache({
    model,
    seqLen: safePrompt,
    batchSize: safeBatch,
    kvPrecision,
    tpDegree: safeGpus,
    parallelismMode,
    statePrecision,
  });

  // Cap active DP replicas to min(effectiveDp, safeBatch) so B < DP (including single-seq prefill)
  // uses only the active DP replicas' compute & HBM bandwidth, not idle replicas.
  const activeDp = Math.min(kvAtPrompt.effectiveDp, safeBatch);
  const activeReplicaGpus = activeDp * kvAtPrompt.effectiveTp;
  const activeLinearTflops = ridge.peakTflops * activeReplicaGpus * safeCompEff;
  const activeAttnTflops = attnRidge.peakTflops * activeReplicaGpus * safeCompEff;
  const activeClusterBwTbs = gpu.memoryBandwidthTbs * activeReplicaGpus * safeBwEff;

  const prefillLinearFlops = prefillWeightInfo.linearFlopsAtBatch;
  const prefillAttnFlops = computePrefillAttentionFlops(model, safeBatch, safePrompt);
  const stragglerPrefillKvWriteBytes = activeReplicaGpus * kvAtPrompt.perGpuBytes;
  const prefillLocalBatch = Math.ceil(safeBatch / kvAtPrompt.effectiveDp);
  const prefillImbalanceRatio = Math.min(1, safeBatch / (activeDp * prefillLocalBatch));
  const prefillKvWriteBytes = stragglerPrefillKvWriteBytes * prefillImbalanceRatio;

  let prefillBytes: number;
  let memoryTimeSec: number;
  if (parallelismMode === "dp-ep") {
    const activeSharedWeightBytes =
      activeDp * prefillWeightInfo.sharedWeightBytesPerReplica;
    const routedWeightBytes = prefillWeightInfo.routedWeightBytesReadAtBatch;
    prefillBytes = activeSharedWeightBytes + routedWeightBytes + prefillKvWriteBytes;
    memoryTimeSec =
      (activeSharedWeightBytes + stragglerPrefillKvWriteBytes) /
        (activeClusterBwTbs * 1e12) +
      routedWeightBytes / (totalClusterBwTbs * 1e12);
  } else {
    prefillBytes =
      prefillWeightInfo.clusterWeightBytesReadAtBatch + prefillKvWriteBytes;
    memoryTimeSec = prefillBytes / (totalClusterBwTbs * 1e12);
  }

  const commTimeSeconds = includeTpCommFloor
    ? estimateTpCommSeconds(model, gpu, kvAtPrompt.effectiveTp, safeBatch * safePrompt)
    : 0;

  const prefill = buildPhasePoint({
    name: "prefill",
    linearFlops: prefillLinearFlops,
    attnFlops: prefillAttnFlops,
    bytesMoved: prefillBytes,
    effectiveLinearTflops: activeLinearTflops,
    effectiveAttnTflops: activeAttnTflops,
    memoryTimeSec,
    commTimeSeconds,
  });

  const hostOffloadInfo: HostOffloadInfo | null =
    offloadConditionalMemory &&
    prefillWeightInfo.offloadableParamsB > 0 &&
    prefillWeightInfo.hostOffloadedBytes > 0
      ? {
          label:
            model.offloadableLabel ??
            `PLE / Conditional Memory (${prefillWeightInfo.offloadableParamsB}B)`,
          offloadParamsB: prefillWeightInfo.offloadableParamsB,
          hostBytes: prefillWeightInfo.hostOffloadedBytes,
          pcieBwUniGbs: gpu.pcieBwUniGbs,
          hostTablePrecision: prefillWeightInfo.hostTablePrecision,
        }
      : null;

  return {
    ridge,
    attnRidge,
    totalClusterTflops,
    totalClusterAttnTflops,
    totalClusterBwTbs,
    prefill,
    ttftSeconds: prefill.timeSeconds,
    hostOffloadInfo,
  };
}

/**
 * Lightweight single-sequence Prefill estimator (for KV Offload vs Recompute breakeven)
 * without running the 10-point decode batchSweep.
 */
export function analyzeSingleSeqPrefill(
  input: Omit<RooflineAnalysisInput, "batchSize">
): SingleSeqPrefillResult {
  const {
    ridge,
    attnRidge,
    totalClusterTflops,
    totalClusterAttnTflops,
    totalClusterBwTbs,
    prefill,
    ttftSeconds,
  } = evalPrefillInternal({ ...input, batchSize: 1 }, 1);
  return {
    ridge,
    attnRidge,
    totalClusterTflops,
    totalClusterAttnTflops,
    totalClusterBwTbs,
    prefill,
    ttftSeconds,
  };
}

export function analyzeInferenceRoofline(
  input: RooflineAnalysisInput
): RooflineAnalysisResult {
  const {
    model,
    gpu,
    gpuCount,
    weightPrecision,
    kvPrecision,
    batchSize,
    promptLen,
    computeEfficiency = 1.0,
    bandwidthEfficiency = 1.0,
    parallelismMode = "tp",
    statePrecision = "fp32",
    includeQuantScaleOverhead = true,
    offloadConditionalMemory = true,
    includeTpCommFloor = false,
  } = input;

  const safeGpus = Math.max(1, Math.round(safeFinite(gpuCount, 1)));
  const safeBatch = Math.max(1, safeFinite(batchSize, 1));
  const safePrompt = Math.max(1, safeFinite(promptLen, 1));
  const safeCompEff = Math.min(1, Math.max(0.01, safeFinite(computeEfficiency, 1.0)));
  const safeBwEff = Math.min(1, Math.max(0.01, safeFinite(bandwidthEfficiency, 1.0)));
  const loopFactor = getLoopFactor(model);

  const prefillRes = evalPrefillInternal(input);
  const {
    ridge,
    attnRidge,
    totalClusterTflops,
    totalClusterAttnTflops,
    totalClusterBwTbs,
    prefill,
    hostOffloadInfo,
  } = prefillRes;

  const evalDecodeAtBatch = (b: number): PhasePoint => {
    const wInfo = calculateWeightsAndActivations({
      model,
      weightPrecision,
      batchSize: b,
      includeQuantScaleOverhead,
      gpuCount: safeGpus,
      parallelismMode,
      offloadConditionalMemory,
    });
    const kvDecode = computeDecodeVariableKvReadPerGpu({
      model,
      gpu,
      seqLen: safePrompt,
      batchSize: b,
      kvPrecision,
      tpDegree: safeGpus,
      parallelismMode,
      statePrecision,
    });

    const activeDp = Math.min(kvDecode.effectiveDp, b);
    const activeReplicaGpus = activeDp * kvDecode.effectiveTp;
    const activeLinearTflops = ridge.peakTflops * activeReplicaGpus * safeCompEff;
    const activeAttnTflops = attnRidge.peakTflops * activeReplicaGpus * safeCompEff;
    const activeClusterBwTbs = gpu.memoryBandwidthTbs * activeReplicaGpus * safeBwEff;

    const decodeLinearFlops = wInfo.linearFlopsAtBatch;
    const decodeAttnFlops = computeDecodeAttentionFlops(model, b, safePrompt);

    // Variable KV read (cropped by dsaTopK & unshared if > L2) + Fixed recurrent state Read+Write (2×),
    // scaled by logical loop visits for looped transformers.
    // Under DP-EP with B > DP and B % DP !== 0, the straggler GPU holds ceil(B/DP) sequences
    // (governing barrier `memoryTimeSec`), while cluster-aggregate `bytesMoved` conserves true B-sequence traffic.
    const stragglerKvTrafficBytes =
      activeReplicaGpus *
      (kvDecode.variableKvReadPerGpu + 2 * kvDecode.fixedStatePerGpu) *
      loopFactor;
    const decodeLocalBatch = Math.ceil(b / kvDecode.effectiveDp);
    const decodeImbalanceRatio = Math.min(1, b / (activeDp * decodeLocalBatch));
    const decodeKvTrafficBytes = stragglerKvTrafficBytes * decodeImbalanceRatio;

    let decodeBytes: number;
    let memoryTimeSec: number;
    if (parallelismMode === "dp-ep") {
      const activeSharedWeightBytes = activeDp * wInfo.sharedWeightBytesPerReplica;
      const routedWeightBytes = wInfo.routedWeightBytesReadAtBatch;
      decodeBytes = activeSharedWeightBytes + routedWeightBytes + decodeKvTrafficBytes;
      memoryTimeSec =
        (activeSharedWeightBytes + stragglerKvTrafficBytes) /
          (activeClusterBwTbs * 1e12) +
        routedWeightBytes / (totalClusterBwTbs * 1e12);
    } else {
      decodeBytes = wInfo.clusterWeightBytesReadAtBatch + decodeKvTrafficBytes;
      memoryTimeSec = decodeBytes / (totalClusterBwTbs * 1e12);
    }

    const commTimeSeconds = includeTpCommFloor
      ? estimateTpCommSeconds(model, gpu, kvDecode.effectiveTp, b)
      : 0;

    return buildPhasePoint({
      name: "decode",
      linearFlops: decodeLinearFlops,
      attnFlops: decodeAttnFlops,
      bytesMoved: decodeBytes,
      effectiveLinearTflops: activeLinearTflops,
      effectiveAttnTflops: activeAttnTflops,
      memoryTimeSec,
      commTimeSeconds,
    });
  };

  const decode = evalDecodeAtBatch(safeBatch);
  const tpotMs = decode.timeSeconds * 1000;
  const perUserTokPerSec = decode.timeSeconds > 0 ? 1 / decode.timeSeconds : 0;
  const totalClusterTokPerSec = perUserTokPerSec * safeBatch;

  const sweepBatches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
  const batchSweep = sweepBatches.map(b => {
    const pt = evalDecodeAtBatch(b);
    const stepMs = pt.timeSeconds * 1000;
    return {
      batchSize: b,
      arithmeticIntensity: pt.arithmeticIntensity,
      tpotMs: stepMs,
      totalTokPerSec: pt.timeSeconds > 0 ? b / pt.timeSeconds : 0,
      bound: pt.bound,
    };
  });

  return {
    ridge,
    attnRidge,
    totalClusterTflops,
    totalClusterAttnTflops,
    totalClusterBwTbs,
    prefill,
    decode,
    ttftSeconds: prefill.timeSeconds,
    tpotMs,
    perUserTokPerSec,
    totalClusterTokPerSec,
    hostOffloadInfo,
    batchSweep,
  };
}
