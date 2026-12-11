import type { ModelSpec, WeightPrecision } from "../data/models";

export type ParallelismMode = "tp" | "dp-ep";

export const WEIGHT_BYTES_PER_PARAM: Record<WeightPrecision, number> = {
  fp32: 4,
  bf16: 2,
  fp8: 1,
  mxfp8: 1,
  nvfp4: 0.5,
  mxfp4: 0.5,
  int4: 0.5,
};

/**
 * Exact microscaling / block-wise metadata scale bytes per element:
 * - FP8 block-wise (128×128 FP32 scale): 4 / 16384 = +0.000244140625 B/elem (+0.0244%)
 * - OCP MXFP8 (1B E8M0 scale per 32 elems): +1/32 = +0.03125 B/elem (+3.125%)
 * - NVIDIA NVFP4 (1B FP8 E4M3 scale per 16 elems): +1/16 = +0.0625 B/elem (+12.5% of 0.5B)
 * - OCP MXFP4 (1B E8M0 scale per 32 elems): +1/32 = +0.03125 B/elem (+6.25% of 0.5B)
 * - INT4 AWQ/GPTQ packed g=128 (2B FP16 scale + 0.5B INT4 zero per 128 elems): 2.5/128 = +0.01953125 B/elem (+3.91% of 0.5B)
 */
export const QUANT_SCALE_EXTRA_BYTES: Record<WeightPrecision, number> = {
  fp32: 0,
  bf16: 0,
  fp8: 4 / 16384,
  mxfp8: 1 / 32,
  nvfp4: 1 / 16,
  mxfp4: 1 / 32,
  int4: 2.5 / 128,
};

export const PRECISION_LABELS: Record<WeightPrecision, string> = {
  bf16: "BF16",
  fp8: "FP8",
  mxfp8: "MXFP8",
  nvfp4: "NVFP4",
  mxfp4: "MXFP4",
  int4: "INT4",
  fp32: "FP32",
};

function safeFinite(v: number | undefined, fallback: number): number {
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

export interface WeightAndActivationInput {
  model: ModelSpec;
  weightPrecision: WeightPrecision;
  batchSize: number;
  includeQuantScaleOverhead?: boolean;
  gpuCount?: number;
  /** Parallelism layout: "tp" shards all GPU-resident weights across gpuCount; "dp-ep" replicates shared weights on DP replicas (TP=tpDegree, default 1) and shards routed experts across all GPUs */
  parallelismMode?: ParallelismMode;
  /** Explicit intra-replica TP degree when parallelismMode === "dp-ep" (default 1) */
  tpDegree?: number;
  /** Whether conditional memory (PLE / Engram `offloadableParamsB`) is offloaded to host RAM (default true) */
  offloadConditionalMemory?: boolean;
}

export interface WeightAndActivationResult {
  bytesPerParamEffective: number;
  /** Full checkpoint weight bytes (GPU + host offloaded) */
  totalWeightBytes: number;
  /** Weight bytes offloaded to host DRAM (PLE / Engram) when offloadConditionalMemory is enabled */
  hostOffloadedBytes: number;
  /** Host DRAM precision assumed for offloaded conditional memory tables ("bf16" for BF16/FP32 models, "fp8" for quantized models) */
  hostTablePrecision: "bf16" | "fp8";
  /** Cluster-total GPU-resident weight bytes */
  gpuClusterWeightBytes: number;
  /** Per-GPU HBM weight bytes under the chosen parallelism layout */
  perGpuWeightBytes: number;
  /** Offloadable conditional memory params in billions (0 if none) */
  offloadableParamsB: number;
  activeParamsPerTokenB: number;
  /** Effective FLOPs-equivalent active params/token (honors loopActiveFlopsParamsB for looped transformers) */
  effectiveActiveFlopsParamsB: number;
  activeRatioPct: number;
  expectedHitExperts: number;
  totalRoutedExperts: number;
  uniqueParamsReadAtBatchB: number;
  /** HBM weight parameters streamed per decode step (equals uniqueParamsReadAtBatchB for non-looped models; accounts for looped HBM re-reads when logicalLayers > numLayers) */
  decodeHbmWeightReadParamsB: number;
  /** Unique parameter bytes read at batch size B */
  weightBytesReadAtBatch: number;
  /** Cluster-aggregate HBM weight bytes read at batch B (includes DP replica reads of shared weights in dp-ep mode and looped HBM re-reads) */
  clusterWeightBytesReadAtBatch: number;
  /** Shared weight bytes read per active DP replica at batch B (includes looped HBM re-reads) */
  sharedWeightBytesPerReplica: number;
  /** Cluster-total routed expert weight bytes read across the EP group at batch B (includes looped HBM re-reads) */
  routedWeightBytesReadAtBatch: number;
  linearFlopsPerToken: number;
  linearFlopsAtBatch: number;
  sharedParamsB: number;
  routedExpertPoolParamsB: number;
  formulaLatex: string;
}

export function expectedUniqueExpertsHit(
  totalExperts: number,
  activeExperts: number,
  batchSize: number
): number {
  if (
    !Number.isFinite(totalExperts) ||
    !Number.isFinite(activeExperts) ||
    !Number.isFinite(batchSize) ||
    totalExperts <= 0 ||
    activeExperts <= 0 ||
    batchSize <= 0
  ) {
    return 0;
  }
  const k = Math.min(activeExperts, totalExperts);
  const pNotChosen = 1 - k / totalExperts;
  return totalExperts * (1 - Math.pow(pNotChosen, batchSize));
}

export function calculateWeightsAndActivations(
  input: WeightAndActivationInput
): WeightAndActivationResult {
  const {
    model,
    weightPrecision,
    batchSize,
    includeQuantScaleOverhead = true,
    gpuCount = 1,
    parallelismMode = "tp",
    tpDegree,
    offloadConditionalMemory = true,
  } = input;

  const safeBatch = Math.max(1, safeFinite(batchSize, 1));
  const safeGpus = Math.max(1, Math.round(safeFinite(gpuCount, 1)));
  const rawBytes = WEIGHT_BYTES_PER_PARAM[weightPrecision];
  const extraScaleBytes = includeQuantScaleOverhead
    ? QUANT_SCALE_EXTRA_BYTES[weightPrecision]
    : 0;
  const bytesPerParamEffective = rawBytes + extraScaleBytes;

  const totalParamsB = Math.max(0.001, safeFinite(model.totalParamsB, 0.1));
  const activeParamsB = Math.min(
    totalParamsB,
    Math.max(0.001, safeFinite(model.activeParamsB, totalParamsB))
  );
  const effectiveActiveFlopsParamsB = Math.max(
    activeParamsB,
    safeFinite(model.loopActiveFlopsParamsB, activeParamsB)
  );

  // Offloadable conditional memory (PLE / Engram lookup tables)
  const rawOffloadableB = Math.max(0, safeFinite(model.offloadableParamsB, 0));
  const offloadableParamsB = Math.min(
    Math.max(0, totalParamsB - activeParamsB),
    rawOffloadableB
  );
  // Transformer + MoE weights excluding O(1)-lookup conditional tables
  const nonOffloadableTotalB = Math.max(
    activeParamsB,
    totalParamsB - offloadableParamsB
  );

  // Realistic Host DRAM table precision for PLE / Engram lookup tables (BF16 for unquantized models, FP8 for quantized checkpoints — never 4-bit)
  const hostTablePrecision: "bf16" | "fp8" =
    weightPrecision === "bf16" || weightPrecision === "fp32" ? "bf16" : "fp8";
  const hostBytesPerParam = hostTablePrecision === "bf16" ? 2 : 1;

  const hostOffloadedBytes = offloadConditionalMemory
    ? offloadableParamsB * 1e9 * hostBytesPerParam
    : 0;
  const gpuClusterWeightBytes = offloadConditionalMemory
    ? nonOffloadableTotalB * 1e9 * bytesPerParamEffective
    : totalParamsB * 1e9 * bytesPerParamEffective;
  const totalWeightBytes = gpuClusterWeightBytes + hostOffloadedBytes;
  const activeRatioPct = (activeParamsB / totalParamsB) * 100;

  let expectedHitExperts = 0;
  let totalRoutedExperts = 0;
  let sharedParamsB = nonOffloadableTotalB;
  let routedExpertPoolParamsB = 0;
  // Non-MoE models with offloadable lookup tables (e.g. Gemma-4-E4B PLE) only stream activeParamsB during decode
  let uniqueParamsReadAtBatchB =
    offloadableParamsB > 0 ? activeParamsB : nonOffloadableTotalB;
  let formulaLatex =
    offloadableParamsB > 0
      ? `W_{\\text{GPU}} = (N_{\\text{total}} - N_{\\text{offload}}) \\cdot b_w, \\quad N_{\\text{read}} = N_{\\text{active}}`
      : `W_{\\text{total}} = N_{\\text{total}} \\cdot b_w, \\quad \\text{FLOPs}_{\\text{tok}} \\approx 2 \\cdot N_{\\text{active}}`;

  if (
    model.isMoe &&
    model.totalExperts &&
    model.activeExperts &&
    model.totalExperts > model.activeExperts
  ) {
    totalRoutedExperts = model.totalExperts;
    const k = model.activeExperts;
    const fracInactive = 1 - k / totalRoutedExperts;
    routedExpertPoolParamsB = Math.min(
      nonOffloadableTotalB,
      Math.max(0, (nonOffloadableTotalB - activeParamsB) / fracInactive)
    );
    sharedParamsB = Math.max(0, nonOffloadableTotalB - routedExpertPoolParamsB);
    expectedHitExperts = expectedUniqueExpertsHit(totalRoutedExperts, k, safeBatch);
    uniqueParamsReadAtBatchB =
      sharedParamsB +
      (expectedHitExperts / totalRoutedExperts) * routedExpertPoolParamsB;

    formulaLatex = `E_{\\text{hit}}(B) = E \\left(1 - \\left(1 - \\frac{k}{E}\\right)^B\\right), \\quad N_{\\text{read}}(B) = N_{\\text{shared}} + \\frac{E_{\\text{hit}}(B)}{E} N_{\\text{routed}}`;
  }

  // Looped transformer HBM re-read accounting (when logicalLayers > numLayers, e.g. Inkling 2 Mini 24L -> 48 visits):
  // Looped layer weights exceed GPU L2 cache and are re-streamed from HBM on every loop pass, while non-looped embeddings/head read once.
  const logicalLayers = safeFinite(model.logicalLayers, model.numLayers);
  const loopFactor =
    logicalLayers > model.numLayers && model.numLayers > 0
      ? logicalLayers / model.numLayers
      : 1;
  let nonLoopedOnceB = 0;
  if (loopFactor > 1) {
    if (effectiveActiveFlopsParamsB > activeParamsB) {
      const perPassLoopedActiveB =
        (effectiveActiveFlopsParamsB - activeParamsB) / (loopFactor - 1);
      nonLoopedOnceB = Math.max(
        0,
        Math.min(sharedParamsB, activeParamsB - perPassLoopedActiveB)
      );
    }
  }
  const decodeHbmWeightReadParamsB =
    loopFactor > 1
      ? nonLoopedOnceB +
        loopFactor * Math.max(0, uniqueParamsReadAtBatchB - nonLoopedOnceB)
      : uniqueParamsReadAtBatchB;

  // Parallelism-aware per-GPU HBM weight footprint & cluster HBM read traffic
  const residentOffloadableB = offloadConditionalMemory ? 0 : offloadableParamsB;
  let perGpuWeightBytes: number;
  let clusterWeightBytesReadAtBatch: number;
  let sharedWeightBytesPerReplica: number;
  let routedWeightBytesReadAtBatch: number;

  if (parallelismMode === "dp-ep") {
    const effectiveTp = Math.max(
      1,
      Math.min(safeGpus, Math.round(safeFinite(tpDegree, 1)))
    );
    const effectiveDp = Math.max(1, safeGpus / effectiveTp);
    const perGpuParamsB =
      (sharedParamsB + residentOffloadableB) / effectiveTp +
      routedExpertPoolParamsB / safeGpus;
    perGpuWeightBytes = perGpuParamsB * 1e9 * bytesPerParamEffective;

    // Each DP attention replica reads shared weights locally; routed experts are read across the EP group
    const routedReadB =
      totalRoutedExperts > 0
        ? (expectedHitExperts / totalRoutedExperts) * routedExpertPoolParamsB
        : 0;
    const sharedReadPerReplicaB =
      totalRoutedExperts > 0 ? sharedParamsB : uniqueParamsReadAtBatchB;
    const loopedSharedReadPerReplicaB =
      loopFactor > 1
        ? nonLoopedOnceB +
          loopFactor * Math.max(0, sharedReadPerReplicaB - nonLoopedOnceB)
        : sharedReadPerReplicaB;
    const loopedRoutedReadB = loopFactor * routedReadB;
    const activeDp = Math.min(effectiveDp, safeBatch);
    sharedWeightBytesPerReplica =
      loopedSharedReadPerReplicaB * 1e9 * bytesPerParamEffective;
    routedWeightBytesReadAtBatch = loopedRoutedReadB * 1e9 * bytesPerParamEffective;
    clusterWeightBytesReadAtBatch =
      activeDp * sharedWeightBytesPerReplica + routedWeightBytesReadAtBatch;
  } else {
    perGpuWeightBytes = gpuClusterWeightBytes / safeGpus;
    const routedReadB =
      totalRoutedExperts > 0
        ? (expectedHitExperts / totalRoutedExperts) * routedExpertPoolParamsB
        : 0;
    const sharedReadB =
      totalRoutedExperts > 0 ? sharedParamsB : uniqueParamsReadAtBatchB;
    const loopedSharedReadB =
      loopFactor > 1
        ? nonLoopedOnceB + loopFactor * Math.max(0, sharedReadB - nonLoopedOnceB)
        : sharedReadB;
    const loopedRoutedReadB = loopFactor * routedReadB;
    sharedWeightBytesPerReplica = loopedSharedReadB * 1e9 * bytesPerParamEffective;
    routedWeightBytesReadAtBatch = loopedRoutedReadB * 1e9 * bytesPerParamEffective;
    clusterWeightBytesReadAtBatch =
      decodeHbmWeightReadParamsB * 1e9 * bytesPerParamEffective;
  }

  const weightBytesReadAtBatch =
    uniqueParamsReadAtBatchB * 1e9 * bytesPerParamEffective;
  const linearFlopsPerToken = 2 * effectiveActiveFlopsParamsB * 1e9;
  const linearFlopsAtBatch = linearFlopsPerToken * safeBatch;

  return {
    bytesPerParamEffective,
    totalWeightBytes,
    hostOffloadedBytes,
    hostTablePrecision,
    gpuClusterWeightBytes,
    perGpuWeightBytes,
    offloadableParamsB,
    activeParamsPerTokenB: activeParamsB,
    effectiveActiveFlopsParamsB,
    activeRatioPct,
    expectedHitExperts,
    totalRoutedExperts,
    uniqueParamsReadAtBatchB,
    decodeHbmWeightReadParamsB,
    weightBytesReadAtBatch,
    clusterWeightBytesReadAtBatch,
    sharedWeightBytesPerReplica,
    routedWeightBytesReadAtBatch,
    linearFlopsPerToken,
    linearFlopsAtBatch,
    sharedParamsB,
    routedExpertPoolParamsB,
    formulaLatex,
  };
}
