import type { AttentionType, ModelSpec, WeightPrecision } from "../data/models";

interface RawHfConfig {
  model_type?: unknown;
  architectures?: unknown;
  text_config?: unknown;
  num_hidden_layers?: unknown;
  hidden_size?: unknown;
  num_attention_heads?: unknown;
  num_key_value_heads?: unknown;
  head_dim?: unknown;
  global_head_dim?: unknown;
  num_global_key_value_heads?: unknown;
  attention_k_eq_v?: unknown;
  num_kv_shared_layers?: unknown;
  max_position_embeddings?: unknown;
  vocab_size?: unknown;
  intermediate_size?: unknown;
  tie_word_embeddings?: unknown;
  kv_lora_rank?: unknown;
  qk_rope_head_dim?: unknown;
  qk_nope_head_dim?: unknown;
  v_head_dim?: unknown;
  index_topk?: unknown;
  n_routed_experts?: unknown;
  num_local_experts?: unknown;
  num_experts?: unknown;
  num_experts_per_tok?: unknown;
  n_shared_experts?: unknown;
  moe_intermediate_size?: unknown;
  shared_expert_intermediate_size?: unknown;
  first_k_dense_replace?: unknown;
  sliding_window?: unknown;
  sliding_window_pattern?: unknown;
  layer_types?: unknown;
  linear_num_key_heads?: unknown;
  linear_num_value_heads?: unknown;
  linear_key_head_dim?: unknown;
  linear_value_head_dim?: unknown;
  linear_conv_kernel_dim?: unknown;
  torch_dtype?: unknown;
  quantization_config?: { quant_method?: unknown; bits?: unknown } | null;
}

export type HfParseErrorCode =
  "invalid_json" | "not_object" | "missing_fields" | "out_of_bounds" | "overflow";

export type HfWarningCode = "estimated_params" | "unrecognized_hybrid";

export class HfParseError extends Error {
  readonly code: HfParseErrorCode;

  constructor(code: HfParseErrorCode, message: string) {
    super(message);
    this.name = "HfParseError";
    this.code = code;
  }
}

export interface ParsedHfResult {
  spec: ModelSpec;
  warnings: string[];
  warningCodes: HfWarningCode[];
}

const MAX_LAYERS = 2048;
const MAX_HIDDEN_SIZE = 131072;
const MAX_ATTENTION_HEADS = 4096;
const MAX_EXPERTS = 4096;
const MAX_SAFE_TOTAL_PARAMS = 1e16;

function toPositiveInt(val: unknown): number | undefined {
  const n =
    typeof val === "number"
      ? val
      : typeof val === "string" && val.trim() !== ""
        ? Number(val)
        : NaN;
  if (!Number.isFinite(n) || n <= 0) return undefined;
  return Math.max(1, Math.round(n));
}

function toNonNegativeInt(val: unknown): number | undefined {
  const n =
    typeof val === "number"
      ? val
      : typeof val === "string" && val.trim() !== ""
        ? Number(val)
        : NaN;
  if (!Number.isFinite(n) || n < 0) return undefined;
  return Math.round(n);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function parseHfConfigJson(
  jsonText: string,
  customName?: string
): ParsedHfResult {
  const warnings: string[] = [];
  const warningCodes: HfWarningCode[] = [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new HfParseError(
      "invalid_json",
      `Invalid JSON: ${err instanceof Error ? err.message : "parse error"}`
    );
  }

  if (!isPlainObject(parsed)) {
    throw new HfParseError(
      "not_object",
      "Invalid config.json: root must be a JSON object."
    );
  }

  const root = parsed as RawHfConfig;
  const cfg: RawHfConfig = isPlainObject(root.text_config)
    ? { ...root, ...(root.text_config as RawHfConfig) }
    : root;

  const numLayers = toPositiveInt(cfg.num_hidden_layers);
  const hiddenSize = toPositiveInt(cfg.hidden_size);
  const numAttentionHeads = toPositiveInt(cfg.num_attention_heads);

  if (!numLayers || !hiddenSize || !numAttentionHeads) {
    throw new HfParseError(
      "missing_fields",
      "Missing or invalid positive fields: num_hidden_layers, hidden_size, or num_attention_heads."
    );
  }

  if (
    numLayers > MAX_LAYERS ||
    hiddenSize > MAX_HIDDEN_SIZE ||
    numAttentionHeads > MAX_ATTENTION_HEADS
  ) {
    throw new HfParseError(
      "out_of_bounds",
      `Architectural dimensions out of supported bounds (layers <= ${MAX_LAYERS}, hidden <= ${MAX_HIDDEN_SIZE}, heads <= ${MAX_ATTENTION_HEADS}).`
    );
  }

  const numKvHeads = toPositiveInt(cfg.num_key_value_heads) ?? numAttentionHeads;
  const headDim =
    toPositiveInt(cfg.head_dim) ??
    Math.max(1, Math.floor(hiddenSize / numAttentionHeads));
  const globalHeadDim = toPositiveInt(cfg.global_head_dim);
  const globalNumKvHeads = toPositiveInt(cfg.num_global_key_value_heads);
  const attentionKEqV = cfg.attention_k_eq_v === true ? true : undefined;
  const kvSharedLayers = toNonNegativeInt(cfg.num_kv_shared_layers);
  const maxContext = toPositiveInt(cfg.max_position_embeddings) ?? 131072;
  const vocabSize = toPositiveInt(cfg.vocab_size) ?? 128000;
  const intermediateSize = toPositiveInt(cfg.intermediate_size) ?? hiddenSize * 4;
  const tieWordEmbeddings = cfg.tie_word_embeddings === true;
  const dsaTopK = toPositiveInt(cfg.index_topk);

  // Inspect layer_types safely before linear_num_key_heads fallback
  const validLayerTypes = Array.isArray(cfg.layer_types)
    ? cfg.layer_types
        .filter((t): t is string => typeof t === "string")
        .map(t => t.toLowerCase())
    : [];
  const swaTypeCount = validLayerTypes.filter(t => t.includes("sliding")).length;
  const linearTypeCount = validLayerTypes.filter(
    t =>
      t.includes("linear") ||
      t.includes("mamba") ||
      t.includes("deltanet") ||
      t.includes("kda") ||
      t.includes("ssm")
  ).length;
  const unrecognizedLayerTypes = validLayerTypes.filter(
    t =>
      !t.includes("sliding") &&
      !t.includes("swa") &&
      !t.includes("linear") &&
      !t.includes("mamba") &&
      !t.includes("deltanet") &&
      !t.includes("kda") &&
      !t.includes("ssm") &&
      !t.includes("full") &&
      !t.includes("attention") &&
      !t.includes("global") &&
      !t.includes("mla") &&
      !t.includes("mlp") &&
      !t.includes("moe")
  );
  if (unrecognizedLayerTypes.length > 0) {
    warningCodes.push("unrecognized_hybrid");
    warnings.push(
      `Unrecognized layer_types entries (${Array.from(new Set(unrecognizedLayerTypes)).slice(0, 3).join(", ")}) were approximated using standard attention.`
    );
  }

  const parsedKvLoraRank = toPositiveInt(cfg.kv_lora_rank);
  const linearKeyHeads = toPositiveInt(cfg.linear_num_key_heads);
  const linearValueHeads = toPositiveInt(cfg.linear_num_value_heads);
  const linearKeyHeadDim = toPositiveInt(cfg.linear_key_head_dim);
  const linearValueHeadDim = toPositiveInt(cfg.linear_value_head_dim);
  const linearConvKernel = toPositiveInt(cfg.linear_conv_kernel_dim);
  const slidingWindow = toPositiveInt(cfg.sliding_window);
  const slidingWindowPattern = toPositiveInt(cfg.sliding_window_pattern);

  let attentionType: AttentionType = "gqa";
  let kvLoraRank: number | undefined;
  let qkRopeHeadDim: number | undefined;
  let qkNopeHeadDim: number | undefined;
  let vHeadDim: number | undefined;
  let mlaLayers: number | undefined;
  let fullAttentionLayers: number | undefined;
  let slidingWindowLayers: number | undefined;
  let slidingWindowSize: number | undefined;
  let linearAttentionLayers: number | undefined;
  let linearNumHeads: number | undefined;
  let linearStateElementsPerLayer: number | undefined;
  let linearConvElemsPerLayer: number | undefined;

  if (parsedKvLoraRank) {
    kvLoraRank = parsedKvLoraRank;
    qkRopeHeadDim = toNonNegativeInt(cfg.qk_rope_head_dim) ?? 64;
    qkNopeHeadDim = toPositiveInt(cfg.qk_nope_head_dim) ?? 128;
    vHeadDim = toPositiveInt(cfg.v_head_dim) ?? 128;

    if (linearTypeCount > 0 && linearTypeCount < numLayers) {
      attentionType = "hybrid-mla-linear";
      linearAttentionLayers = Math.min(numLayers - 1, linearTypeCount);
      mlaLayers = numLayers - linearAttentionLayers;
      linearNumHeads = linearValueHeads ?? linearKeyHeads ?? numAttentionHeads;
      linearStateElementsPerLayer =
        linearNumHeads *
        (linearKeyHeadDim ?? headDim) *
        (linearValueHeadDim ?? headDim);
    } else {
      attentionType = "mla";
    }
  } else if (linearTypeCount > 0) {
    attentionType = "hybrid-linear";
    linearAttentionLayers = Math.min(numLayers, linearTypeCount);
    fullAttentionLayers = Math.max(0, numLayers - linearAttentionLayers);
    linearNumHeads = linearValueHeads ?? linearKeyHeads ?? numAttentionHeads;
    const dk = linearKeyHeadDim ?? headDim;
    const dv = linearValueHeadDim ?? headDim;
    linearStateElementsPerLayer = linearNumHeads * dk * dv;
    if (linearConvKernel && linearConvKernel > 1) {
      const convDim = (linearKeyHeads ?? linearNumHeads) * dk * 2 + linearNumHeads * dv;
      linearConvElemsPerLayer = (linearConvKernel - 1) * convDim;
    }
  } else if (swaTypeCount > 0) {
    attentionType = "hybrid-swa";
    slidingWindowLayers = Math.min(numLayers, swaTypeCount);
    fullAttentionLayers = Math.max(0, numLayers - slidingWindowLayers);
    slidingWindowSize = slidingWindow ?? 1024;
  } else if (linearKeyHeads || linearValueHeads) {
    attentionType = "hybrid-linear";
    fullAttentionLayers = Math.max(1, Math.floor(numLayers / 4));
    linearAttentionLayers = Math.max(0, numLayers - fullAttentionLayers);
    linearNumHeads = linearValueHeads ?? linearKeyHeads ?? numAttentionHeads;
    const dk = linearKeyHeadDim ?? headDim;
    const dv = linearValueHeadDim ?? headDim;
    linearStateElementsPerLayer = linearNumHeads * dk * dv;
    if (linearConvKernel && linearConvKernel > 1) {
      const convDim = (linearKeyHeads ?? linearNumHeads) * dk * 2 + linearNumHeads * dv;
      linearConvElemsPerLayer = (linearConvKernel - 1) * convDim;
    }
  } else if (slidingWindow && slidingWindowPattern && slidingWindowPattern > 1) {
    attentionType = "hybrid-swa";
    fullAttentionLayers = Math.floor(numLayers / slidingWindowPattern);
    slidingWindowLayers = numLayers - fullAttentionLayers;
    slidingWindowSize = slidingWindow;
  } else if (slidingWindow) {
    // Pure sliding-window attention (e.g. Mistral)
    attentionType = "hybrid-swa";
    fullAttentionLayers = 0;
    slidingWindowLayers = numLayers;
    slidingWindowSize = slidingWindow;
  } else if (numKvHeads === 1) {
    attentionType = "mqa";
  } else if (numKvHeads === numAttentionHeads) {
    attentionType = "mha";
  }

  const totalExperts =
    toNonNegativeInt(
      cfg.n_routed_experts ?? cfg.num_local_experts ?? cfg.num_experts
    ) ?? 0;
  if (totalExperts > MAX_EXPERTS) {
    throw new HfParseError(
      "out_of_bounds",
      `Expert count exceeds supported bound (totalExperts <= ${MAX_EXPERTS}).`
    );
  }
  const rawActiveExperts =
    toNonNegativeInt(cfg.num_experts_per_tok) ?? (totalExperts > 1 ? 2 : 0);
  const activeExperts =
    totalExperts > 0 ? Math.min(totalExperts, Math.max(1, rawActiveExperts)) : 0;
  const parsedSharedExperts = toNonNegativeInt(cfg.n_shared_experts);
  const sharedExperts = parsedSharedExperts ?? 0;
  const densePrefixLayers = Math.min(
    numLayers,
    toNonNegativeInt(cfg.first_k_dense_replace) ?? 0
  );
  const isMoe = totalExperts > 1 && activeExperts > 0 && densePrefixLayers < numLayers;
  const moeLayers = isMoe ? numLayers - densePrefixLayers : 0;
  const moeIntermediate = toPositiveInt(cfg.moe_intermediate_size) ?? intermediateSize;
  const sharedExpertIntermediate = toPositiveInt(cfg.shared_expert_intermediate_size);

  const embedParams = (tieWordEmbeddings ? 1 : 2) * vocabSize * hiddenSize;
  let attnParamsPerLayer: number;
  if (
    (attentionType === "mla" || attentionType === "hybrid-mla-linear") &&
    kvLoraRank
  ) {
    const qDim = numAttentionHeads * ((qkNopeHeadDim ?? 128) + (qkRopeHeadDim ?? 64));
    const vDim = numAttentionHeads * (vHeadDim ?? 128);
    attnParamsPerLayer =
      hiddenSize * (kvLoraRank + (qkRopeHeadDim ?? 64)) +
      kvLoraRank * (qDim + vDim) +
      hiddenSize * qDim +
      vDim * hiddenSize;
  } else {
    const qProj = hiddenSize * (numAttentionHeads * headDim);
    const kvProj = 2 * hiddenSize * (numKvHeads * headDim);
    const oProj = numAttentionHeads * headDim * hiddenSize;
    attnParamsPerLayer = qProj + kvProj + oProj;
  }

  const denseFfnParams = 3 * hiddenSize * intermediateSize;
  const singleExpertParams = 3 * hiddenSize * moeIntermediate;
  const effectiveSharedCount =
    parsedSharedExperts !== undefined
      ? parsedSharedExperts
      : sharedExpertIntermediate
        ? 1
        : 0;
  const sharedExpertFfnParams = sharedExpertIntermediate
    ? 3 * hiddenSize * sharedExpertIntermediate * effectiveSharedCount
    : effectiveSharedCount * singleExpertParams;

  let totalParams: number;
  let activeParams: number;

  if (isMoe) {
    const denseLayers = numLayers - moeLayers;
    const totalFfn =
      denseLayers * denseFfnParams +
      moeLayers * (totalExperts * singleExpertParams + sharedExpertFfnParams);
    const activeFfn =
      denseLayers * denseFfnParams +
      moeLayers * (activeExperts * singleExpertParams + sharedExpertFfnParams);
    totalParams = embedParams + numLayers * attnParamsPerLayer + totalFfn;
    activeParams = embedParams + numLayers * attnParamsPerLayer + activeFfn;
  } else {
    totalParams = embedParams + numLayers * (attnParamsPerLayer + denseFfnParams);
    activeParams = totalParams;
  }

  if (
    !Number.isFinite(totalParams) ||
    !Number.isFinite(activeParams) ||
    totalParams <= 0 ||
    totalParams > MAX_SAFE_TOTAL_PARAMS
  ) {
    throw new HfParseError(
      "overflow",
      "Estimated parameter count overflowed safe numerical bounds."
    );
  }

  const totalParamsB = Math.max(0.1, Number((totalParams / 1e9).toFixed(2)));
  const activeParamsB = Math.min(
    totalParamsB,
    Math.max(0.1, Number((activeParams / 1e9).toFixed(2)))
  );
  warningCodes.push("estimated_params");
  warnings.push(
    `Estimated ${totalParamsB}B total / ${activeParamsB}B active parameters from config dimensions.`
  );

  const archName =
    Array.isArray(cfg.architectures) && typeof cfg.architectures[0] === "string"
      ? cfg.architectures[0].replace(/ForCausalLM$/, "")
      : undefined;
  const modelTypeName = typeof cfg.model_type === "string" ? cfg.model_type : undefined;
  const labelName =
    customName?.trim() || archName || modelTypeName || "Custom HF Model";

  const attnTag =
    attentionType === "mla"
      ? "MLA"
      : attentionType === "hybrid-mla-linear"
        ? "Hybrid MLA+Linear"
        : attentionType === "hybrid-swa"
          ? "Hybrid SWA"
          : attentionType === "hybrid-linear"
            ? "Hybrid Linear"
            : attentionType.toUpperCase();
  const moeTag = isMoe ? `MoE ${totalExperts}E-${activeExperts}A` : "Dense";

  const qCfg = isPlainObject(cfg.quantization_config)
    ? cfg.quantization_config
    : undefined;
  const qMethod =
    typeof qCfg?.quant_method === "string"
      ? qCfg.quant_method.toLowerCase()
      : undefined;
  const qBits = toPositiveInt(qCfg?.bits);

  let nativePrecision: WeightPrecision = "bf16";
  if (qMethod?.includes("mxfp4")) {
    nativePrecision = "mxfp4";
  } else if (qMethod?.includes("nvfp4") || qMethod?.includes("fp4")) {
    nativePrecision = "nvfp4";
  } else if (
    qBits === 4 ||
    qMethod?.includes("awq") ||
    qMethod?.includes("gptq") ||
    qMethod?.includes("int4")
  ) {
    nativePrecision = "int4";
  } else if (qMethod?.includes("mxfp8")) {
    nativePrecision = "mxfp8";
  } else if (qMethod?.includes("fp8")) {
    nativePrecision = "fp8";
  }

  return {
    spec: {
      id: `custom-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: labelName,
      family: "Custom",
      releaseYear: new Date().getFullYear(),
      specStatus: "preview",
      architectureTag: `${attnTag} · ${moeTag}`,
      totalParamsB,
      activeParamsB,
      numLayers,
      hiddenSize,
      numAttentionHeads,
      numKvHeads,
      headDim,
      maxContext,
      attentionType,
      kvLoraRank,
      qkRopeHeadDim,
      qkNopeHeadDim,
      vHeadDim,
      mlaLayers,
      fullAttentionLayers,
      slidingWindowLayers,
      slidingWindowSize,
      globalHeadDim,
      globalNumKvHeads,
      attentionKEqV,
      kvSharedLayers: kvSharedLayers && kvSharedLayers > 0 ? kvSharedLayers : undefined,
      linearAttentionLayers,
      linearNumHeads,
      linearStateElementsPerLayer,
      linearConvElemsPerLayer,
      dsaTopK,
      isMoe,
      totalExperts: isMoe ? totalExperts : undefined,
      activeExperts: isMoe ? activeExperts : undefined,
      sharedExperts: isMoe ? sharedExperts : undefined,
      moeLayers: isMoe ? moeLayers : undefined,
      nativePrecision,
      notes: "Imported from HuggingFace config.json (estimated parameter counts).",
    },
    warnings,
    warningCodes,
  };
}
