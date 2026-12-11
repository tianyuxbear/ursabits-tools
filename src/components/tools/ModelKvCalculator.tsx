import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronUp,
  ClipboardCopy,
  ExternalLink,
  FileJson,
  Info,
  X,
} from "lucide-react";
import type { GpuSpec } from "../../data/gpus";
import type { KvPrecision, ModelSpec, WeightPrecision } from "../../data/models";
import type {
  ClusterHbmSummaryResult,
  ParallelismMode,
  RecurrentStatePrecision,
} from "../../core/kvCache";
import type { HfWarningCode } from "../../core/hfConfigParser";
import { PRECISION_LABELS } from "../../core/modelParams";
import { buildSizingMarkdownReport } from "../../core/markdownReport";
import {
  getGpuComputeAndRidge,
  mapWeightToComputePrecision,
} from "../../core/roofline";
import {
  formatBytesBinary,
  formatCount,
  formatFlops,
  formatParams,
} from "../../core/format";
import type { Dictionary, Locale } from "../../i18n";
import { MathFormula } from "../shared/MathFormula";
import { MetricCard } from "../shared/MetricCard";
import { SegmentedControl } from "../shared/SegmentedControl";
import { MemoryBar } from "../shared/MemoryBar";
import { ModelPicker } from "../shared/ModelPicker";
import { NumericInput } from "../shared/NumericInput";
import { HfConfigImportModal } from "./HfConfigImportModal";
import { MoeSaturationChart } from "./MoeSaturationChart";

interface ModelKvCalculatorProps {
  models: ModelSpec[];
  selectedModel: ModelSpec;
  onSelectModel: (id: string) => void;
  onAddAndSelectCustomModel: (model: ModelSpec, warningCodes: HfWarningCode[]) => void;
  customModelsCount: number;
  onClearCustomModels: () => void;
  lastImportWarnings: HfWarningCode[];
  onDismissImportWarnings: () => void;
  gpus: GpuSpec[];
  selectedGpu: GpuSpec;
  onSelectGpu: (id: string) => void;
  gpuCount: number;
  onChangeGpuCount: (n: number) => void;
  weightPrecision: WeightPrecision;
  onChangeWeightPrecision: (p: WeightPrecision) => void;
  kvPrecision: KvPrecision;
  onChangeKvPrecision: (p: KvPrecision) => void;
  batchSize: number;
  onChangeBatchSize: (b: number) => void;
  seqLen: number;
  onChangeSeqLen: (s: number) => void;
  includeQuantOverhead: boolean;
  onChangeIncludeQuantOverhead: (v: boolean) => void;
  prefixReusePct: number;
  onChangePrefixReusePct: (v: number) => void;
  pagedOverheadPct: number;
  onChangePagedOverheadPct: (v: number) => void;
  parallelismMode: ParallelismMode;
  onChangeParallelismMode: (mode: ParallelismMode) => void;
  statePrecision: RecurrentStatePrecision;
  onChangeStatePrecision: (sp: RecurrentStatePrecision) => void;
  offloadConditionalMemory: boolean;
  onChangeOffloadConditionalMemory: (v: boolean) => void;
  summary: ClusterHbmSummaryResult;
  locale: Locale;
  getShareUrl: () => string;
  onJumpToRoofline: () => void;
  t: Dictionary;
}

const CONTEXT_PRESETS = [
  { label: "4K", value: 4096 },
  { label: "16K", value: 16384 },
  { label: "64K", value: 65536 },
  { label: "128K", value: 131072 },
  { label: "256K", value: 262144 },
  { label: "1M", value: 1048576 },
];

const BATCH_PRESETS = [1, 4, 16, 32, 64, 128, 256];
const GPU_COUNT_PRESETS = [1, 2, 4, 8, 16, 32, 72];

export function ModelKvCalculator({
  models,
  selectedModel,
  onSelectModel,
  onAddAndSelectCustomModel,
  customModelsCount,
  onClearCustomModels,
  lastImportWarnings,
  onDismissImportWarnings,
  gpus,
  selectedGpu,
  onSelectGpu,
  gpuCount,
  onChangeGpuCount,
  weightPrecision,
  onChangeWeightPrecision,
  kvPrecision,
  onChangeKvPrecision,
  batchSize,
  onChangeBatchSize,
  seqLen,
  onChangeSeqLen,
  includeQuantOverhead,
  onChangeIncludeQuantOverhead,
  prefixReusePct,
  onChangePrefixReusePct,
  pagedOverheadPct,
  onChangePagedOverheadPct,
  parallelismMode,
  onChangeParallelismMode,
  statePrecision,
  onChangeStatePrecision,
  offloadConditionalMemory,
  onChangeOffloadConditionalMemory,
  summary,
  locale,
  getShareUrl,
  onJumpToRoofline,
  t,
}: ModelKvCalculatorProps) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showMath, setShowMath] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [reportCopied, setReportCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCloseImport = useCallback(() => {
    setImportOpen(false);
  }, []);

  const {
    weights,
    kv,
    perGpuHbmBytes,
    runtimeOverheadBytes,
    usedPct,
    fitsInHbm,
    capacity,
  } = summary;

  const groupedGpus = useMemo(() => {
    const dc = gpus.filter(g => g.tier === "datacenter");
    const ws = gpus.filter(g => g.tier === "workstation");
    return [
      { label: t.gpus.tiers.datacenter, list: dc },
      { label: t.gpus.tiers.workstation, list: ws },
    ];
  }, [gpus, t.gpus.tiers]);

  const precisionRidgeCheck = useMemo(
    () =>
      getGpuComputeAndRidge(selectedGpu, mapWeightToComputePrecision(weightPrecision)),
    [selectedGpu, weightPrecision]
  );

  const safeSourceUrl = useMemo(() => {
    if (!selectedModel.sourceUrl) return null;
    try {
      const parsed = new URL(selectedModel.sourceUrl);
      return parsed.protocol === "https:" ? parsed.toString() : null;
    } catch {
      return null;
    }
  }, [selectedModel.sourceUrl]);

  const hasRecurrentState =
    selectedModel.attentionType === "hybrid-linear" ||
    selectedModel.attentionType === "hybrid-mla-linear";
  const hasOffloadableMemory =
    typeof selectedModel.offloadableParamsB === "number" &&
    selectedModel.offloadableParamsB > 0;
  const showHybridKvDetail =
    kv.fixedStateBytesPerSequence > 0 ||
    Math.abs(kv.marginalBytesPerToken - kv.effectiveBytesPerToken) > 1;
  const kvMetaNote = t.modelKv.kvQuantMetaNotes[kvPrecision];
  const exceedsMaxContext = seqLen > selectedModel.maxContext;

  const maxSeqSliderTokens = Math.min(
    10_485_760,
    Math.max(1_048_576, selectedModel.maxContext, seqLen)
  );
  const seqSliderMax = Math.log2(maxSeqSliderTokens);
  const contextPresets = useMemo(
    () =>
      selectedModel.maxContext > 1_048_576
        ? [...CONTEXT_PRESETS, { label: "10M", value: 10_485_760 }]
        : CONTEXT_PRESETS,
    [selectedModel.maxContext]
  );

  const handleCopyMarkdownReport = async () => {
    const report = buildSizingMarkdownReport({
      model: selectedModel,
      gpu: selectedGpu,
      gpuCount,
      weightPrecision,
      kvPrecision,
      batchSize,
      seqLen,
      parallelismMode,
      statePrecision,
      includeQuantScaleOverhead: includeQuantOverhead,
      pagedOverheadPct,
      prefixReuseRatio: prefixReusePct / 100,
      offloadConditionalMemory,
      summary,
      shareUrl: getShareUrl(),
      locale,
    });

    let ok = false;
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(report);
        ok = true;
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      try {
        const textarea = document.createElement("textarea");
        textarea.value = report;
        textarea.setAttribute("readonly", "");
        textarea.style.position = "fixed";
        textarea.style.opacity = "0";
        document.body.appendChild(textarea);
        textarea.select();
        ok = document.execCommand("copy");
        document.body.removeChild(textarea);
      } catch {
        ok = false;
      }
    }
    if (ok) {
      setReportCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setReportCopied(false);
        copyTimerRef.current = null;
      }, 2000);
    }
  };

  const kvSublabel = showHybridKvDetail
    ? `${t.modelKv.marginalPerTok}: ${formatBytesBinary(kv.marginalBytesPerToken, 1)}${
        kv.fixedStateBytesPerSequence > 0
          ? ` · ${t.modelKv.fixedStatePerSeq}: ${formatBytesBinary(kv.fixedStateBytesPerSequence, 1)}`
          : ""
      } · ${t.modelKv.oneSeqPrefix}: ${formatBytesBinary(kv.bytesPerSequenceRaw)}`
    : `${t.modelKv.kvPerToken}: ${formatBytesBinary(kv.effectiveBytesPerToken, 1)} · ${t.modelKv.oneSeqPrefix}: ${formatBytesBinary(kv.bytesPerSequenceRaw)}`;

  return (
    <section className="space-y-6">
      {/* Section Header */}
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-foreground text-xl font-semibold tracking-tight sm:text-2xl">
            {t.modelKv.title}
          </h1>
          <p className="text-muted-foreground mt-1 max-w-3xl text-sm">
            {t.modelKv.subtitle}
          </p>
        </div>
        <button
          type="button"
          onClick={() => setImportOpen(true)}
          className="border-border bg-surface text-foreground hover:border-accent hover:text-accent inline-flex shrink-0 items-center gap-1.5 self-start rounded-md border px-3 py-1.5 text-xs font-medium transition-colors sm:self-auto"
        >
          <FileJson className="size-3.5" />
          <span>{t.modelKv.importConfig}</span>
        </button>
      </div>

      {/* Main 2-column Workbench */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Configuration Controls */}
        <div className="space-y-4 lg:col-span-5">
          <div className="bg-surface border-border space-y-4 rounded-lg border p-4">
            <div>
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
                <label
                  htmlFor="model-select"
                  className="text-muted-foreground text-xs font-semibold tracking-wide uppercase"
                >
                  {t.modelKv.modelSection}
                </label>
                <div className="flex items-center gap-1.5">
                  {selectedModel.specStatus === "preview" && (
                    <span className="bg-viz-amber/15 text-viz-amber rounded px-1.5 py-0.5 text-[10px] font-semibold">
                      {t.common.preview}
                    </span>
                  )}
                  <span className="bg-accent-soft text-accent rounded px-2 py-0.5 text-[11px] font-medium">
                    {selectedModel.architectureTag}
                  </span>
                </div>
              </div>
              <ModelPicker
                id="model-select"
                models={models}
                selectedModel={selectedModel}
                onSelectModel={onSelectModel}
                variant="full"
                ariaLabel={t.modelKv.modelSection}
                t={t}
              />

              <div className="text-muted-foreground mt-2.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] tabular-nums">
                <span>L={selectedModel.numLayers}</span>
                <span>H={selectedModel.hiddenSize}</span>
                <span>
                  Heads={selectedModel.numAttentionHeads}
                  {selectedModel.attentionType === "mla" ||
                  selectedModel.attentionType === "mla-shared" ||
                  selectedModel.attentionType === "hybrid-mla-linear"
                    ? selectedModel.kvCompressedElemsPerToken
                      ? ` (e_eff=${selectedModel.kvCompressedElemsPerToken})`
                      : ` (d_c=${selectedModel.kvLoraRank ?? 512}, d_R=${selectedModel.qkRopeHeadDim ?? 64})`
                    : selectedModel.attentionType === "csa-hca"
                      ? ` (KV=${selectedModel.numKvHeads}, e_eff=${selectedModel.kvCompressedElemsPerToken ?? "—"})`
                      : ` / KV=${selectedModel.numKvHeads}`}
                </span>
                <span>d_h={selectedModel.headDim}</span>
              </div>

              {hasOffloadableMemory && (
                <div className="bg-background border-border mt-2.5 rounded-md border px-2.5 py-2">
                  <label className="text-foreground inline-flex cursor-pointer items-start gap-2 text-[11px]">
                    <input
                      type="checkbox"
                      checked={offloadConditionalMemory}
                      onChange={e => onChangeOffloadConditionalMemory(e.target.checked)}
                      className="accent-accent mt-0.5 rounded"
                    />
                    <span>
                      <span className="font-medium">
                        {t.modelKv.offloadToggleLabel}
                      </span>
                      <span className="text-viz-cyan block text-[10px]">
                        {selectedModel.offloadableLabel ??
                          `${t.modelKv.pleNote} (~${selectedModel.offloadableParamsB}B)`}
                      </span>
                    </span>
                  </label>
                </div>
              )}
            </div>

            {/* Weight Precision (2026 Microscaling formats) */}
            <div className="space-y-1.5">
              <span className="text-muted-foreground block text-xs font-medium">
                {t.modelKv.weightPrecision}
              </span>
              <SegmentedControl
                ariaLabel={t.modelKv.weightPrecision}
                value={weightPrecision}
                onChange={onChangeWeightPrecision}
                options={[
                  { value: "bf16", label: "BF16" },
                  { value: "fp8", label: "FP8" },
                  { value: "mxfp8", label: "MXFP8" },
                  { value: "nvfp4", label: "NVFP4" },
                  { value: "mxfp4", label: "MXFP4" },
                  { value: "int4", label: "INT4" },
                ]}
              />
              {precisionRidgeCheck.fallbackFrom && (
                <p className="text-viz-amber flex items-start gap-1.5 pt-0.5 text-[11px]">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <span>
                    {t.modelKv.precisionFallbackHint}{" "}
                    <strong>
                      {precisionRidgeCheck.effectiveComputePrecision.toUpperCase()}
                    </strong>
                    .
                  </span>
                </p>
              )}
            </div>

            {/* KV Precision */}
            <div className="space-y-1.5">
              <span className="text-muted-foreground block text-xs font-medium">
                {t.modelKv.kvPrecision}
              </span>
              <SegmentedControl
                ariaLabel={t.modelKv.kvPrecision}
                value={kvPrecision}
                onChange={onChangeKvPrecision}
                options={[
                  { value: "bf16", label: "BF16 (2B)" },
                  { value: "fp8", label: "FP8 (1B)" },
                  { value: "int8", label: "INT8 (1B)" },
                  { value: "int4", label: "INT4 (0.5B)" },
                ]}
              />
            </div>

            {/* Recurrent State Dtype (shown on hybrid linear/SSM models) */}
            {hasRecurrentState && (
              <div className="space-y-1.5">
                <span className="text-muted-foreground block text-xs font-medium">
                  {t.modelKv.statePrecisionLabel}
                </span>
                <SegmentedControl
                  ariaLabel={t.modelKv.statePrecisionLabel}
                  value={statePrecision}
                  onChange={onChangeStatePrecision}
                  options={[
                    { value: "fp32", label: "FP32 (4B)" },
                    { value: "bf16", label: "BF16 (2B)" },
                  ]}
                />
              </div>
            )}

            {/* Context Length */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="seq-input"
                  className="text-muted-foreground text-xs font-medium"
                >
                  {t.modelKv.contextLength}
                </label>
                <NumericInput
                  id="seq-input"
                  min={128}
                  max={10_485_760}
                  step={1024}
                  integer
                  value={seqLen}
                  onChange={onChangeSeqLen}
                  className="bg-background border-border text-foreground focus:border-accent w-28 rounded border px-2 py-0.5 text-right text-xs font-medium"
                />
              </div>
              <input
                type="range"
                aria-label={t.modelKv.contextLength}
                min={7}
                max={seqSliderMax}
                step={0.05}
                value={Math.min(
                  seqSliderMax,
                  Math.max(7, Math.log2(Math.max(128, seqLen)))
                )}
                onChange={e => {
                  const exp = Number(e.target.value);
                  const next =
                    exp >= seqSliderMax - 0.05
                      ? maxSeqSliderTokens
                      : Math.min(maxSeqSliderTokens, Math.round(Math.pow(2, exp)));
                  onChangeSeqLen(next);
                }}
                className="w-full"
              />
              <div className="flex flex-wrap gap-1">
                {contextPresets.map(p => (
                  <button
                    key={p.value}
                    type="button"
                    onClick={() => onChangeSeqLen(p.value)}
                    className={`rounded border px-2 py-0.5 text-[11px] font-medium tabular-nums transition-colors ${
                      seqLen === p.value
                        ? "border-accent bg-accent-soft text-accent"
                        : "border-border bg-background text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Batch Size */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="batch-input"
                  className="text-muted-foreground text-xs font-medium"
                >
                  {t.modelKv.batchSize}
                </label>
                <NumericInput
                  id="batch-input"
                  min={1}
                  max={4096}
                  step={1}
                  integer
                  value={batchSize}
                  onChange={onChangeBatchSize}
                  className="bg-background border-border text-foreground focus:border-accent w-24 rounded border px-2 py-0.5 text-right text-xs font-medium"
                />
              </div>
              <input
                type="range"
                aria-label={t.modelKv.batchSize}
                min={0}
                max={12}
                step={0.1}
                value={Math.min(12, Math.max(0, Math.log2(Math.max(1, batchSize))))}
                onChange={e =>
                  onChangeBatchSize(
                    Math.min(
                      4096,
                      Math.max(1, Math.round(Math.pow(2, Number(e.target.value))))
                    )
                  )
                }
                className="w-full"
              />
              <div className="flex flex-wrap gap-1">
                {BATCH_PRESETS.map(b => (
                  <button
                    key={b}
                    type="button"
                    onClick={() => onChangeBatchSize(b)}
                    className={`rounded border px-2 py-0.5 text-[11px] font-medium tabular-nums transition-colors ${
                      batchSize === b
                        ? "border-accent bg-accent-soft text-accent"
                        : "border-border bg-background text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    B={b}
                  </button>
                ))}
              </div>
            </div>

            {/* Advanced */}
            <div className="border-border border-t pt-3">
              <button
                type="button"
                aria-expanded={showAdvanced}
                onClick={() => setShowAdvanced(v => !v)}
                className="text-muted-foreground hover:text-foreground flex w-full items-center justify-between text-xs font-medium"
              >
                <span>{t.modelKv.advanced}</span>
                {showAdvanced ? (
                  <ChevronUp className="size-3.5" />
                ) : (
                  <ChevronDown className="size-3.5" />
                )}
              </button>
              {showAdvanced && (
                <div className="mt-3 space-y-3">
                  <div>
                    <div className="flex justify-between text-xs">
                      <span className="text-muted-foreground">
                        {t.modelKv.prefixReuse}
                      </span>
                      <span className="font-medium tabular-nums">
                        {prefixReusePct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      aria-label={t.modelKv.prefixReuse}
                      min={0}
                      max={95}
                      step={5}
                      value={prefixReusePct}
                      onChange={e => onChangePrefixReusePct(Number(e.target.value))}
                      className="mt-1 w-full"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs">
                      <span className="text-muted-foreground">
                        {t.modelKv.pagedOverhead}
                      </span>
                      <span className="font-medium tabular-nums">
                        {pagedOverheadPct}%
                      </span>
                    </div>
                    <input
                      type="range"
                      aria-label={t.modelKv.pagedOverhead}
                      min={0}
                      max={30}
                      step={1}
                      value={pagedOverheadPct}
                      onChange={e => onChangePagedOverheadPct(Number(e.target.value))}
                      className="mt-1 w-full"
                    />
                  </div>
                  <label className="text-muted-foreground hover:text-foreground inline-flex cursor-pointer items-center gap-1.5 pt-0.5 text-xs">
                    <input
                      type="checkbox"
                      checked={includeQuantOverhead}
                      onChange={e => onChangeIncludeQuantOverhead(e.target.checked)}
                      className="accent-accent rounded"
                    />
                    <span>{t.modelKv.quantScaleOverhead}</span>
                  </label>
                </div>
              )}
            </div>
          </div>

          {/* Target Hardware Card */}
          <div className="bg-surface border-border space-y-3 rounded-lg border p-4">
            <div className="flex items-center justify-between">
              <label
                htmlFor="gpu-target-select"
                className="text-muted-foreground text-xs font-semibold tracking-wide uppercase"
              >
                {t.modelKv.deploymentTarget}
              </label>
              <span className="text-muted-foreground text-[11px] tabular-nums">
                {selectedGpu.memoryGb * gpuCount} {t.modelKv.gibTotal}
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-4">
              <select
                id="gpu-target-select"
                value={selectedGpu.id}
                onChange={e => onSelectGpu(e.target.value)}
                className="bg-background border-border text-foreground focus:border-accent rounded-md border px-2.5 py-1.5 text-sm font-medium sm:col-span-3"
              >
                {groupedGpus.map(group => (
                  <optgroup key={group.label} label={group.label}>
                    {group.list.map(g => (
                      <option key={g.id} value={g.id}>
                        {g.name} ({g.memoryGb} GiB)
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
              <div className="flex items-center gap-1.5 sm:col-span-1">
                <span className="text-muted-foreground text-xs">×</span>
                <NumericInput
                  min={1}
                  max={1024}
                  step={1}
                  integer
                  ariaLabel={`${t.modelKv.deploymentTarget} N`}
                  value={gpuCount}
                  onChange={onChangeGpuCount}
                  className="bg-background border-border text-foreground focus:border-accent w-full rounded-md border px-2.5 py-1.5 text-sm font-medium"
                />
              </div>
            </div>
            <div className="flex flex-wrap gap-1">
              {GPU_COUNT_PRESETS.map(n => (
                <button
                  key={n}
                  type="button"
                  onClick={() => onChangeGpuCount(n)}
                  className={`rounded border px-2 py-0.5 text-[11px] font-medium tabular-nums transition-colors ${
                    gpuCount === n
                      ? "border-accent bg-accent-soft text-accent"
                      : "border-border bg-background text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {n}×
                </button>
              ))}
            </div>

            {/* Parallelism Mode (TP vs DP-Attn + EP) */}
            <div className="border-border flex flex-wrap items-center justify-between gap-2 border-t pt-3">
              <span className="text-muted-foreground text-xs font-medium">
                {t.modelKv.parallelismLabel}
              </span>
              <SegmentedControl
                ariaLabel={t.modelKv.parallelismLabel}
                value={parallelismMode}
                onChange={onChangeParallelismMode}
                options={[
                  { value: "tp", label: t.modelKv.tpMode },
                  { value: "dp-ep", label: t.modelKv.dpEpMode },
                ]}
              />
            </div>
          </div>
        </div>

        {/* Right: Results, Breakdown, MoE Curve & Cross-Tool Actions */}
        <div className="space-y-4 lg:col-span-7">
          {lastImportWarnings.length > 0 && (
            <div className="bg-surface border-border-accent/60 flex items-start justify-between gap-3 rounded-lg border px-3.5 py-2.5 text-xs">
              <div className="space-y-0.5">
                <div className="text-accent font-semibold">
                  {t.modelKv.importWarningsTitle}
                </div>
                {lastImportWarnings.map((code, idx) => (
                  <p key={`${code}-${idx}`} className="text-muted-foreground">
                    {t.modelKv.importWarnings[code]}
                    {code === "estimated_params" && (
                      <span className="tabular-nums">
                        {" "}
                        ({formatParams(selectedModel.totalParamsB)} /{" "}
                        {formatParams(selectedModel.activeParamsB)}{" "}
                        {t.modelKv.activeUnit})
                      </span>
                    )}
                  </p>
                ))}
              </div>
              <button
                type="button"
                onClick={onDismissImportWarnings}
                aria-label={t.common.close}
                className="text-muted-foreground hover:text-foreground shrink-0 rounded p-0.5"
              >
                <X className="size-3.5" />
              </button>
            </div>
          )}

          {(exceedsMaxContext || kv.tpExceedsQueryHeads) && (
            <div
              role="status"
              className="bg-viz-amber/10 border-viz-amber/35 text-viz-amber space-y-1.5 rounded-lg border px-3.5 py-2.5 text-xs"
            >
              {exceedsMaxContext && (
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <span className="tabular-nums">
                    {t.modelKv.maxContextWarning} ({seqLen.toLocaleString("en-US")} &gt;{" "}
                    {selectedModel.maxContext.toLocaleString("en-US")}{" "}
                    {t.modelKv.tokUnit}).
                  </span>
                </div>
              )}
              {kv.tpExceedsQueryHeads && (
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <span className="tabular-nums">
                    {t.modelKv.tpExceedsHeadsWarning} (TP={kv.effectiveTp} &gt;{" "}
                    {selectedModel.numAttentionHeads}).
                  </span>
                </div>
              )}
            </div>
          )}

          {/* 4 Primary KPI Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <MetricCard
              label={t.modelKv.kvTotalTitle}
              value={formatBytesBinary(kv.totalBatchBytes)}
              sublabel={kvSublabel}
              accentColor="cyan"
              badge={
                <span className="bg-background border-border text-viz-cyan shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase">
                  {selectedModel.attentionType}
                </span>
              }
              footer={
                <div className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">{t.modelKv.kvPerGpu}</span>
                  <span className="text-foreground font-semibold whitespace-nowrap tabular-nums">
                    {formatBytesBinary(kv.perGpuBytes)}
                    {kv.isReplicatedAcrossTp && gpuCount > 1 && (
                      <span
                        className="text-muted-foreground ml-1 text-[10px]"
                        title={t.modelKv.mlaReplicatedNote}
                      >
                        ({t.modelKv.replicatedTag})
                      </span>
                    )}
                  </span>
                </div>
              }
            />

            <MetricCard
              label={t.modelKv.weightsTitle}
              value={formatBytesBinary(weights.gpuClusterWeightBytes)}
              sublabel={`${formatParams(selectedModel.totalParamsB)} ${t.modelKv.totalUnit} · ${weights.bytesPerParamEffective.toFixed(3)} B/p (${PRECISION_LABELS[weightPrecision]})${
                weights.hostOffloadedBytes > 0
                  ? ` · ${t.modelKv.offloadedHostNote}: ${formatBytesBinary(weights.hostOffloadedBytes)} (${weights.hostTablePrecision.toUpperCase()})`
                  : ""
              }`}
              accentColor="orange"
              footer={
                <div className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">
                    {t.modelKv.weightsPerGpu}
                  </span>
                  <span className="text-foreground font-semibold whitespace-nowrap tabular-nums">
                    {formatBytesBinary(weights.perGpuWeightBytes)}
                  </span>
                </div>
              }
            />

            <MetricCard
              label={t.modelKv.activeParamsTitle}
              value={`${formatParams(weights.activeParamsPerTokenB)} / ${t.modelKv.tokUnit}`}
              sublabel={`${weights.activeRatioPct.toFixed(1)}% ${t.modelKv.activeUnit} · ${formatFlops(weights.linearFlopsPerToken)}/${t.modelKv.tokUnit} ${t.modelKv.linearUnit}`}
              accentColor="neutral"
              badge={
                <span className="bg-background border-border text-muted-foreground shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-semibold">
                  {selectedModel.isMoe ? "MoE" : t.modelKv.denseBadge}
                </span>
              }
              footer={
                <div className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">
                    {t.modelKv.uniqueReadAtBatch} (B={batchSize})
                  </span>
                  <span className="text-foreground font-semibold whitespace-nowrap tabular-nums">
                    {formatParams(weights.uniqueParamsReadAtBatchB)} (
                    {formatBytesBinary(weights.weightBytesReadAtBatch)})
                  </span>
                </div>
              }
            />

            <MetricCard
              label={t.modelKv.hbmFitTitle}
              value={fitsInHbm ? t.modelKv.fits : t.modelKv.oom}
              sublabel={`${gpuCount}× ${selectedGpu.name} (${selectedGpu.memoryGb * gpuCount} GiB)`}
              accentColor={fitsInHbm ? "emerald" : "rose"}
              badge={
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold tabular-nums ${
                    fitsInHbm
                      ? "bg-viz-emerald/15 text-viz-emerald"
                      : "bg-viz-rose/15 text-viz-rose"
                  }`}
                >
                  {Number.isFinite(usedPct) ? `${usedPct.toFixed(0)}%` : "—"}
                </span>
              }
              footer={
                <div className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">
                    {t.modelKv.maxConcurrentSeq}
                  </span>
                  <span className="text-foreground font-semibold whitespace-nowrap tabular-nums">
                    {formatCount(capacity.maxConcurrentSequences)} {t.modelKv.seqsUnit}{" "}
                    ({formatCount(capacity.maxTotalTokens)} {t.modelKv.tokUnit})
                  </span>
                </div>
              }
            />
          </div>

          {/* Per-GPU HBM Breakdown Stacked Bar */}
          <MemoryBar
            title={`${t.modelKv.hbmBreakdown} (${selectedGpu.name})`}
            capacityBytes={perGpuHbmBytes}
            freeLabel={t.modelKv.freeLabel}
            exceedsHbmTitle={t.modelKv.exceedsHbm}
            segments={[
              {
                label: t.modelKv.weightsLabel,
                bytes: weights.perGpuWeightBytes,
                colorClass: "bg-viz-orange",
                dotClass: "bg-viz-orange",
              },
              {
                label: t.modelKv.kvLabel,
                bytes: kv.perGpuBytes,
                colorClass: "bg-viz-cyan",
                dotClass: "bg-viz-cyan",
              },
              {
                label: t.modelKv.overheadLabel,
                bytes: runtimeOverheadBytes,
                colorClass: "bg-muted-foreground/45",
                dotClass: "bg-muted-foreground/45",
              },
            ]}
          />

          {/* MoE Weight-Read Saturation Chart */}
          <MoeSaturationChart
            model={selectedModel}
            batchSize={batchSize}
            sharedParamsB={weights.sharedParamsB}
            routedExpertPoolParamsB={weights.routedExpertPoolParamsB}
            expectedHitExperts={weights.expectedHitExperts}
            totalRoutedExperts={weights.totalRoutedExperts}
            uniqueParamsReadAtBatchB={weights.uniqueParamsReadAtBatchB}
            t={t}
          />

          {/* Primary Actions: Copy Markdown RFC Report & Roofline Deep Dive */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleCopyMarkdownReport}
              className="border-border bg-surface text-foreground hover:border-accent hover:text-accent inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors"
            >
              {reportCopied ? (
                <>
                  <Check className="text-viz-emerald size-3.5" />
                  <span className="text-viz-emerald">{t.modelKv.markdownCopied}</span>
                </>
              ) : (
                <>
                  <ClipboardCopy className="size-3.5" />
                  <span>{t.modelKv.copyMarkdown}</span>
                </>
              )}
            </button>
            <span className="sr-only" role="status" aria-live="polite">
              {reportCopied ? t.modelKv.markdownCopied : ""}
            </span>
            <button
              type="button"
              onClick={onJumpToRoofline}
              className="border-border-accent bg-accent-soft text-accent hover:bg-accent hover:text-accent-foreground inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors"
            >
              <Activity className="size-3.5" />
              <span>{t.modelKv.openRoofline}</span>
              <ArrowRight className="size-3.5" />
            </button>
          </div>

          {/* Collapsible Show the Math & Model Notes */}
          <div className="bg-surface border-border rounded-lg border">
            <button
              type="button"
              aria-expanded={showMath}
              onClick={() => setShowMath(v => !v)}
              className="text-foreground flex w-full items-center justify-between px-4 py-3 text-xs font-semibold tracking-wide uppercase"
            >
              <span className="inline-flex items-center gap-1.5">
                <Info className="text-accent size-3.5" />
                {showMath ? t.common.hideMath : t.common.showMath}
              </span>
              {showMath ? (
                <ChevronUp className="size-4" />
              ) : (
                <ChevronDown className="size-4" />
              )}
            </button>
            {showMath && (
              <div className="border-border space-y-4 border-t px-4 py-4 text-xs">
                <div>
                  <div className="text-muted-foreground mb-1 font-semibold uppercase">
                    {t.modelKv.kvFormula}
                  </div>
                  <MathFormula latex={kv.formulaLatex} />
                  {kvMetaNote && (
                    <p className="text-muted-foreground mt-1 text-[11px]">
                      {kvMetaNote}
                    </p>
                  )}
                </div>
                <div>
                  <div className="text-muted-foreground mb-1 font-semibold uppercase">
                    {t.modelKv.moeFormula}
                  </div>
                  <MathFormula latex={weights.formulaLatex} />
                </div>
                {selectedModel.notes && (
                  <p className="text-muted-foreground leading-relaxed">
                    <span className="text-foreground font-medium">
                      {t.common.notes}:{" "}
                    </span>
                    {selectedModel.notes}
                  </p>
                )}
                {safeSourceUrl && (
                  <a
                    href={safeSourceUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-accent inline-flex items-center gap-1 hover:underline"
                  >
                    <span>{t.common.source}</span>
                    <ExternalLink className="size-3" />
                  </a>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* HuggingFace config.json Import Modal */}
      <HfConfigImportModal
        open={importOpen}
        onClose={handleCloseImport}
        onImportSpec={onAddAndSelectCustomModel}
        customModelsCount={customModelsCount}
        onClearCustomModels={onClearCustomModels}
        t={t}
      />
    </section>
  );
}
