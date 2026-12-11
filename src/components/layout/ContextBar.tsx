import { useMemo } from "react";
import { Cpu, Layers } from "lucide-react";
import type { GpuSpec } from "../../data/gpus";
import type { KvPrecision, ModelSpec, WeightPrecision } from "../../data/models";
import type { ToolTab } from "../../core/urlState";
import { PRECISION_LABELS } from "../../core/modelParams";
import type { Dictionary } from "../../i18n";
import { ModelPicker } from "../shared/ModelPicker";

interface ContextBarProps {
  models: ModelSpec[];
  model: ModelSpec;
  onSelectModel: (id: string) => void;
  gpus: GpuSpec[];
  gpu: GpuSpec;
  onSelectGpu: (id: string) => void;
  gpuCount: number;
  onChangeGpuCount: (n: number) => void;
  weightPrecision: WeightPrecision;
  onChangeWeightPrecision: (p: WeightPrecision) => void;
  kvPrecision: KvPrecision;
  batchSize: number;
  seqLen: number;
  fitsInHbm: boolean;
  usedPct: number;
  onSelectTab: (tab: ToolTab) => void;
  t: Dictionary;
}

const WEIGHT_PRECISION_OPTIONS: WeightPrecision[] = [
  "bf16",
  "fp8",
  "mxfp8",
  "nvfp4",
  "mxfp4",
  "int4",
];

const BASE_GPU_COUNTS = [1, 2, 4, 8, 16, 32, 64, 72, 128, 256, 512, 1024];

export function ContextBar({
  models,
  model,
  onSelectModel,
  gpus,
  gpu,
  onSelectGpu,
  gpuCount,
  onChangeGpuCount,
  weightPrecision,
  onChangeWeightPrecision,
  kvPrecision,
  batchSize,
  seqLen,
  fitsInHbm,
  usedPct,
  onSelectTab,
  t,
}: ContextBarProps) {
  const groupedGpus = useMemo(() => {
    return [
      {
        label: t.gpus.tiers.datacenter,
        list: gpus.filter(g => g.tier === "datacenter"),
      },
      {
        label: t.gpus.tiers.workstation,
        list: gpus.filter(g => g.tier === "workstation"),
      },
    ];
  }, [gpus, t.gpus.tiers]);

  const gpuCountOptions = useMemo(() => {
    if (BASE_GPU_COUNTS.includes(gpuCount)) return BASE_GPU_COUNTS;
    return [...BASE_GPU_COUNTS, gpuCount].sort((a, b) => a - b);
  }, [gpuCount]);

  return (
    <div className="bg-surface-sunken border-border border-b">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-3 gap-y-1.5 px-4 py-2 text-xs sm:px-6">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5">
          <span className="text-muted-foreground hidden text-[10px] font-semibold tracking-wider uppercase md:inline">
            {t.contextBar.label}
          </span>

          {/* Inline Model Quick-Switcher */}
          <div className="inline-flex min-w-0 items-center gap-1">
            <Layers className="text-accent size-3 shrink-0" />
            <ModelPicker
              models={models}
              selectedModel={model}
              onSelectModel={onSelectModel}
              variant="compact"
              ariaLabel={t.modelKv.modelSection}
              t={t}
            />
          </div>

          {/* Inline Weight Precision Quick-Switcher */}
          <select
            aria-label={t.modelKv.weightPrecision}
            value={weightPrecision}
            onChange={e => onChangeWeightPrecision(e.target.value as WeightPrecision)}
            className="bg-surface border-border text-muted-foreground hover:border-accent hover:text-foreground focus:border-accent rounded border px-1.5 py-0.5 text-[10px] font-semibold transition-colors"
          >
            {WEIGHT_PRECISION_OPTIONS.map(p => (
              <option key={p} value={p}>
                W:{PRECISION_LABELS[p]}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => onSelectTab("model-kv")}
            className="bg-surface border-border text-muted-foreground hover:border-accent hover:text-accent rounded border px-1.5 py-0.5 text-[10px] font-medium transition-colors"
            title={t.modelKv.kvPrecision}
          >
            KV:{kvPrecision.toUpperCase()}
          </button>

          <span className="text-muted-foreground/50">×</span>

          {/* Inline Cluster Size + GPU Quick-Switcher */}
          <div className="inline-flex min-w-0 items-center gap-1">
            <Cpu className="text-viz-cyan size-3 shrink-0" />
            <select
              aria-label={`${t.modelKv.deploymentTarget} N`}
              value={gpuCount}
              onChange={e => onChangeGpuCount(Number(e.target.value))}
              className="bg-surface border-border text-foreground hover:border-viz-cyan focus:border-viz-cyan rounded border px-1 py-0.5 text-[11px] font-semibold tabular-nums transition-colors"
            >
              {gpuCountOptions.map(n => (
                <option key={n} value={n}>
                  {n}×
                </option>
              ))}
            </select>
            <select
              aria-label={t.gpus.columns.gpu}
              value={gpu.id}
              onChange={e => onSelectGpu(e.target.value)}
              className="bg-surface border-border text-foreground hover:border-viz-cyan focus:border-viz-cyan max-w-[155px] truncate rounded border px-1.5 py-0.5 text-[11px] font-medium transition-colors sm:max-w-[200px]"
            >
              {groupedGpus.map(group => (
                <optgroup key={group.label} label={group.label}>
                  {group.list.map(g => (
                    <option key={g.id} value={g.id}>
                      {g.name}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>
        </div>

        <div className="flex items-center gap-2 tabular-nums">
          <button
            type="button"
            onClick={() => onSelectTab("model-kv")}
            className="text-muted-foreground hover:text-foreground text-[11px] transition-colors"
          >
            B={batchSize} · S={seqLen.toLocaleString("en-US")}
          </button>
          <button
            type="button"
            onClick={() => onSelectTab("model-kv")}
            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold whitespace-nowrap ${
              fitsInHbm
                ? "bg-viz-emerald/15 text-viz-emerald"
                : "bg-viz-rose/15 text-viz-rose"
            }`}
          >
            {fitsInHbm ? t.contextBar.fits : t.contextBar.oom} (
            {Number.isFinite(usedPct) ? `${usedPct.toFixed(0)}%` : "—"})
          </button>
        </div>
      </div>
    </div>
  );
}
