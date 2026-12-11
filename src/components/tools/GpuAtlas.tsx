import { Fragment, useCallback, useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import type { GpuSpec, HardwareTier, Vendor } from "../../data/gpus";
import {
  getEffectiveGpuPeakTflops,
  getGpuComputeAndRidge,
  type ComputePrecision,
} from "../../core/roofline";
import type { Dictionary } from "../../i18n";
import { SegmentedControl } from "../shared/SegmentedControl";

interface GpuAtlasProps {
  gpus: GpuSpec[];
  activeGpuId: string;
  onSelectActiveGpu: (id: string) => void;
  t: Dictionary;
}

type RidgePrecisionOption = "fp4" | "fp8" | "bf16";

type SortKey =
  | "memoryGb"
  | "memoryBandwidthTbs"
  | "bf16"
  | "fp8"
  | "fp4"
  | "ridge"
  | "scaleUpBwBiGbs"
  | "tdpW";

const COMPARE_PRESET_DEFS = [
  {
    key: "blackwellRubinMi455x" as const,
    ids: ["gb300-nvl72", "rubin-vr200", "mi450-mi455x"],
  },
  {
    key: "h200H20B200" as const,
    ids: ["h200-sxm", "h20-sxm-141g", "b200-sxm"],
  },
  {
    key: "ascend910c950" as const,
    ids: ["ascend-910c", "ascend-950pr", "ascend-950dt"],
  },
];

function isSafeHttpsUrl(url?: string): boolean {
  if (!url) return false;
  try {
    return new URL(url).protocol === "https:";
  } catch {
    return false;
  }
}

export function GpuAtlas({ gpus, activeGpuId, onSelectActiveGpu, t }: GpuAtlasProps) {
  const [tierFilter, setTierFilter] = useState<"all" | HardwareTier>("datacenter");
  const [vendorFilter, setVendorFilter] = useState<"ALL" | Vendor>("ALL");
  const [sparsityMode, setSparsityMode] = useState<"dense" | "sparse">("dense");
  const [ridgePrec, setRidgePrec] = useState<RidgePrecisionOption>("fp4");
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("fp4");
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  // Collapsed by default so the main spec table starts right above the fold
  const [compareIds, setCompareIds] = useState<string[]>([]);

  const useSparsity = sparsityMode === "sparse";

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir(d => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(key);
      setSortDir("desc");
    }
  };

  const toggleCompare = (id: string) => {
    setCompareIds(prev => {
      if (prev.includes(id)) return prev.filter(x => x !== id);
      if (prev.length >= 4) return [...prev.slice(1), id];
      return [...prev, id];
    });
  };

  const applyPreset = (ids: string[]) => {
    const validIds = ids.filter(id => gpus.some(g => g.id === id));
    const isSame =
      validIds.length === compareIds.length &&
      validIds.every((id, i) => compareIds[i] === id);
    setCompareIds(isSame ? [] : validIds);
  };

  const getPeakTflops = useCallback(
    (g: GpuSpec, prec: ComputePrecision): number | null =>
      getEffectiveGpuPeakTflops(g, prec, useSparsity),
    [useSparsity]
  );

  const filteredGpus = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = gpus.filter(g => {
      if (tierFilter !== "all" && g.tier !== tierFilter) return false;
      if (vendorFilter !== "ALL" && g.vendor !== vendorFilter) return false;
      if (!q) return true;
      return (
        g.name.toLowerCase().includes(q) ||
        g.arch.toLowerCase().includes(q) ||
        g.memoryType.toLowerCase().includes(q) ||
        g.lowPrecisionFormats.toLowerCase().includes(q) ||
        g.scaleUpType.toLowerCase().includes(q)
      );
    });

    const getSortValue = (g: GpuSpec): number | null => {
      switch (sortKey) {
        case "memoryGb":
          return g.memoryGb;
        case "memoryBandwidthTbs":
          return g.memoryBandwidthTbs;
        case "bf16":
          return getPeakTflops(g, "bf16");
        case "fp8":
          return getPeakTflops(g, "fp8");
        case "fp4":
          return getPeakTflops(g, "fp4");
        case "ridge":
          return getGpuComputeAndRidge(g, ridgePrec, useSparsity).ridgeOpsPerByte;
        case "scaleUpBwBiGbs":
          return g.scaleUpBwBiGbs > 0 ? g.scaleUpBwBiGbs : null;
        case "tdpW":
          return g.tdpW;
      }
    };

    return [...list].sort((a, b) => {
      const va = getSortValue(a);
      const vb = getSortValue(b);
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      const diff = va - vb;
      return sortDir === "desc" ? -diff : diff;
    });
  }, [
    gpus,
    tierFilter,
    vendorFilter,
    search,
    sortKey,
    sortDir,
    useSparsity,
    ridgePrec,
    getPeakTflops,
  ]);

  const comparedGpus = useMemo(
    () =>
      compareIds
        .map(id => gpus.find(g => g.id === id))
        .filter((g): g is GpuSpec => Boolean(g)),
    [compareIds, gpus]
  );

  const renderSortIcon = (key: SortKey) => {
    if (sortKey !== key) return null;
    return sortDir === "desc" ? (
      <ArrowDown className="inline size-3 shrink-0" aria-hidden="true" />
    ) : (
      <ArrowUp className="inline size-3 shrink-0" aria-hidden="true" />
    );
  };

  const getAriaSort = (key: SortKey): "ascending" | "descending" | "none" => {
    if (sortKey !== key) return "none";
    return sortDir === "desc" ? "descending" : "ascending";
  };

  const formatTflops = (v: number | null) => {
    if (v === null) return "—";
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)} EF`;
    if (v >= 1000) return `${(v / 1000).toFixed(2)} PF`;
    return `${v.toFixed(0)} TF`;
  };

  // Adaptive comparison grid: use lg:grid-cols-2 xl:grid-cols-4 so 4-card labels never clip at 1024px
  const diffGridCols =
    comparedGpus.length === 2
      ? "grid-cols-1 sm:grid-cols-2"
      : comparedGpus.length === 3
        ? "grid-cols-1 sm:grid-cols-3"
        : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-2 xl:grid-cols-4";

  const diffMetrics = useMemo(() => {
    if (comparedGpus.length < 2) return [];
    const maxOf = (fn: (g: GpuSpec) => number) => Math.max(...comparedGpus.map(fn), 1);

    return [
      {
        label: t.gpus.diffMetrics.memory,
        color: "bg-viz-orange",
        max: maxOf(g => g.memoryGb),
        getVal: (g: GpuSpec) => g.memoryGb,
        format: (g: GpuSpec) => `${g.memoryGb} GB`,
      },
      {
        label: t.gpus.diffMetrics.bandwidth,
        color: "bg-viz-cyan",
        max: maxOf(g => g.memoryBandwidthTbs),
        getVal: (g: GpuSpec) => g.memoryBandwidthTbs,
        format: (g: GpuSpec) => `${g.memoryBandwidthTbs.toFixed(2)} TB/s`,
      },
      {
        label: t.gpus.diffMetrics.fp4,
        color: "bg-viz-orange",
        max: maxOf(g => getPeakTflops(g, "fp4") ?? 0),
        getVal: (g: GpuSpec) => getPeakTflops(g, "fp4") ?? 0,
        format: (g: GpuSpec) => {
          const val = getPeakTflops(g, "fp4");
          return val !== null ? formatTflops(val) : "N/A";
        },
      },
      {
        label: t.gpus.diffMetrics.fp8,
        color: "bg-viz-cyan",
        max: maxOf(g => getPeakTflops(g, "fp8") ?? 0),
        getVal: (g: GpuSpec) => getPeakTflops(g, "fp8") ?? 0,
        format: (g: GpuSpec) => {
          const val = getPeakTflops(g, "fp8");
          return val !== null ? formatTflops(val) : "N/A";
        },
      },
      {
        label: t.gpus.diffMetrics.bf16,
        color: "bg-viz-cyan/70",
        max: maxOf(g => getPeakTflops(g, "bf16") ?? 0),
        getVal: (g: GpuSpec) => getPeakTflops(g, "bf16") ?? 0,
        format: (g: GpuSpec) => formatTflops(getPeakTflops(g, "bf16")),
      },
      {
        label: t.gpus.diffMetrics.scaleUp,
        color: "bg-muted-foreground/75",
        max: maxOf(g => g.scaleUpBwBiGbs),
        getVal: (g: GpuSpec) => g.scaleUpBwBiGbs,
        format: (g: GpuSpec) =>
          g.scaleUpBwBiGbs > 0 ? `${g.scaleUpBwBiGbs} GB/s` : "PCIe",
      },
    ];
  }, [comparedGpus, getPeakTflops, t.gpus.diffMetrics]);

  const baseGpu = comparedGpus[0];

  return (
    <section className="space-y-5">
      {/* Header */}
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-foreground text-xl font-semibold tracking-tight sm:text-2xl">
            {t.gpus.title}
          </h1>
          <p className="text-muted-foreground mt-1 max-w-3xl text-sm">
            {t.gpus.subtitle}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5">
            <span className="text-muted-foreground text-[11px] font-medium">
              {t.gpus.ridgePrecLabel}:
            </span>
            <SegmentedControl
              value={ridgePrec}
              onChange={setRidgePrec}
              ariaLabel={t.gpus.ridgePrecLabel}
              className="shrink-0 whitespace-nowrap"
              options={[
                { value: "fp4", label: "FP4" },
                { value: "fp8", label: "FP8" },
                { value: "bf16", label: "BF16" },
              ]}
            />
          </div>
          <SegmentedControl
            value={sparsityMode}
            onChange={setSparsityMode}
            ariaLabel={`${t.gpus.densePeak} / ${t.gpus.sparse24}`}
            className="shrink-0 whitespace-nowrap"
            options={[
              { value: "dense", label: t.gpus.densePeak },
              { value: "sparse", label: t.gpus.sparse24 },
            ]}
          />
        </div>
      </div>

      {/* 1-Click Quick Diff Preset Chips */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-muted-foreground inline-flex items-center gap-1 text-[11px] font-semibold tracking-wide uppercase">
          <Sparkles className="text-accent size-3" aria-hidden="true" />
          <span>{t.gpus.comparePresets.label}:</span>
        </span>
        {COMPARE_PRESET_DEFS.map(preset => {
          const validIds = preset.ids.filter(id => gpus.some(g => g.id === id));
          const isPresetActive =
            validIds.length >= 2 &&
            validIds.length === compareIds.length &&
            validIds.every((id, i) => compareIds[i] === id);
          return (
            <button
              key={preset.key}
              type="button"
              aria-pressed={isPresetActive}
              onClick={() => applyPreset(preset.ids)}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                isPresetActive
                  ? "border-accent bg-accent-soft text-accent"
                  : "border-border bg-surface text-muted-foreground hover:border-accent/60 hover:text-foreground"
              }`}
            >
              {t.gpus.comparePresets[preset.key]}
            </button>
          );
        })}
        {compareIds.length > 0 && (
          <button
            type="button"
            onClick={() => setCompareIds([])}
            className="text-muted-foreground hover:text-accent ml-1 text-xs underline-offset-2 hover:underline"
          >
            {t.gpus.clearCompare} ({compareIds.length})
          </button>
        )}
      </div>

      {/* Adaptive Side-by-Side Diff Panel (expanded on demand via presets or row checkboxes) */}
      {comparedGpus.length >= 2 && (
        <div className="bg-surface border-border rounded-lg border p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-foreground text-xs font-semibold tracking-wide uppercase">
              {t.gpus.diffTitle} ({comparedGpus.length}/4) ·{" "}
              <span className="text-muted-foreground font-normal normal-case">
                {useSparsity ? t.gpus.sparse24 : t.gpus.densePeak}
              </span>
            </h2>
            <button
              type="button"
              onClick={() => setCompareIds([])}
              className="text-muted-foreground hover:text-accent text-xs"
            >
              {t.gpus.clearCompare}
            </button>
          </div>

          <div className={`grid gap-4 ${diffGridCols}`}>
            {comparedGpus.map((g, idx) => {
              const ridgeInfo = getGpuComputeAndRidge(g, ridgePrec, useSparsity);
              const isBase = idx === 0;
              return (
                <div
                  key={g.id}
                  className="bg-background border-border relative flex min-w-0 flex-col justify-between rounded-md border p-3.5"
                >
                  <div>
                    {/* Locked 2-line header: Name + Base + Close on line 1, Vendor/Arch + TDP on line 2 */}
                    <div className="space-y-1.5">
                      <div className="flex h-5 items-center justify-between gap-1.5">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span
                            className="text-foreground truncate text-sm font-semibold"
                            title={g.name}
                          >
                            {g.name}
                          </span>
                          {isBase && (
                            <span className="bg-accent-soft text-accent shrink-0 rounded px-1.5 py-0.5 text-[9px] leading-none font-semibold">
                              {t.gpus.baseTag}
                            </span>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => toggleCompare(g.id)}
                          aria-label={`${t.gpus.removeCompare} ${g.name}`}
                          className="text-muted-foreground hover:text-foreground shrink-0 rounded p-0.5"
                        >
                          <X className="size-3.5" />
                        </button>
                      </div>

                      <div className="flex h-5 items-center justify-between gap-2 text-[11px]">
                        <span
                          className="text-muted-foreground min-w-0 truncate"
                          title={`${g.vendor} · ${g.arch}`}
                        >
                          {g.vendor} · {g.arch}
                        </span>
                        <span className="bg-surface border-border text-foreground shrink-0 rounded border px-1.5 py-0.5 text-[10px] leading-none font-medium whitespace-nowrap tabular-nums">
                          {g.tdpW} W
                        </span>
                      </div>
                    </div>

                    <div className="mt-3.5 space-y-2.5">
                      {diffMetrics.map(m => {
                        const val = m.getVal(g);
                        const baseVal = baseGpu ? m.getVal(baseGpu) : 0;
                        const pct = val > 0 ? (val / m.max) * 100 : 0;
                        const ratio =
                          !isBase && baseVal > 0 && val > 0 ? val / baseVal : null;
                        return (
                          <div key={m.label}>
                            <div className="flex items-baseline justify-between gap-2 text-[11px]">
                              <span
                                title={m.label}
                                className="text-muted-foreground min-w-0 truncate"
                              >
                                {m.label}
                              </span>
                              <div className="flex shrink-0 items-baseline gap-1.5 tabular-nums">
                                <span
                                  className={`font-medium ${
                                    val > 0
                                      ? "text-foreground"
                                      : "text-muted-foreground/60"
                                  }`}
                                >
                                  {m.format(g)}
                                </span>
                                {ratio !== null && Math.abs(ratio - 1) >= 0.02 && (
                                  <span
                                    className={`text-[10px] font-semibold ${
                                      ratio > 1
                                        ? "text-viz-emerald"
                                        : "text-muted-foreground"
                                    }`}
                                  >
                                    {ratio.toFixed(2)}×
                                  </span>
                                )}
                              </div>
                            </div>
                            <div className="bg-surface mt-1 h-1.5 w-full overflow-hidden rounded-full">
                              <div
                                className={`${val > 0 ? m.color : "bg-transparent"} h-full rounded-full transition-all duration-200`}
                                style={{ width: `${val > 0 ? Math.max(3, pct) : 0}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="border-border text-muted-foreground mt-3.5 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 border-t pt-2.5 text-[11px] tabular-nums">
                    <span className="whitespace-nowrap">
                      {ridgeInfo.effectiveComputePrecision.toUpperCase()}{" "}
                      {t.gpus.ridgeLabel}:{" "}
                      <strong className="text-foreground">
                        {ridgeInfo.ridgeOpsPerByte.toFixed(0)}
                      </strong>{" "}
                      {t.gpus.opsPerByte}
                    </span>
                    <span className="whitespace-nowrap">
                      {t.gpus.domainLabel}:{" "}
                      <strong className="text-foreground">
                        {g.scaleUpDomainMaxGpus}×
                      </strong>
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 2-Tier Filter Bar: Scenario Tier + Vendor + Search */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <SegmentedControl
            value={tierFilter}
            onChange={setTierFilter}
            ariaLabel={t.gpus.title}
            className="whitespace-nowrap"
            options={[
              { value: "datacenter", label: t.gpus.tiers.datacenter },
              { value: "workstation", label: t.gpus.tiers.workstation },
              { value: "all", label: t.gpus.tiers.all },
            ]}
          />

          <div className="flex flex-wrap items-center gap-1">
            {(["ALL", "NVIDIA", "Huawei", "AMD", "Google"] as const).map(v => (
              <button
                key={v}
                type="button"
                aria-pressed={vendorFilter === v}
                onClick={() => setVendorFilter(v)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  vendorFilter === v
                    ? "border-accent bg-accent-soft text-accent"
                    : "border-border bg-surface text-muted-foreground hover:text-foreground"
                }`}
              >
                {v === "ALL" ? t.common.all : v}
              </button>
            ))}
          </div>
        </div>

        <div className="relative w-full sm:w-64">
          <Search
            className="text-muted-foreground pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2"
            aria-hidden="true"
          />
          <input
            type="text"
            value={search}
            onChange={e => setSearch(e.target.value)}
            placeholder={t.common.searchPlaceholder}
            aria-label={t.common.searchPlaceholder}
            className="bg-surface border-border text-foreground focus:border-accent w-full rounded-md border py-1.5 pr-3 pl-8 text-xs"
          />
        </div>
      </div>

      {/* Crisp Spec Table with Stabilized Columns & Expandable Detail Shelf */}
      <div className="bg-surface border-border overflow-x-auto rounded-lg border">
        <table className="w-full min-w-[900px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-border bg-surface-sunken text-muted-foreground border-b text-[11px] uppercase">
              <th className="w-10 px-3 py-2.5 text-center font-semibold whitespace-nowrap">
                {t.common.diff}
              </th>
              <th className="min-w-[210px] px-3 py-2.5 font-semibold whitespace-nowrap">
                {t.gpus.columns.gpu}
              </th>
              <th
                aria-sort={getAriaSort("memoryBandwidthTbs")}
                className="min-w-[116px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("memoryBandwidthTbs")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>{t.gpus.columns.memory}</span>
                  {renderSortIcon("memoryBandwidthTbs")}
                </button>
              </th>
              <th
                aria-sort={getAriaSort("fp4")}
                className="min-w-[82px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("fp4")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>{t.gpus.columns.fp4}</span>
                  {renderSortIcon("fp4")}
                </button>
              </th>
              <th
                aria-sort={getAriaSort("fp8")}
                className="min-w-[82px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("fp8")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>{t.gpus.columns.fp8}</span>
                  {renderSortIcon("fp8")}
                </button>
              </th>
              <th
                aria-sort={getAriaSort("bf16")}
                className="min-w-[82px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("bf16")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>{t.gpus.columns.bf16}</span>
                  {renderSortIcon("bf16")}
                </button>
              </th>
              <th
                aria-sort={getAriaSort("ridge")}
                className="min-w-[96px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("ridge")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>
                    {t.gpus.columns.ridge} ({ridgePrec.toUpperCase()})
                  </span>
                  {renderSortIcon("ridge")}
                </button>
              </th>
              <th
                aria-sort={getAriaSort("scaleUpBwBiGbs")}
                className="min-w-[136px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("scaleUpBwBiGbs")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>{t.gpus.columns.scaleUp}</span>
                  {renderSortIcon("scaleUpBwBiGbs")}
                </button>
              </th>
              <th
                aria-sort={getAriaSort("tdpW")}
                className="min-w-[74px] px-3 py-2.5 text-right font-semibold whitespace-nowrap"
              >
                <button
                  type="button"
                  onClick={() => toggleSort("tdpW")}
                  className="hover:text-foreground inline-flex items-center gap-1 uppercase"
                >
                  <span>{t.gpus.columns.tdp}</span>
                  {renderSortIcon("tdpW")}
                </button>
              </th>
              <th className="min-w-[84px] px-3 py-2.5 text-right font-semibold whitespace-nowrap">
                {t.common.action}
              </th>
            </tr>
          </thead>
          <tbody className="divide-border/70 divide-y">
            {filteredGpus.map(g => {
              const isSelected = compareIds.includes(g.id);
              const isActive = activeGpuId === g.id;
              const isExpanded = expandedId === g.id;
              const ridgeInfo = getGpuComputeAndRidge(g, ridgePrec, useSparsity);
              const hasHostBwLabel = g.pcieGen.includes("GB/s");

              return (
                <Fragment key={g.id}>
                  <tr
                    className={`hover:bg-surface-hover/70 transition-colors ${
                      isActive ? "bg-accent-soft/35" : ""
                    }`}
                  >
                    <td className="px-3 py-2.5 text-center">
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleCompare(g.id)}
                        aria-label={`${t.gpus.compareAction} ${g.name}`}
                        className="accent-accent rounded"
                      />
                    </td>
                    <td className="px-3 py-2.5">
                      <button
                        type="button"
                        aria-expanded={isExpanded}
                        onClick={() => setExpandedId(isExpanded ? null : g.id)}
                        className="group flex items-start gap-1.5 text-left"
                      >
                        <span className="text-muted-foreground mt-0.5">
                          {isExpanded ? (
                            <ChevronDown className="size-3.5" />
                          ) : (
                            <ChevronRight className="size-3.5" />
                          )}
                        </span>
                        <div>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-foreground group-hover:text-accent font-semibold transition-colors">
                              {g.name}
                            </span>
                            {g.specStatus === "preview" && (
                              <span className="bg-viz-amber/15 text-viz-amber rounded px-1.5 py-0.5 text-[9px] leading-none font-semibold">
                                {t.common.preview}
                              </span>
                            )}
                          </div>
                          <div className="text-muted-foreground text-[11px]">
                            {g.arch} · {g.formFactor}
                          </div>
                        </div>
                      </button>
                    </td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap tabular-nums">
                      <div className="text-foreground font-semibold">
                        {g.memoryGb} GB{" "}
                        <span className="text-muted-foreground font-normal">
                          {g.memoryType.split(" ")[0]}
                        </span>
                      </div>
                      <div className="text-viz-cyan text-[11px] font-medium">
                        {g.memoryBandwidthTbs.toFixed(2)} TB/s
                      </div>
                    </td>
                    <td className="text-viz-orange px-3 py-2.5 text-right font-semibold whitespace-nowrap tabular-nums">
                      {formatTflops(getPeakTflops(g, "fp4"))}
                    </td>
                    <td className="text-foreground px-3 py-2.5 text-right font-medium whitespace-nowrap tabular-nums">
                      {formatTflops(getPeakTflops(g, "fp8"))}
                    </td>
                    <td className="text-muted-foreground px-3 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {formatTflops(getPeakTflops(g, "bf16"))}
                    </td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap tabular-nums">
                      <span className="text-foreground font-semibold">
                        {ridgeInfo.ridgeOpsPerByte.toFixed(0)}
                      </span>
                      {ridgeInfo.fallbackFrom && (
                        <span className="text-muted-foreground ml-1 text-[10px]">
                          ({ridgeInfo.effectiveComputePrecision.toUpperCase()})
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {g.scaleUpBwBiGbs > 0 ? (
                        <div>
                          <div className="text-foreground font-medium">
                            {g.scaleUpBwBiGbs} GB/s
                          </div>
                          <div className="text-muted-foreground text-[10px]">
                            {g.scaleUpType} ({g.scaleUpDomainMaxGpus}×)
                          </div>
                        </div>
                      ) : (
                        <span className="text-muted-foreground">{g.pcieGen}</span>
                      )}
                    </td>
                    <td className="text-muted-foreground px-3 py-2.5 text-right whitespace-nowrap tabular-nums">
                      {g.tdpW} W
                    </td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => onSelectActiveGpu(g.id)}
                        className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
                          isActive
                            ? "border-accent bg-accent text-accent-foreground"
                            : "border-border bg-background text-muted-foreground hover:border-accent hover:text-accent"
                        }`}
                      >
                        {isActive && <Check className="size-3" />}
                        <span>
                          {isActive ? t.common.active : t.common.useInWorkbench}
                        </span>
                      </button>
                    </td>
                  </tr>

                  {/* Expandable Engineering Detail Shelf */}
                  {isExpanded && (
                    <tr className="bg-surface-sunken/80">
                      <td colSpan={10} className="px-5 py-3.5">
                        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
                          <div>
                            <div className="text-muted-foreground text-[10px] uppercase">
                              {t.gpus.details.formats}
                            </div>
                            <div className="text-foreground mt-0.5 font-medium">
                              {g.lowPrecisionFormats}
                            </div>
                          </div>
                          <div>
                            <div className="text-muted-foreground text-[10px] uppercase">
                              {t.gpus.details.cache}
                            </div>
                            <div className="text-foreground mt-0.5 font-medium tabular-nums">
                              L2 {g.l2CacheMb ? `${g.l2CacheMb} MB` : "—"} · SRAM{" "}
                              {g.sramPerSmKb
                                ? `${g.sramPerSmKb} ${t.gpus.kbPerSm}`
                                : "—"}
                            </div>
                          </div>
                          <div>
                            <div className="text-muted-foreground text-[10px] uppercase">
                              {t.gpus.details.hostBus}
                            </div>
                            <div className="text-foreground mt-0.5 font-medium tabular-nums">
                              {hasHostBwLabel
                                ? g.pcieGen
                                : `${g.pcieGen} (${g.pcieBwUniGbs} GB/s ${t.common.uni})`}
                            </div>
                          </div>
                          <div>
                            <div className="text-muted-foreground text-[10px] uppercase">
                              {t.gpus.details.scaleOutNic}
                            </div>
                            <div className="text-foreground mt-0.5 font-medium">
                              {g.scaleOutNic ?? "—"}
                            </div>
                          </div>
                        </div>
                        {(g.notes || isSafeHttpsUrl(g.sourceUrl)) && (
                          <div className="border-border/70 mt-3 flex flex-wrap items-center justify-between gap-2 border-t pt-2.5 text-xs">
                            {g.notes && (
                              <p className="text-muted-foreground">{g.notes}</p>
                            )}
                            {isSafeHttpsUrl(g.sourceUrl) && (
                              <a
                                href={g.sourceUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-accent inline-flex shrink-0 items-center gap-1 hover:underline"
                              >
                                <span>{t.common.source}</span>
                                <ExternalLink className="size-3" />
                              </a>
                            )}
                          </div>
                        )}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="text-muted-foreground text-xs">{t.gpus.sparseNotice}</p>
    </section>
  );
}
