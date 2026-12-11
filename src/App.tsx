import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, X } from "lucide-react";
import {
  BANDWIDTH_ENTRIES,
  GPUS,
  MODELS,
  getGpuById,
  type AttentionType,
  type ModelSpec,
  type WeightPrecision,
} from "./data";
import { computeClusterHbmSummary } from "./core/kvCache";
import type { HfWarningCode } from "./core/hfConfigParser";
import {
  DEFAULT_WORKBENCH_STATE,
  parseStateFromSearch,
  resolveInitialLocale,
  serializeStateToSearch,
  type ToolTab,
  type WorkbenchState,
} from "./core/urlState";
import { LOCALES, type Locale } from "./i18n";
import { Header } from "./components/layout/Header";
import { ContextBar } from "./components/layout/ContextBar";
import { Footer } from "./components/layout/Footer";
import { ModelKvCalculator } from "./components/tools/ModelKvCalculator";
import { GpuAtlas } from "./components/tools/GpuAtlas";
import { BandwidthHierarchy } from "./components/tools/BandwidthHierarchy";
import { RooflineWorkbench } from "./components/tools/RooflineWorkbench";

const THEME_STORAGE_KEY = "ursabits-tools-theme";
const LOCALE_STORAGE_KEY = "ursabits-tools-locale";
const CUSTOM_MODELS_STORAGE_KEY = "ursabits-tools-custom-models";
const MAX_CUSTOM_MODELS = 20;

const VALID_ATTENTION_TYPES: ReadonlySet<AttentionType> = new Set([
  "gqa",
  "mha",
  "mqa",
  "mla",
  "mla-shared",
  "csa-hca",
  "hybrid-mla-linear",
  "hybrid-swa",
  "hybrid-linear",
]);

const VALID_WEIGHT_PRECISIONS: ReadonlySet<WeightPrecision> = new Set([
  "bf16",
  "fp8",
  "mxfp8",
  "nvfp4",
  "mxfp4",
  "int4",
  "fp32",
]);

function sanitizeHttpsUrl(raw: unknown): string | undefined {
  if (typeof raw !== "string" || raw.trim() === "") return undefined;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === "https:" ? parsed.toString() : undefined;
  } catch {
    return undefined;
  }
}

function isPositiveFinite(
  value: unknown,
  min = 1e-9,
  max = Number.MAX_SAFE_INTEGER
): value is number {
  return (
    typeof value === "number" && Number.isFinite(value) && value >= min && value <= max
  );
}

function normalizeUiWeightPrecision(prec: WeightPrecision): WeightPrecision {
  return prec === "fp32" ? "bf16" : prec;
}

function sanitizeCustomModel(item: unknown): ModelSpec | null {
  if (typeof item !== "object" || item === null || Array.isArray(item)) return null;
  const raw = item as Partial<ModelSpec>;

  if (
    typeof raw.id !== "string" ||
    raw.id.trim() === "" ||
    raw.id.length > 120 ||
    typeof raw.name !== "string" ||
    raw.name.trim() === "" ||
    raw.name.length > 200 ||
    typeof raw.architectureTag !== "string" ||
    raw.architectureTag.trim() === "" ||
    typeof raw.isMoe !== "boolean"
  ) {
    return null;
  }

  if (
    !raw.attentionType ||
    !VALID_ATTENTION_TYPES.has(raw.attentionType) ||
    !raw.nativePrecision ||
    !VALID_WEIGHT_PRECISIONS.has(raw.nativePrecision)
  ) {
    return null;
  }

  if (
    !isPositiveFinite(raw.totalParamsB, 1e-4, 100_000) ||
    !isPositiveFinite(raw.activeParamsB, 1e-4, 100_000) ||
    !isPositiveFinite(raw.numLayers, 1, 2048) ||
    !isPositiveFinite(raw.hiddenSize, 1, 131_072) ||
    !isPositiveFinite(raw.numAttentionHeads, 1, 4096) ||
    !isPositiveFinite(raw.numKvHeads, 1, 4096) ||
    !isPositiveFinite(raw.headDim, 1, 4096) ||
    !isPositiveFinite(raw.maxContext, 128, 10_485_760)
  ) {
    return null;
  }

  if (raw.totalExperts !== undefined && !isPositiveFinite(raw.totalExperts, 1, 4096)) {
    return null;
  }
  if (
    raw.activeExperts !== undefined &&
    !isPositiveFinite(raw.activeExperts, 1, 4096)
  ) {
    return null;
  }

  const sanitizedUrl = sanitizeHttpsUrl(raw.sourceUrl);
  const spec: ModelSpec = {
    ...(raw as ModelSpec),
    family: typeof raw.family === "string" ? raw.family : "Custom",
    releaseYear: isPositiveFinite(raw.releaseYear, 2017, 2100)
      ? Math.round(raw.releaseYear)
      : new Date().getFullYear(),
    specStatus: raw.specStatus === "verified" ? "verified" : "preview",
    numLayers: Math.round(raw.numLayers),
    hiddenSize: Math.round(raw.hiddenSize),
    numAttentionHeads: Math.round(raw.numAttentionHeads),
    numKvHeads: Math.round(raw.numKvHeads),
    headDim: Math.round(raw.headDim),
    maxContext: Math.round(raw.maxContext),
    sourceUrl: sanitizedUrl,
  };

  return spec;
}

function getInitialTheme(): "dark" | "light" {
  try {
    const stored = localStorage.getItem(THEME_STORAGE_KEY);
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // ignore
  }
  return "dark";
}

function getInitialLocale(): Locale {
  let stored: string | null = null;
  try {
    stored = localStorage.getItem(LOCALE_STORAGE_KEY);
  } catch {
    // ignore
  }
  return resolveInitialLocale(window.location.search, stored);
}

function loadSavedCustomModels(): ModelSpec[] {
  try {
    const raw = localStorage.getItem(CUSTOM_MODELS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const seenIds = new Set<string>();
    const valid: ModelSpec[] = [];
    for (const item of parsed) {
      const sanitized = sanitizeCustomModel(item);
      if (sanitized && !seenIds.has(sanitized.id)) {
        seenIds.add(sanitized.id);
        valid.push(sanitized);
        if (valid.length >= MAX_CUSTOM_MODELS) break;
      }
    }
    return valid;
  } catch {
    return [];
  }
}

function normalizeStateIds(
  parsed: WorkbenchState,
  availableModels: ModelSpec[]
): { normalized: WorkbenchState; missingCustomModel: boolean } {
  let missingCustomModel = false;
  let modelId = parsed.modelId;
  if (!availableModels.some(m => m.id === modelId)) {
    if (modelId.startsWith("custom-")) {
      missingCustomModel = true;
    }
    modelId = DEFAULT_WORKBENCH_STATE.modelId;
  }

  let gpuId = parsed.gpuId;
  if (!GPUS.some(g => g.id === gpuId)) {
    gpuId = getGpuById(DEFAULT_WORKBENCH_STATE.gpuId)?.id ?? GPUS[0].id;
  }

  return {
    normalized: {
      ...parsed,
      modelId,
      gpuId,
    },
    missingCustomModel,
  };
}

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(getInitialTheme);
  const [locale, setLocale] = useState<Locale>(getInitialLocale);

  const initialBootstrap = useMemo(() => {
    const savedCustom = loadSavedCustomModels();
    const parsed = parseStateFromSearch(window.location.search);
    const { normalized, missingCustomModel } = normalizeStateIds(parsed, [
      ...savedCustom,
      ...MODELS,
    ]);
    return { savedCustom, normalized, missingCustomModel };
  }, []);

  const [customModels, setCustomModels] = useState<ModelSpec[]>(
    initialBootstrap.savedCustom
  );
  const [state, setState] = useState<WorkbenchState>(initialBootstrap.normalized);
  const [missingCustomNotice, setMissingCustomNotice] = useState<boolean>(
    initialBootstrap.missingCustomModel
  );
  const [lastImportWarnings, setLastImportWarnings] = useState<HfWarningCode[]>([]);

  const allModels = useMemo(() => [...customModels, ...MODELS], [customModels]);
  const allModelsRef = useRef<ModelSpec[]>(allModels);
  useEffect(() => {
    allModelsRef.current = allModels;
  }, [allModels]);

  const selectedModel = useMemo(
    () => allModels.find(m => m.id === state.modelId) ?? allModels[0],
    [allModels, state.modelId]
  );

  const selectedGpu = useMemo(
    () =>
      GPUS.find(g => g.id === state.gpuId) ??
      getGpuById(DEFAULT_WORKBENCH_STATE.gpuId) ??
      GPUS[0],
    [state.gpuId]
  );

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = locale;
    try {
      localStorage.setItem(LOCALE_STORAGE_KEY, locale);
    } catch {
      // ignore
    }
    if (locale === "zh") {
      void import("lxgw-wenkai-screen-webfont/lxgwwenkaigbscreen.css").catch(() => {
        // Ignore offline or transient font stylesheet chunk load failure
      });
    }
  }, [locale]);

  useEffect(() => {
    try {
      if (customModels.length === 0) {
        if (localStorage.getItem(CUSTOM_MODELS_STORAGE_KEY) !== null) {
          localStorage.removeItem(CUSTOM_MODELS_STORAGE_KEY);
        }
        return;
      }
      localStorage.setItem(
        CUSTOM_MODELS_STORAGE_KEY,
        JSON.stringify(customModels.slice(0, MAX_CUSTOM_MODELS))
      );
    } catch {
      // Ignore storage disabled / QuotaExceededError
    }
  }, [customModels]);

  // History sync: immediate pushState on tab switch, debounced replaceState on input/slider edits,
  // canonicalizing pathname to "/" while preserving window.location.hash and catching WebKit rate-limits.
  const prevTabRef = useRef<ToolTab>(state.tab);
  const skipNextHistorySyncRef = useRef<boolean>(false);

  useEffect(() => {
    if (skipNextHistorySyncRef.current) {
      skipNextHistorySyncRef.current = false;
      prevTabRef.current = state.tab;
      return;
    }

    const nextSearch = serializeStateToSearch(state);
    const targetUrl = `/${nextSearch}${window.location.hash}`;
    const tabChanged = prevTabRef.current !== state.tab;
    prevTabRef.current = state.tab;

    if (tabChanged) {
      if (window.location.pathname !== "/" || window.location.search !== nextSearch) {
        try {
          window.history.pushState(null, "", targetUrl);
        } catch {
          // ignore
        }
      }
      return;
    }

    const timer = window.setTimeout(() => {
      if (window.location.pathname !== "/" || window.location.search !== nextSearch) {
        try {
          window.history.replaceState(null, "", targetUrl);
        } catch {
          // ignore
        }
      }
    }, 200);

    return () => {
      window.clearTimeout(timer);
    };
  }, [state]);

  useEffect(() => {
    const handlePopState = () => {
      const parsed = parseStateFromSearch(window.location.search);
      const { normalized, missingCustomModel } = normalizeStateIds(
        parsed,
        allModelsRef.current
      );
      skipNextHistorySyncRef.current = true;
      prevTabRef.current = normalized.tab;
      setMissingCustomNotice(missingCustomModel);
      setState(normalized);
    };

    window.addEventListener("popstate", handlePopState);
    return () => {
      window.removeEventListener("popstate", handlePopState);
    };
  }, []);

  // Unified cluster HBM summary — single source of truth shared across ContextBar, Tab 1, and Tab 3
  const hbmSummary = useMemo(
    () =>
      computeClusterHbmSummary({
        model: selectedModel,
        gpu: selectedGpu,
        gpuCount: state.gpuCount,
        weightPrecision: state.weightPrecision,
        kvPrecision: state.kvPrecision,
        batchSize: state.batchSize,
        seqLen: state.seqLen,
        includeQuantScaleOverhead: state.includeQuantOverhead,
        pagedOverheadPct: state.pagedOverheadPct,
        prefixReuseRatio: state.prefixReusePct / 100,
        parallelismMode: state.parallelismMode,
        statePrecision: state.statePrecision,
        offloadConditionalMemory: state.offloadConditionalMemory,
      }),
    [
      selectedModel,
      selectedGpu,
      state.gpuCount,
      state.weightPrecision,
      state.kvPrecision,
      state.batchSize,
      state.seqLen,
      state.includeQuantOverhead,
      state.pagedOverheadPct,
      state.prefixReusePct,
      state.parallelismMode,
      state.statePrecision,
      state.offloadConditionalMemory,
    ]
  );

  const updateState = useCallback(
    <K extends keyof WorkbenchState>(key: K, value: WorkbenchState[K]) => {
      setState(prev => ({ ...prev, [key]: value }));
    },
    []
  );

  const handleSelectModel = useCallback((modelId: string) => {
    const target = allModelsRef.current.find(m => m.id === modelId);
    setMissingCustomNotice(false);
    setLastImportWarnings([]);
    setState(prev => ({
      ...prev,
      modelId,
      weightPrecision: target
        ? normalizeUiWeightPrecision(target.nativePrecision)
        : prev.weightPrecision,
      seqLen: target
        ? Math.min(prev.seqLen, Math.max(128, target.maxContext))
        : prev.seqLen,
    }));
  }, []);

  const handleAddAndSelectCustomModel = useCallback(
    (spec: ModelSpec, warningCodes: HfWarningCode[]) => {
      const sanitizedSpec: ModelSpec = {
        ...spec,
        sourceUrl: sanitizeHttpsUrl(spec.sourceUrl),
      };
      setCustomModels(prev =>
        [sanitizedSpec, ...prev.filter(m => m.id !== sanitizedSpec.id)].slice(
          0,
          MAX_CUSTOM_MODELS
        )
      );
      setMissingCustomNotice(false);
      setLastImportWarnings(warningCodes);
      setState(prev => ({
        ...prev,
        modelId: sanitizedSpec.id,
        weightPrecision: normalizeUiWeightPrecision(sanitizedSpec.nativePrecision),
        seqLen: Math.min(prev.seqLen, Math.max(128, sanitizedSpec.maxContext)),
      }));
    },
    []
  );

  const handleClearCustomModels = useCallback(() => {
    setCustomModels([]);
    setLastImportWarnings([]);
    setState(prev =>
      prev.modelId.startsWith("custom-")
        ? {
            ...prev,
            modelId: DEFAULT_WORKBENCH_STATE.modelId,
            weightPrecision: DEFAULT_WORKBENCH_STATE.weightPrecision,
          }
        : prev
    );
  }, []);

  const handleJumpToRoofline = useCallback(() => {
    setState(prev => ({ ...prev, tab: "roofline" }));
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const handleSelectTab = useCallback(
    (tab: ToolTab) => {
      updateState("tab", tab);
      window.scrollTo({ top: 0, behavior: "smooth" });
    },
    [updateState]
  );

  const getShareUrl = useCallback(
    () => `${window.location.origin}/${serializeStateToSearch(state)}`,
    [state]
  );

  const t = LOCALES[locale];

  return (
    <div className="bg-background text-foreground flex min-h-screen flex-col">
      <Header
        activeTab={state.tab}
        onSelectTab={handleSelectTab}
        locale={locale}
        onToggleLocale={() => setLocale(l => (l === "en" ? "zh" : "en"))}
        theme={theme}
        onToggleTheme={() => setTheme(th => (th === "dark" ? "light" : "dark"))}
        getShareUrl={getShareUrl}
        t={t}
      />

      {state.tab !== "model-kv" && (
        <ContextBar
          models={allModels}
          model={selectedModel}
          onSelectModel={handleSelectModel}
          gpus={GPUS}
          gpu={selectedGpu}
          onSelectGpu={id => updateState("gpuId", id)}
          gpuCount={state.gpuCount}
          onChangeGpuCount={n => updateState("gpuCount", n)}
          weightPrecision={state.weightPrecision}
          onChangeWeightPrecision={p => updateState("weightPrecision", p)}
          kvPrecision={state.kvPrecision}
          batchSize={state.batchSize}
          seqLen={state.seqLen}
          fitsInHbm={hbmSummary.fitsInHbm}
          usedPct={hbmSummary.usedPct}
          onSelectTab={handleSelectTab}
          t={t}
        />
      )}

      {missingCustomNotice && (
        <div className="mx-auto w-full max-w-6xl px-4 pt-3 sm:px-6">
          <div
            role="status"
            className="bg-viz-amber/10 border-viz-amber/35 text-viz-amber flex items-center justify-between gap-3 rounded-md border px-3 py-2 text-xs"
          >
            <span className="inline-flex items-center gap-2">
              <AlertTriangle className="size-3.5 shrink-0" />
              <span>{t.modelKv.customModelMissingBanner}</span>
            </span>
            <button
              type="button"
              onClick={() => setMissingCustomNotice(false)}
              aria-label={t.common.close}
              className="hover:text-foreground shrink-0 rounded p-0.5"
            >
              <X className="size-3.5" />
            </button>
          </div>
        </div>
      )}

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 pt-6 sm:px-6 sm:pt-7">
        {state.tab === "model-kv" && (
          <ModelKvCalculator
            models={allModels}
            selectedModel={selectedModel}
            onSelectModel={handleSelectModel}
            onAddAndSelectCustomModel={handleAddAndSelectCustomModel}
            customModelsCount={customModels.length}
            onClearCustomModels={handleClearCustomModels}
            lastImportWarnings={lastImportWarnings}
            onDismissImportWarnings={() => setLastImportWarnings([])}
            gpus={GPUS}
            selectedGpu={selectedGpu}
            onSelectGpu={id => updateState("gpuId", id)}
            gpuCount={state.gpuCount}
            onChangeGpuCount={n => updateState("gpuCount", n)}
            weightPrecision={state.weightPrecision}
            onChangeWeightPrecision={p => updateState("weightPrecision", p)}
            kvPrecision={state.kvPrecision}
            onChangeKvPrecision={p => updateState("kvPrecision", p)}
            batchSize={state.batchSize}
            onChangeBatchSize={b => updateState("batchSize", b)}
            seqLen={state.seqLen}
            onChangeSeqLen={s => updateState("seqLen", s)}
            includeQuantOverhead={state.includeQuantOverhead}
            onChangeIncludeQuantOverhead={v => updateState("includeQuantOverhead", v)}
            prefixReusePct={state.prefixReusePct}
            onChangePrefixReusePct={v => updateState("prefixReusePct", v)}
            pagedOverheadPct={state.pagedOverheadPct}
            onChangePagedOverheadPct={v => updateState("pagedOverheadPct", v)}
            parallelismMode={state.parallelismMode}
            onChangeParallelismMode={m => updateState("parallelismMode", m)}
            statePrecision={state.statePrecision}
            onChangeStatePrecision={sp => updateState("statePrecision", sp)}
            offloadConditionalMemory={state.offloadConditionalMemory}
            onChangeOffloadConditionalMemory={v =>
              updateState("offloadConditionalMemory", v)
            }
            summary={hbmSummary}
            locale={locale}
            getShareUrl={getShareUrl}
            onJumpToRoofline={handleJumpToRoofline}
            t={t}
          />
        )}

        {state.tab === "gpus" && (
          <GpuAtlas
            gpus={GPUS}
            activeGpuId={selectedGpu.id}
            onSelectActiveGpu={id => updateState("gpuId", id)}
            t={t}
          />
        )}

        {state.tab === "bandwidth" && (
          <BandwidthHierarchy
            entries={BANDWIDTH_ENTRIES}
            transferGb={state.transferGb}
            onChangeTransferGb={gb => updateState("transferGb", gb)}
            selectedGpu={selectedGpu}
            gpuCount={state.gpuCount}
            activeModelName={selectedModel.name}
            activeWeightsGb={hbmSummary.weights.gpuClusterWeightBytes / 1e9}
            activeBatchKvGb={hbmSummary.kv.totalBatchBytes / 1e9}
            activeSingleSeqKvGb={hbmSummary.kv.bytesPerSequenceRaw / 1e9}
            t={t}
          />
        )}

        {state.tab === "roofline" && (
          <RooflineWorkbench
            model={selectedModel}
            gpu={selectedGpu}
            gpuCount={state.gpuCount}
            weightPrecision={state.weightPrecision}
            kvPrecision={state.kvPrecision}
            batchSize={state.batchSize}
            onChangeBatchSize={b => updateState("batchSize", b)}
            seqLen={state.seqLen}
            onChangeSeqLen={s => updateState("seqLen", s)}
            parallelismMode={state.parallelismMode}
            statePrecision={state.statePrecision}
            offloadConditionalMemory={state.offloadConditionalMemory}
            includeQuantOverhead={state.includeQuantOverhead}
            pagedOverheadPct={state.pagedOverheadPct}
            t={t}
          />
        )}
      </main>

      <Footer locale={locale} t={t} />
    </div>
  );
}

export default App;
