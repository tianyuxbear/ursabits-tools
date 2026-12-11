import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from "react";
import { Check, ChevronDown, Search, X } from "lucide-react";
import type { AttentionType, ModelSpec } from "../../data/models";
import { formatParams } from "../../core/format";
import type { Dictionary } from "../../i18n";

export interface ModelPickerProps {
  id?: string;
  models: ModelSpec[];
  selectedModel: ModelSpec;
  onSelectModel: (id: string) => void;
  variant?: "full" | "compact";
  ariaLabel?: string;
  t: Dictionary;
}

type AttnFilter = "all" | "mla" | "linear" | "swa" | "gqa";

function matchesAttnFilter(attn: AttentionType, filter: AttnFilter): boolean {
  if (filter === "all") return true;
  if (filter === "mla") {
    return attn === "mla" || attn === "mla-shared" || attn === "csa-hca";
  }
  if (filter === "linear") {
    return attn === "hybrid-linear" || attn === "hybrid-mla-linear";
  }
  if (filter === "swa") {
    return attn === "hybrid-swa";
  }
  return attn === "gqa" || attn === "mha" || attn === "mqa";
}

function matchesSearchQuery(model: ModelSpec, rawQuery: string): boolean {
  const q = rawQuery.trim().toLowerCase();
  if (!q) return true;
  const tokens = q.split(/\s+/).filter(Boolean);
  const haystack = [
    model.name,
    model.family,
    model.architectureTag,
    model.id,
    model.attentionType,
    String(model.releaseYear),
    formatParams(model.totalParamsB),
    String(model.totalParamsB),
    formatParams(model.activeParamsB),
    String(model.activeParamsB),
    model.isMoe ? "moe" : "dense",
  ]
    .join(" ")
    .toLowerCase();

  return tokens.every(tok => haystack.includes(tok));
}

function shouldUseViewportSheet(): boolean {
  return window.innerWidth < 640 || window.innerHeight < 560;
}

export function ModelPicker({
  id,
  models,
  selectedModel,
  onSelectModel,
  variant = "full",
  ariaLabel,
  t,
}: ModelPickerProps) {
  const [open, setOpen] = useState(false);
  const [isSheetMode, setIsSheetMode] = useState(false);
  const [search, setSearch] = useState("");
  const [familyFilter, setFamilyFilter] = useState<string>("ALL");
  const [attnFilter, setAttnFilter] = useState<AttnFilter>("all");
  const [highlightedIdx, setHighlightedIdx] = useState<number>(0);
  const [popoverStyle, setPopoverStyle] = useState<{
    left: number;
    width?: number;
  }>({ left: 0 });

  const containerRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const listboxRef = useRef<HTMLDivElement | null>(null);
  const optionRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const highlightSourceRef = useRef<"keyboard" | "pointer">("pointer");
  const closeFocusTimerRef = useRef<number | null>(null);
  const generatedId = useId();
  const listboxId = `${id ?? generatedId}-listbox`;

  useEffect(() => {
    return () => {
      if (closeFocusTimerRef.current !== null) {
        window.clearTimeout(closeFocusTimerRef.current);
      }
    };
  }, []);

  const families = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const m of models) {
      if (!seen.has(m.family)) {
        seen.add(m.family);
        list.push(m.family);
      }
    }
    return list;
  }, [models]);

  const effectiveFamilyFilter =
    familyFilter === "ALL" || families.includes(familyFilter) ? familyFilter : "ALL";

  const filteredModels = useMemo(
    () =>
      models.filter(m => {
        if (effectiveFamilyFilter !== "ALL" && m.family !== effectiveFamilyFilter) {
          return false;
        }
        if (!matchesAttnFilter(m.attentionType, attnFilter)) {
          return false;
        }
        return matchesSearchQuery(m, search);
      }),
    [models, effectiveFamilyFilter, attnFilter, search]
  );

  const groupedSections = useMemo(() => {
    if (effectiveFamilyFilter !== "ALL") {
      return [{ family: null as string | null, items: filteredModels }];
    }
    const map = new Map<string, ModelSpec[]>();
    for (const m of filteredModels) {
      const list = map.get(m.family) ?? [];
      list.push(m);
      map.set(m.family, list);
    }
    return Array.from(map.entries()).map(([family, items]) => ({
      family: family as string | null,
      items,
    }));
  }, [filteredModels, effectiveFamilyFilter]);

  const flatIndexById = useMemo(() => {
    const map = new Map<string, number>();
    filteredModels.forEach((m, idx) => map.set(m.id, idx));
    return map;
  }, [filteredModels]);

  const safeHighlightedIdx =
    filteredModels.length === 0
      ? -1
      : Math.max(0, Math.min(highlightedIdx, filteredModels.length - 1));

  const highlightedModel =
    safeHighlightedIdx >= 0 ? filteredModels[safeHighlightedIdx] : undefined;

  const updatePopoverPosition = useCallback(() => {
    const useSheet = shouldUseViewportSheet();
    setIsSheetMode(useSheet);
    if (useSheet) return;

    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const vw = window.innerWidth;
    const margin = 12;

    if (variant === "compact") {
      const desiredWidth = Math.min(vw - margin * 2, 440);
      const clampedLeft = Math.max(
        margin,
        Math.min(rect.left, vw - desiredWidth - margin)
      );
      setPopoverStyle({
        left: Math.round(clampedLeft - rect.left),
        width: Math.round(desiredWidth),
      });
    } else {
      const desiredWidth = Math.min(vw - margin * 2, Math.max(rect.width, 320));
      const clampedLeft = Math.max(
        margin,
        Math.min(rect.left, vw - desiredWidth - margin)
      );
      setPopoverStyle({
        left: Math.round(clampedLeft - rect.left),
        width: desiredWidth > rect.width + 1 ? Math.round(desiredWidth) : undefined,
      });
    }
  }, [variant]);

  const closePicker = useCallback((restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) {
      if (closeFocusTimerRef.current !== null) {
        window.clearTimeout(closeFocusTimerRef.current);
      }
      closeFocusTimerRef.current = window.setTimeout(() => {
        closeFocusTimerRef.current = null;
        triggerRef.current?.focus();
      }, 0);
    }
  }, []);

  const openPicker = useCallback(() => {
    const initialIdx = filteredModels.findIndex(m => m.id === selectedModel.id);
    highlightSourceRef.current = "pointer";
    setHighlightedIdx(initialIdx >= 0 ? initialIdx : 0);
    setIsSheetMode(shouldUseViewportSheet());
    setOpen(true);
  }, [filteredModels, selectedModel.id]);

  // Reposition, auto-focus on desktop, scroll selected item into view, and listen for outside clicks/focus/Escape
  useEffect(() => {
    if (!open) return;

    updatePopoverPosition();

    const frame = window.requestAnimationFrame(() => {
      const isDesktopPointer =
        typeof window.matchMedia === "function"
          ? window.matchMedia("(pointer: fine)").matches && window.innerWidth >= 640
          : true;
      if (isDesktopPointer) {
        searchInputRef.current?.focus();
      }
      const selectedBtn = optionRefs.current[selectedModel.id];
      const listbox = listboxRef.current;
      if (selectedBtn && listbox) {
        const optTop =
          selectedBtn.getBoundingClientRect().top -
          listbox.getBoundingClientRect().top +
          listbox.scrollTop;
        listbox.scrollTop = Math.max(
          0,
          optTop - listbox.clientHeight / 2 + selectedBtn.clientHeight / 2
        );
      }
    });

    const handlePointerDown = (e: PointerEvent) => {
      if (
        containerRef.current &&
        e.target instanceof Node &&
        !containerRef.current.contains(e.target)
      ) {
        setOpen(false);
      }
    };

    const handleFocusIn = (e: FocusEvent) => {
      if (
        containerRef.current &&
        e.target instanceof Node &&
        !containerRef.current.contains(e.target)
      ) {
        setOpen(false);
      }
    };

    const handleDocumentKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === "Escape") {
        e.preventDefault();
        closePicker(true);
      }
    };

    const handleResize = () => updatePopoverPosition();

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("focusin", handleFocusIn);
    document.addEventListener("keydown", handleDocumentKeyDown);
    window.addEventListener("resize", handleResize);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("focusin", handleFocusIn);
      document.removeEventListener("keydown", handleDocumentKeyDown);
      window.removeEventListener("resize", handleResize);
    };
  }, [open, selectedModel.id, updatePopoverPosition, closePicker]);

  // Keep keyboard-highlighted option scrolled into view (gated strictly to keyboard navigation, never hover)
  useEffect(() => {
    if (!open || !highlightedModel || highlightSourceRef.current !== "keyboard") return;
    const el = optionRefs.current[highlightedModel.id];
    const listbox = listboxRef.current;
    if (!el || !listbox) return;
    const elRect = el.getBoundingClientRect();
    const boxRect = listbox.getBoundingClientRect();
    if (elRect.top < boxRect.top + 28) {
      listbox.scrollTop -= boxRect.top + 28 - elRect.top;
    } else if (elRect.bottom > boxRect.bottom - 4) {
      listbox.scrollTop += elRect.bottom - (boxRect.bottom - 4);
    }
  }, [open, highlightedModel]);

  const handleSelectOption = (modelId: string) => {
    onSelectModel(modelId);
    closePicker(true);
  };

  const handleTriggerKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) {
        openPicker();
      }
    } else if (e.key === "Escape" && open) {
      e.preventDefault();
      closePicker(false);
    }
  };

  const handlePopoverKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === "Escape") {
      e.preventDefault();
      closePicker(true);
      return;
    }
    if (filteredModels.length === 0) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      highlightSourceRef.current = "keyboard";
      const nextIdx =
        safeHighlightedIdx < 0 ? 0 : (safeHighlightedIdx + 1) % filteredModels.length;
      setHighlightedIdx(nextIdx);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      highlightSourceRef.current = "keyboard";
      const nextIdx =
        safeHighlightedIdx <= 0 ? filteredModels.length - 1 : safeHighlightedIdx - 1;
      setHighlightedIdx(nextIdx);
    } else if (e.key === "Enter") {
      const activeEl = document.activeElement;
      const isSearchOrOption =
        activeEl === searchInputRef.current ||
        (activeEl instanceof HTMLElement && activeEl.getAttribute("role") === "option");
      const target =
        isSearchOrOption && safeHighlightedIdx >= 0
          ? filteredModels[safeHighlightedIdx]
          : undefined;
      if (target) {
        e.preventDefault();
        handleSelectOption(target.id);
      }
    }
  };

  const handleResetFilters = () => {
    setSearch("");
    setFamilyFilter("ALL");
    setAttnFilter("all");
    highlightSourceRef.current = "pointer";
    setHighlightedIdx(0);
    searchInputRef.current?.focus();
  };

  const hasActiveFilters =
    search.trim() !== "" || effectiveFamilyFilter !== "ALL" || attnFilter !== "all";

  const attnOptions: Array<{ id: AttnFilter; label: string }> = [
    { id: "all", label: t.modelPicker.attnFilters.all },
    { id: "mla", label: t.modelPicker.attnFilters.mlaCsa },
    { id: "linear", label: t.modelPicker.attnFilters.hybridLinear },
    { id: "swa", label: t.modelPicker.attnFilters.hybridSwa },
    { id: "gqa", label: t.modelPicker.attnFilters.gqaDense },
  ];

  const formatParamsPill = (m: ModelSpec) =>
    m.isMoe
      ? `${formatParams(m.totalParamsB)} / ${formatParams(m.activeParamsB)}`
      : `${formatParams(m.totalParamsB)} ${t.modelKv.denseBadge}`;

  return (
    <div
      ref={containerRef}
      className={`relative ${variant === "full" ? "w-full" : "inline-block max-w-full"}`}
    >
      {/* Trigger */}
      {variant === "compact" ? (
        <button
          ref={triggerRef}
          id={id}
          type="button"
          role={open ? undefined : "combobox"}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-controls={listboxId}
          aria-label={ariaLabel ?? t.modelKv.modelSection}
          onClick={() => (open ? closePicker(false) : openPicker())}
          onKeyDown={handleTriggerKeyDown}
          className="bg-surface border-border text-foreground hover:border-accent focus:border-accent inline-flex max-w-[180px] items-center justify-between gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors sm:max-w-[230px]"
          title={`${selectedModel.name} — ${formatParamsPill(selectedModel)}`}
        >
          <span className="truncate">{selectedModel.name}</span>
          <ChevronDown
            className={`text-muted-foreground size-3 shrink-0 transition-transform ${
              open ? "rotate-180" : ""
            }`}
          />
        </button>
      ) : (
        <button
          ref={triggerRef}
          id={id}
          type="button"
          role={open ? undefined : "combobox"}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-controls={listboxId}
          aria-label={ariaLabel ?? t.modelKv.modelSection}
          onClick={() => (open ? closePicker(false) : openPicker())}
          onKeyDown={handleTriggerKeyDown}
          className="bg-background border-border text-foreground hover:border-accent focus:border-accent flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left transition-colors"
        >
          <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="truncate text-sm font-semibold">{selectedModel.name}</span>
            <span className="bg-surface border-border text-muted-foreground shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-medium">
              {selectedModel.family}
            </span>
            <span className="text-muted-foreground shrink-0 text-xs tabular-nums">
              {formatParamsPill(selectedModel)}
            </span>
          </div>
          <ChevronDown
            className={`text-muted-foreground size-4 shrink-0 transition-transform ${
              open ? "rotate-180" : ""
            }`}
          />
        </button>
      )}

      {/* Mobile / Short-Viewport Backdrop */}
      {open && isSheetMode && (
        <div
          className="fixed inset-0 z-40 bg-black/45 backdrop-blur-xs"
          aria-hidden="true"
          onClick={() => closePicker(true)}
        />
      )}

      {/* Dropdown / Viewport Sheet */}
      {open && (
        <div
          onKeyDown={handlePopoverKeyDown}
          style={
            isSheetMode
              ? undefined
              : {
                  left: `${popoverStyle.left}px`,
                  ...(popoverStyle.width ? { width: `${popoverStyle.width}px` } : {}),
                }
          }
          className={
            isSheetMode
              ? "bg-surface border-border fixed inset-x-3 top-3 bottom-3 z-50 flex flex-col overflow-hidden rounded-xl border shadow-2xl"
              : `bg-surface border-border absolute top-full z-50 mt-1.5 overflow-hidden rounded-lg border shadow-xl ${
                  variant === "full"
                    ? "w-full min-w-[min(320px,calc(100vw-1.5rem))]"
                    : ""
                }`
          }
        >
          {/* Search + Filters Header */}
          <div className="bg-surface-sunken border-border shrink-0 space-y-2 border-b p-2.5">
            {/* Search Input + Sheet Close */}
            <div className="flex items-center gap-1.5">
              <div className="relative flex-1">
                <Search className="text-muted-foreground pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2" />
                <input
                  ref={searchInputRef}
                  type="text"
                  role="combobox"
                  aria-expanded={open}
                  aria-autocomplete="list"
                  value={search}
                  onChange={e => {
                    setSearch(e.target.value);
                    highlightSourceRef.current = "pointer";
                    setHighlightedIdx(0);
                  }}
                  aria-label={t.modelPicker.searchPlaceholder}
                  aria-controls={listboxId}
                  aria-activedescendant={
                    highlightedModel
                      ? `${listboxId}-opt-${highlightedModel.id}`
                      : undefined
                  }
                  placeholder={t.modelPicker.searchPlaceholder}
                  className="bg-background border-border text-foreground placeholder:text-muted-foreground focus:border-accent w-full rounded-md border py-1.5 pr-7 pl-8 text-xs"
                />
                {search && (
                  <button
                    type="button"
                    onClick={() => {
                      setSearch("");
                      highlightSourceRef.current = "pointer";
                      setHighlightedIdx(0);
                      searchInputRef.current?.focus();
                    }}
                    aria-label={t.modelPicker.clearSearch}
                    className="text-muted-foreground hover:text-foreground absolute top-1/2 right-1.5 -translate-y-1/2 rounded p-0.5"
                  >
                    <X className="size-3.5" />
                  </button>
                )}
              </div>
              {isSheetMode && (
                <button
                  type="button"
                  onClick={() => closePicker(true)}
                  aria-label={t.common.close}
                  className="border-border bg-background text-muted-foreground hover:text-foreground shrink-0 rounded-md border p-1.5"
                >
                  <X className="size-4" />
                </button>
              )}
            </div>

            {/* Family Filter Pills */}
            <div className="flex flex-wrap gap-1">
              <button
                type="button"
                aria-pressed={effectiveFamilyFilter === "ALL"}
                onClick={() => {
                  setFamilyFilter("ALL");
                  highlightSourceRef.current = "pointer";
                  setHighlightedIdx(0);
                }}
                className={`rounded border px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                  effectiveFamilyFilter === "ALL"
                    ? "border-accent bg-accent-soft text-accent"
                    : "border-border bg-background text-muted-foreground hover:text-foreground"
                }`}
              >
                {t.modelPicker.allFamilies}
              </button>
              {families.map(family => {
                const active = effectiveFamilyFilter === family;
                return (
                  <button
                    key={family}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setFamilyFilter(active ? "ALL" : family);
                      highlightSourceRef.current = "pointer";
                      setHighlightedIdx(0);
                    }}
                    className={`rounded border px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                      active
                        ? "border-accent bg-accent-soft text-accent"
                        : "border-border bg-background text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {family}
                  </button>
                );
              })}
            </div>

            {/* Attention Architecture Quick-Filter Pills */}
            <div className="flex flex-wrap items-center gap-1">
              {attnOptions.map(opt => {
                const active = attnFilter === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setAttnFilter(opt.id);
                      highlightSourceRef.current = "pointer";
                      setHighlightedIdx(0);
                    }}
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                      active
                        ? "bg-viz-cyan/15 text-viz-cyan ring-viz-cyan/40 ring-1"
                        : "bg-background/80 text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Scrollable Model Listbox */}
          <div
            ref={listboxRef}
            id={listboxId}
            role="listbox"
            aria-label={t.modelKv.modelSection}
            className={
              isSheetMode
                ? "min-h-0 flex-1 overflow-y-auto overscroll-contain p-1.5"
                : "max-h-[min(420px,calc(100vh-15rem))] overflow-y-auto overscroll-contain p-1.5"
            }
          >
            {filteredModels.length === 0 ? (
              <div className="px-3 py-8 text-center">
                <p className="text-foreground text-xs font-medium">
                  {t.modelPicker.emptyTitle}
                </p>
                <p className="text-muted-foreground mt-1 text-[11px]">
                  {t.modelPicker.emptyHint}
                </p>
                {hasActiveFilters && (
                  <button
                    type="button"
                    onClick={handleResetFilters}
                    className="border-border bg-background text-accent hover:border-accent mt-3 rounded-md border px-2.5 py-1 text-[11px] font-medium"
                  >
                    {t.modelPicker.resetFilters}
                  </button>
                )}
              </div>
            ) : (
              groupedSections.map(section => (
                <div key={section.family ?? "flat"} className="mb-1 last:mb-0">
                  {section.family && (
                    <div className="bg-surface/95 text-muted-foreground sticky top-0 z-10 flex items-center justify-between px-2 py-1 text-[10px] font-semibold tracking-wider uppercase backdrop-blur-xs">
                      <span>{section.family}</span>
                      <span className="font-normal tabular-nums">
                        {section.items.length}
                      </span>
                    </div>
                  )}
                  <div className="space-y-0.5">
                    {section.items.map(m => {
                      const flatIdx = flatIndexById.get(m.id) ?? 0;
                      const isSelected = m.id === selectedModel.id;
                      const isHighlighted = flatIdx === safeHighlightedIdx;
                      return (
                        <button
                          key={m.id}
                          id={`${listboxId}-opt-${m.id}`}
                          ref={el => {
                            optionRefs.current[m.id] = el;
                          }}
                          type="button"
                          role="option"
                          tabIndex={-1}
                          aria-selected={isSelected}
                          onMouseEnter={() => {
                            highlightSourceRef.current = "pointer";
                            setHighlightedIdx(flatIdx);
                          }}
                          onClick={() => handleSelectOption(m.id)}
                          className={`flex w-full flex-col gap-1 rounded-md px-2.5 py-1.5 text-left transition-colors sm:flex-row sm:items-center sm:justify-between sm:gap-2 ${
                            isSelected
                              ? "bg-accent-soft/80 text-foreground"
                              : isHighlighted
                                ? "bg-surface-hover text-foreground"
                                : "text-foreground hover:bg-surface-hover/70"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5">
                              <span
                                title={m.name}
                                className={`truncate text-xs font-semibold ${
                                  isSelected ? "text-accent" : "text-foreground"
                                }`}
                              >
                                {m.name}
                              </span>
                              <span className="text-muted-foreground shrink-0 text-[10px] tabular-nums">
                                {m.releaseYear}
                              </span>
                              {m.specStatus === "preview" && (
                                <span className="bg-viz-amber/15 text-viz-amber shrink-0 rounded px-1 py-0.5 text-[9px] leading-none font-semibold">
                                  {t.common.preview}
                                </span>
                              )}
                            </div>
                            <div
                              title={m.architectureTag}
                              className="text-muted-foreground mt-0.5 truncate text-[11px]"
                            >
                              {m.architectureTag}
                            </div>
                          </div>

                          <div className="flex shrink-0 items-center justify-between gap-1.5 sm:justify-end">
                            <span className="bg-background border-border text-muted-foreground rounded border px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap tabular-nums">
                              {formatParamsPill(m)}
                            </span>
                            {isSelected && (
                              <Check className="text-accent size-3.5 shrink-0" />
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))
            )}
          </div>

          {/* Footer Status Bar */}
          <div className="bg-surface-sunken border-border text-muted-foreground flex shrink-0 items-center justify-between gap-2 border-t px-2.5 py-1.5 text-[10px]">
            <div className="flex items-center gap-2 tabular-nums">
              <span>
                {filteredModels.length} / {models.length} {t.modelPicker.modelsUnit}
              </span>
              {hasActiveFilters && (
                <button
                  type="button"
                  onClick={handleResetFilters}
                  className="text-accent hover:underline"
                >
                  {t.modelPicker.resetFilters}
                </button>
              )}
            </div>
            <span className="hidden sm:inline">{t.modelPicker.keyboardHint}</span>
          </div>
        </div>
      )}
    </div>
  );
}
