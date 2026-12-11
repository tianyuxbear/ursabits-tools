import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Check,
  Cpu,
  Layers,
  Link2,
  Moon,
  Network,
  Sun,
} from "lucide-react";
import type { ToolTab } from "../../core/urlState";
import type { Dictionary, Locale } from "../../i18n";
import { BrandMark } from "../shared/BrandMark";

interface HeaderProps {
  activeTab: ToolTab;
  onSelectTab: (tab: ToolTab) => void;
  locale: Locale;
  onToggleLocale: () => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  getShareUrl?: () => string;
  t: Dictionary;
}

export function Header({
  activeTab,
  onSelectTab,
  locale,
  onToggleLocale,
  theme,
  onToggleTheme,
  getShareUrl,
  t,
}: HeaderProps) {
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const tabButtonRefs = useRef<Partial<Record<ToolTab, HTMLButtonElement | null>>>({});

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const activeBtn = tabButtonRefs.current[activeTab];
    if (activeBtn && typeof activeBtn.scrollIntoView === "function") {
      activeBtn.scrollIntoView({
        inline: "center",
        block: "nearest",
        behavior: "smooth",
      });
    }
  }, [activeTab]);

  const navItems: Array<{
    id: ToolTab;
    label: string;
    shortLabel: string;
    icon: typeof Layers;
  }> = [
    {
      id: "model-kv",
      label: t.tabs.modelKv,
      shortLabel: t.tabsShort.modelKv,
      icon: Layers,
    },
    {
      id: "gpus",
      label: t.tabs.gpus,
      shortLabel: t.tabsShort.gpus,
      icon: Cpu,
    },
    {
      id: "bandwidth",
      label: t.tabs.bandwidth,
      shortLabel: t.tabsShort.bandwidth,
      icon: Network,
    },
    {
      id: "roofline",
      label: t.tabs.roofline,
      shortLabel: t.tabsShort.roofline,
      icon: Activity,
    },
  ];

  const handleCopyUrl = async () => {
    const url = getShareUrl ? getShareUrl() : window.location.href;
    let ok = false;
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(url);
        ok = true;
      } catch {
        ok = false;
      }
    }
    if (!ok) {
      try {
        const textarea = document.createElement("textarea");
        textarea.value = url;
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
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false);
        copyTimerRef.current = null;
      }, 1800);
    }
  };

  return (
    <header className="bg-background/95 sticky top-0 z-30 backdrop-blur-md">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="border-border-accent/80 flex flex-wrap items-center justify-between gap-2 border-b py-3 sm:py-4 xl:gap-3">
          {/* Brand */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onSelectTab("model-kv")}
              className="group flex items-center gap-1.5 rounded-md transition-opacity hover:opacity-90 sm:gap-2"
            >
              <BrandMark className="size-6 shrink-0 sm:size-7" />
              <span className="flex items-baseline gap-0.5 text-lg font-semibold tracking-tight sm:text-xl">
                <span className="text-foreground group-hover:decoration-border-accent group-hover:underline group-hover:decoration-1 group-hover:underline-offset-4">
                  UrsaBits
                </span>
                <span className="text-accent font-mono text-sm font-medium">
                  /tools
                </span>
              </span>
            </button>
            <span
              aria-hidden="true"
              className="bg-border hidden h-3.5 w-px md:inline-block"
            />
            <a
              href={
                locale === "zh" ? "https://ursabits.dev/zh/" : "https://ursabits.dev/"
              }
              target="_blank"
              rel="noopener noreferrer"
              className="text-muted-foreground hover:text-accent hidden items-center gap-0.5 text-xs transition-colors md:inline-flex"
            >
              <span>{t.blogLink}</span>
              <ArrowUpRight className="size-3" />
            </a>
          </div>

          {/* Primary Tool Tabs */}
          <nav
            aria-label={t.header.navLabel}
            className="order-3 flex w-full items-center gap-0.5 overflow-x-auto pt-1 sm:order-2 sm:w-auto sm:pt-0 xl:gap-1"
          >
            {navItems.map(item => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  ref={el => {
                    tabButtonRefs.current[item.id] = el;
                  }}
                  type="button"
                  aria-current={isActive ? "page" : undefined}
                  onClick={() => onSelectTab(item.id)}
                  className={`inline-flex shrink-0 items-center gap-1 rounded-md px-1.5 py-1.5 text-xs font-medium transition-colors sm:px-2 lg:text-[13px] xl:gap-1.5 xl:px-3 xl:text-sm ${
                    isActive
                      ? "bg-accent-soft text-accent underline decoration-wavy decoration-1 underline-offset-4"
                      : "text-muted-foreground hover:text-foreground hover:bg-surface"
                  }`}
                >
                  <Icon className="size-3.5 shrink-0" />
                  <span className="sm:hidden">{item.shortLabel}</span>
                  <span className="hidden sm:inline">{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Actions: Share, Locale, Theme */}
          <div className="order-2 flex items-center gap-1 sm:order-3 xl:gap-1.5">
            <button
              type="button"
              onClick={handleCopyUrl}
              className="border-border bg-surface text-muted-foreground hover:border-accent hover:text-accent inline-flex items-center gap-1.5 rounded-md border px-2 py-1.5 text-xs font-medium transition-colors xl:px-2.5"
              title={t.shareLink}
              aria-label={copied ? t.copied : t.shareLink}
            >
              {copied ? (
                <>
                  <Check className="text-viz-emerald size-3.5" />
                  <span className="text-viz-emerald">{t.copied}</span>
                </>
              ) : (
                <>
                  <Link2 className="size-3.5" />
                  <span className="hidden sm:inline">{t.shareLink}</span>
                </>
              )}
            </button>
            <span className="sr-only" role="status" aria-live="polite">
              {copied ? t.copied : ""}
            </span>

            <button
              type="button"
              onClick={onToggleLocale}
              className="hover:text-accent hover:bg-surface text-foreground inline-flex size-8 items-center justify-center rounded-md text-xs font-semibold transition-colors"
              title={t.header.switchLang}
              aria-label={t.header.switchLang}
              style={
                locale === "en"
                  ? {
                      fontFamily:
                        'system-ui, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif',
                    }
                  : undefined
              }
            >
              {locale === "en" ? "中" : "EN"}
            </button>

            <button
              type="button"
              onClick={onToggleTheme}
              className="hover:text-accent hover:bg-surface text-foreground inline-flex size-8 items-center justify-center rounded-md transition-colors"
              title={t.header.toggleTheme}
              aria-label={t.header.toggleTheme}
            >
              {theme === "dark" ? (
                <Sun className="size-4" />
              ) : (
                <Moon className="size-4" />
              )}
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
