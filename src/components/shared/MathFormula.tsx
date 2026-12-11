import { useEffect, useMemo, useState } from "react";
import type katexType from "katex";

interface MathFormulaProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
}

let cachedKatex: typeof katexType | null = null;
let katexLoadPromise: Promise<typeof katexType> | null = null;

function loadKatex(): Promise<typeof katexType> {
  if (cachedKatex) {
    return Promise.resolve(cachedKatex);
  }
  if (!katexLoadPromise) {
    katexLoadPromise = Promise.all([
      import("katex"),
      import("katex/dist/katex.min.css"),
    ])
      .then(([mod]) => {
        cachedKatex = mod.default;
        return mod.default;
      })
      .catch(err => {
        katexLoadPromise = null;
        throw err;
      });
  }
  return katexLoadPromise;
}

export function MathFormula({
  latex,
  displayMode = true,
  className = "",
}: MathFormulaProps) {
  const [katexLib, setKatexLib] = useState<typeof katexType | null>(() => cachedKatex);

  useEffect(() => {
    if (katexLib) return;
    let cancelled = false;
    loadKatex()
      .then(lib => {
        if (!cancelled) {
          setKatexLib(lib);
        }
      })
      .catch(() => {
        // Keep safe plain-text fallback when KaTeX fails to load
      });
    return () => {
      cancelled = true;
    };
  }, [katexLib]);

  const renderedHtml = useMemo(() => {
    if (!katexLib) return null;
    try {
      return katexLib.renderToString(latex, {
        displayMode,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return null;
    }
  }, [katexLib, latex, displayMode]);

  if (renderedHtml === null) {
    return (
      <div className={`overflow-x-auto ${className}`}>
        <code className="text-muted-foreground font-mono text-xs">{latex}</code>
      </div>
    );
  }

  return (
    <div
      className={`overflow-x-auto ${className}`}
      dangerouslySetInnerHTML={{ __html: renderedHtml }}
    />
  );
}
