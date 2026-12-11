import { useEffect, useRef, useState } from "react";
import { Trash2, X } from "lucide-react";
import type { ModelSpec } from "../../data/models";
import { parseHfConfigJson, type HfWarningCode } from "../../core/hfConfigParser";
import type { Dictionary } from "../../i18n";

interface HfConfigImportModalProps {
  open: boolean;
  onClose: () => void;
  onImportSpec: (spec: ModelSpec, warningCodes: HfWarningCode[]) => void;
  customModelsCount: number;
  onClearCustomModels: () => void;
  t: Dictionary;
}

const SAMPLE_HF_CONFIG = JSON.stringify(
  {
    architectures: ["DeepseekV3ForCausalLM"],
    num_hidden_layers: 61,
    hidden_size: 7168,
    num_attention_heads: 128,
    kv_lora_rank: 512,
    qk_rope_head_dim: 64,
    qk_nope_head_dim: 128,
    v_head_dim: 128,
    n_routed_experts: 256,
    num_experts_per_tok: 8,
    n_shared_experts: 1,
    moe_intermediate_size: 2048,
    intermediate_size: 18432,
    first_k_dense_replace: 3,
    vocab_size: 129280,
    max_position_embeddings: 163840,
    quantization_config: {
      quant_method: "fp8",
    },
  },
  null,
  2
);

const FOCUSABLE_SELECTOR =
  'a[href], button:not(:disabled), textarea:not(:disabled), input:not(:disabled), select:not(:disabled), [tabindex]:not([tabindex="-1"])';

type HfImportErrorCode = keyof Dictionary["modelKv"]["importErrors"];

function isHfImportErrorCode(code: unknown): code is HfImportErrorCode {
  return (
    code === "invalid_json" ||
    code === "not_object" ||
    code === "missing_fields" ||
    code === "out_of_bounds" ||
    code === "overflow"
  );
}

export function HfConfigImportModal({
  open,
  onClose,
  onImportSpec,
  customModelsCount,
  onClearCustomModels,
  t,
}: HfConfigImportModalProps) {
  const [configInput, setConfigInput] = useState("");
  const [customLabel, setCustomLabel] = useState("");
  const [parseError, setParseError] = useState<string | null>(null);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const labelInputRef = useRef<HTMLInputElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (!open) return;

    previousFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    const focusTimer = window.setTimeout(() => {
      labelInputRef.current?.focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCloseRef.current();
        return;
      }

      if (e.key === "Tab" && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
        );
        if (focusable.length === 0) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey) {
          if (
            document.activeElement === first ||
            !dialogRef.current.contains(document.activeElement)
          ) {
            e.preventDefault();
            last.focus();
          }
        } else if (
          document.activeElement === last ||
          !dialogRef.current.contains(document.activeElement)
        ) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener("keydown", handleKeyDown);
      previousFocusRef.current?.focus();
    };
  }, [open]);

  if (!open) return null;

  const handleSubmit = () => {
    setParseError(null);
    try {
      const { spec, warningCodes } = parseHfConfigJson(configInput, customLabel);
      onImportSpec(spec, warningCodes);
      setConfigInput("");
      setCustomLabel("");
      onClose();
    } catch (err) {
      const code =
        err instanceof Error && "code" in err
          ? (err as { code?: unknown }).code
          : undefined;
      if (isHfImportErrorCode(code)) {
        setParseError(t.modelKv.importErrors[code]);
      } else {
        setParseError(
          err instanceof Error ? err.message : t.modelKv.importErrors.invalid_json
        );
      }
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-labelledby="hf-import-modal-title"
      onClick={e => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        className="bg-surface border-border max-h-[calc(100dvh-2rem)] w-full max-w-xl overflow-y-auto rounded-xl border p-5 shadow-2xl"
      >
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2
              id="hf-import-modal-title"
              className="text-foreground text-base font-semibold"
            >
              {t.modelKv.importModalTitle}
            </h2>
            <p className="text-muted-foreground mt-1 text-xs">
              {t.modelKv.importModalDesc}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={t.common.close}
            className="text-muted-foreground hover:text-foreground rounded p-1"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <input
              ref={labelInputRef}
              type="text"
              value={customLabel}
              onChange={e => setCustomLabel(e.target.value)}
              aria-label={t.modelKv.modelNameOptional}
              placeholder={t.modelKv.modelNameOptional}
              className="bg-background border-border text-foreground focus:border-accent min-w-[180px] flex-1 rounded-md border px-3 py-1.5 text-xs"
            />
            <button
              type="button"
              onClick={() => {
                setConfigInput(SAMPLE_HF_CONFIG);
                setParseError(null);
              }}
              className="border-border bg-background text-muted-foreground hover:text-accent rounded-md border px-2.5 py-1.5 text-xs font-medium"
            >
              {t.modelKv.loadSample}
            </button>
          </div>

          <textarea
            rows={8}
            value={configInput}
            onChange={e => setConfigInput(e.target.value)}
            aria-label={t.modelKv.importModalTitle}
            placeholder='{ "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128, "kv_lora_rank": 512 }'
            className="bg-background border-border text-foreground focus:border-accent h-32 w-full rounded-md border p-3 font-mono text-xs sm:h-48"
          />

          {parseError && (
            <p
              role="alert"
              aria-live="polite"
              className="text-viz-rose text-xs font-medium"
            >
              {parseError}
            </p>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              {customModelsCount > 0 && (
                <button
                  type="button"
                  onClick={onClearCustomModels}
                  className="text-muted-foreground hover:text-viz-rose inline-flex items-center gap-1 text-xs transition-colors"
                >
                  <Trash2 className="size-3.5" />
                  <span>
                    {t.modelKv.clearCustomModels} ({customModelsCount})
                  </span>
                </button>
              )}
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={onClose}
                className="border-border text-muted-foreground hover:text-foreground rounded-md border px-3 py-1.5 text-xs font-medium"
              >
                {t.common.cancel}
              </button>
              <button
                type="button"
                onClick={handleSubmit}
                className="bg-accent text-accent-foreground rounded-md px-4 py-1.5 text-xs font-semibold hover:opacity-90"
              >
                {t.modelKv.parseAndApply}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
