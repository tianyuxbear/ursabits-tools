import { describe, expect, it } from "vitest";
import { buildSizingMarkdownReport } from "../markdownReport";
import { getGpuById } from "../../data/gpus";
import { getModelById } from "../../data/models";

describe("buildSizingMarkdownReport", () => {
  it("generates a complete English GFM RFC sizing table with share URL and host offload details", () => {
    const qwen4 = getModelById("qwen4-35b-a3b")!;
    const rtx5090 = getGpuById("rtx-5090")!;
    const md = buildSizingMarkdownReport({
      model: qwen4,
      gpu: rtx5090,
      gpuCount: 1,
      weightPrecision: "nvfp4",
      kvPrecision: "fp8",
      batchSize: 1,
      seqLen: 16384,
      parallelismMode: "tp",
      statePrecision: "fp32",
      offloadConditionalMemory: true,
      shareUrl: "https://tools.ursabits.dev/?tab=model-kv&model=qwen4-35b-a3b",
      locale: "en",
    });

    expect(md).toContain("### Inference Sizing Report — Qwen4-35B-A3B");
    expect(md).toContain("| Metric | Value |");
    expect(md).toContain("32 GiB GDDR7");
    expect(md).not.toContain("32 GiB HBM");
    expect(md).toContain("FP8 Host");
    expect(md).toContain("FITS");
    expect(md).toContain("Prefill Bound (TTFT)");
    expect(md).toContain("Decode Bound (TPOT)");
    expect(md).toContain(
      "https://tools.ursabits.dev/?tab=model-kv&model=qwen4-35b-a3b"
    );
  });

  it("generates Chinese Markdown report, flags OOM & TP-replicated KV, escapes pipes, and strips heading newlines", () => {
    const q38 = getModelById("qwen3.8-2.4t-a95b")!;
    const b200 = getGpuById("b200-sxm")!;
    const md = buildSizingMarkdownReport({
      model: { ...q38, name: "Qwen3.8 | 2.4T\nCustom" },
      gpu: b200,
      gpuCount: 8,
      weightPrecision: "fp8",
      kvPrecision: "fp8",
      batchSize: 64,
      seqLen: 65536,
      parallelismMode: "tp",
      statePrecision: "fp32",
      locale: "zh",
    });

    expect(md).toContain("### 推理显存与性能估算 — Qwen3.8 | 2.4T Custom");
    expect(md).not.toContain("2.4T\nCustom");
    expect(md).toContain("1440 GiB HBM3e");
    expect(md).toContain("| 指标 | 估算值 |");
    expect(md).toContain("Qwen3.8 \\| 2.4T Custom");
    expect(md).toContain("显存不足 (OOM)");
    expect(md).toContain("TP-replicated");
    expect(md).toContain("带宽受限");
  });
});
