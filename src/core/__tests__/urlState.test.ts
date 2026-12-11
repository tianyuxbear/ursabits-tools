import { describe, expect, it } from "vitest";
import {
  DEFAULT_WORKBENCH_STATE,
  parseStateFromSearch,
  resolveInitialLocale,
  serializeStateToSearch,
  type WorkbenchState,
} from "../urlState";

describe("urlState (parsing, clamping, round-trip & defaults)", () => {
  it("uses gb300-nvl72 and mxfp4 as defaults and returns full defaults on empty search", () => {
    expect(DEFAULT_WORKBENCH_STATE.gpuId).toBe("gb300-nvl72");
    expect(DEFAULT_WORKBENCH_STATE.weightPrecision).toBe("mxfp4");
    expect(parseStateFromSearch("")).toEqual(DEFAULT_WORKBENCH_STATE);
  });

  it("round-trips non-default state cleanly across all lifted fields", () => {
    const custom: WorkbenchState = {
      tab: "bandwidth",
      modelId: "kimi-k3",
      gpuId: "rubin-vr200",
      gpuCount: 72,
      weightPrecision: "nvfp4",
      kvPrecision: "int4",
      batchSize: 128,
      seqLen: 131072,
      transferGb: 256.5,
      includeQuantOverhead: false,
      prefixReusePct: 60,
      pagedOverheadPct: 8,
      parallelismMode: "dp-ep",
      statePrecision: "bf16",
      offloadConditionalMemory: false,
    };

    const query = serializeStateToSearch(custom);
    expect(query).toContain("pm=dp-ep");
    expect(query).toContain("sp=bf16");
    expect(query).toContain("qo=0");
    expect(query).toContain("off=0");
    expect(query).toContain("pr=60");
    expect(query).toContain("po=8");
    expect(query).toContain("xfer=256.5");

    expect(parseStateFromSearch(query)).toEqual(custom);
  });

  it("omits default advanced params from serialized URL to keep share links compact", () => {
    const query = serializeStateToSearch(DEFAULT_WORKBENCH_STATE);
    expect(query).not.toContain("pm=");
    expect(query).not.toContain("sp=");
    expect(query).not.toContain("qo=");
    expect(query).not.toContain("off=");
    expect(query).not.toContain("pr=");
    expect(query).not.toContain("po=");
    expect(query).not.toContain("xfer=");
  });

  it("normalizes orphan ?w=fp32 to bf16 and clamps extreme / NaN query params", () => {
    const parsed = parseStateFromSearch(
      "?tab=invalid&w=fp32&kv=nope&ngpu=99999&bs=-5&seq=999999999&pr=200&po=-10&xfer=NaN&pm=weird&sp=int8"
    );
    expect(parsed.tab).toBe(DEFAULT_WORKBENCH_STATE.tab);
    expect(parsed.weightPrecision).toBe("bf16");
    expect(parsed.kvPrecision).toBe(DEFAULT_WORKBENCH_STATE.kvPrecision);
    expect(parsed.gpuCount).toBe(1024);
    expect(parsed.batchSize).toBe(1);
    expect(parsed.seqLen).toBe(10_485_760);
    expect(parsed.prefixReusePct).toBe(95);
    expect(parsed.pagedOverheadPct).toBe(0);
    expect(parsed.transferGb).toBe(DEFAULT_WORKBENCH_STATE.transferGb);
    expect(parsed.parallelismMode).toBe("tp");
    expect(parsed.statePrecision).toBe("fp32");
  });

  it("handles hostile query strings (Infinity, 1e309, floats, string booleans, duplicate keys, prototype keys)", () => {
    const hostile = parseStateFromSearch(
      "?ngpu=Infinity&bs=-Infinity&seq=1e309&pr=3.7&po=12.4&qo=false&off=true&model=__proto__&gpu=constructor&tab=roofline&tab=gpus"
    );
    expect(hostile.gpuCount).toBe(DEFAULT_WORKBENCH_STATE.gpuCount);
    expect(hostile.batchSize).toBe(DEFAULT_WORKBENCH_STATE.batchSize);
    expect(hostile.seqLen).toBe(DEFAULT_WORKBENCH_STATE.seqLen);
    expect(hostile.prefixReusePct).toBe(4);
    expect(hostile.pagedOverheadPct).toBe(12);
    expect(hostile.includeQuantOverhead).toBe(false);
    expect(hostile.offloadConditionalMemory).toBe(true);
    expect(hostile.modelId).toBe("__proto__");
    expect(hostile.tab).toBe("roofline");
  });

  it("resolves initial locale prioritizing valid ?lang= over storedLocale with safe fallbacks", () => {
    expect(resolveInitialLocale("?lang=zh", "en")).toBe("zh");
    expect(resolveInitialLocale("?lang=zh", null)).toBe("zh");
    expect(resolveInitialLocale("?lang=en", "zh")).toBe("en");
    expect(resolveInitialLocale("?lang=en", null)).toBe("en");
    expect(resolveInitialLocale("?lang=fr", "zh")).toBe("zh");
    expect(resolveInitialLocale("?lang=fr", "en")).toBe("en");
    expect(resolveInitialLocale("?lang=fr", null)).toBe("en");
    expect(resolveInitialLocale("", "zh")).toBe("zh");
    expect(resolveInitialLocale("", "en")).toBe("en");
    expect(resolveInitialLocale("", "invalid")).toBe("en");
    expect(resolveInitialLocale("", null)).toBe("en");
  });
});
