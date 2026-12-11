import { describe, expect, it } from "vitest";
import {
  formatAi,
  formatBandwidthGbs,
  formatBytesBinary,
  formatBytesDecimal,
  formatCount,
  formatDurationSeconds,
  formatFlops,
  formatFlopsRate,
  formatParams,
  GIB,
} from "../format";

describe("format utilities", () => {
  it("formats binary and decimal bytes and guards non-finite/non-positive values", () => {
    expect(formatBytesBinary(GIB)).toBe("1.00 GiB");
    expect(formatBytesBinary(1024 * GIB)).toBe("1.00 TiB");
    expect(formatBytesBinary(0)).toBe("0 B");
    expect(formatBytesBinary(Number.NaN)).toBe("0 B");
    expect(formatBytesBinary(Infinity)).toBe("0 B");

    expect(formatBytesDecimal(1e9)).toBe("1.00 GB");
    expect(formatBytesDecimal(1.5e12)).toBe("1.50 TB");
    expect(formatBytesDecimal(-5)).toBe("0 B");
  });

  it("formats parameter counts and guards NaN / negative values cleanly", () => {
    expect(formatParams(Number.NaN)).toBe("0 B");
    expect(formatParams(-1)).toBe("0 B");
    expect(formatParams(0)).toBe("0 B");
    expect(formatParams(3.4)).toBe("3.40B");
    expect(formatParams(35)).toBe("35.0B");
    expect(formatParams(671)).toBe("671B");
    expect(formatParams(1600)).toBe("1.60T");
  });

  it("formats FLOPs and FLOPs rates (GF/TF/PF/EF) in both label and compact axis modes", () => {
    expect(formatFlops(0)).toBe("0 FLOPs");
    expect(formatFlops(1.5e15)).toBe("1.50 PFLOPs");

    expect(formatFlopsRate(Number.NaN)).toBe("0 TF");
    expect(formatFlopsRate(0.5)).toBe("500 GF");
    expect(formatFlopsRate(989.5)).toBe("990 TF");
    expect(formatFlopsRate(15000)).toBe("15.0 PF");
    expect(formatFlopsRate(25_600_000)).toBe("25.6 EF");

    expect(formatFlopsRate(100, true)).toBe("100T");
    expect(formatFlopsRate(1000, true)).toBe("1P");
    expect(formatFlopsRate(1_000_000, true)).toBe("1E");
  });

  it("formats bandwidth, duration, and counts including the 999,999 rounding boundary", () => {
    expect(formatBandwidthGbs(8000, "GB/s")).toBe("8.00 TB/s");
    expect(formatBandwidthGbs(100, "Gbps")).toBe("800 Gb/s");
    expect(formatBandwidthGbs(200, "Gbps")).toBe("1.60 Tb/s");
    expect(formatBandwidthGbs(Number.NaN)).toBe("—");

    expect(formatDurationSeconds(0)).toBe("0 s");
    expect(formatDurationSeconds(5e-7)).toBe("500.0 ns");
    expect(formatDurationSeconds(1.5e-5)).toBe("15.0 μs");
    expect(formatDurationSeconds(0.025)).toBe("25.00 ms");
    expect(formatDurationSeconds(12.34)).toBe("12.34 s");
    expect(formatDurationSeconds(125)).toBe("2m 5.0s");
    expect(formatDurationSeconds(3660)).toBe("1h 1m");

    expect(formatCount(Number.NaN)).toBe("0");
    expect(formatCount(9999)).toBe("9,999");
    expect(formatCount(999_949)).toBe("999.9K");
    expect(formatCount(999_999)).toBe("1.00M");
    expect(formatCount(1_250_000)).toBe("1.25M");
    expect(formatCount(10_485_760)).toBe("10.49M");
    expect(formatCount(999_995_000)).toBe("1.00B");
    expect(formatCount(1_500_000_000)).toBe("1.50B");
  });

  it("formats arithmetic intensity (formatAi) cleanly across decimal, integer, k, and M scales", () => {
    expect(formatAi(0)).toBe("0.0");
    expect(formatAi(Number.NaN)).toBe("0.0");
    expect(formatAi(-5)).toBe("0.0");
    expect(formatAi(4.25)).toBe("4.3");
    expect(formatAi(42.3)).toBe("42");
    expect(formatAi(999.4)).toBe("999");
    expect(formatAi(999.6)).toBe("1.0k");
    expect(formatAi(1_540)).toBe("1.5k");
    expect(formatAi(258_231)).toBe("258k");
    expect(formatAi(999_500)).toBe("1.0M");
    expect(formatAi(51_229_267)).toBe("51.2M");
    expect(formatAi(125_400_000)).toBe("125M");
  });

  it("covers high-magnitude byte/bandwidth branches (>=100 truncation, PiB/PB, <10/10-99/100-999 GB/s)", () => {
    expect(formatBytesBinary(150 * GIB)).toBe("150.0 GiB");
    expect(formatBytesBinary(1024 ** 5)).toBe("1.00 PiB");
    expect(formatBytesDecimal(150e9)).toBe("150.0 GB");
    expect(formatBytesDecimal(1e15)).toBe("1.00 PB");
    expect(formatBandwidthGbs(6.25, "GB/s")).toBe("6.25 GB/s");
    expect(formatBandwidthGbs(63.02, "GB/s")).toBe("63.0 GB/s");
    expect(formatBandwidthGbs(450, "GB/s")).toBe("450 GB/s");
    expect(formatBandwidthGbs(6.25, "Gbps")).toBe("50.0 Gb/s");
  });
});
