import { describe, expect, it } from "vitest";
import { formatDuration, formatEta, formatTime, plural, formatPreciseTime } from "./format";

describe("formatTime", () => {
  it("shows minutes and zero-padded seconds", () => {
    expect(formatTime(0)).toBe("0:00");
    expect(formatTime(5.9)).toBe("0:05");
    expect(formatTime(75.4)).toBe("1:15");
    expect(formatTime(600)).toBe("10:00");
  });

  it("treats missing or negative values as zero", () => {
    expect(formatTime(null)).toBe("0:00");
    expect(formatTime(undefined)).toBe("0:00");
    expect(formatTime(-3)).toBe("0:00");
  });
});

describe("formatDuration / plural", () => {
  it("formats seconds with one decimal", () => {
    expect(formatDuration(4.25)).toBe("4.3 s");
    expect(formatDuration(-1)).toBe("0.0 s");
  });

  it("pluralises", () => {
    expect(plural(1, "phrase")).toBe("1 phrase");
    expect(plural(24, "phrase")).toBe("24 phrases");
    expect(plural(0, "song")).toBe("0 songs");
  });
});

describe("formatEta", () => {
  it("rounds to a friendly phrase", () => {
    expect(formatEta(null)).toBeNull();
    expect(formatEta(0)).toBeNull();
    expect(formatEta(3)).toBe("about 5 s");
    expect(formatEta(43)).toBe("about 45 s");
    expect(formatEta(150)).toBe("about 3 min");
  });
});

describe("formatPreciseTime", () => {
  it("shows hundredths and carries into minutes", () => {
    expect(formatPreciseTime(75.4)).toBe("1:15.40");
    expect(formatPreciseTime(59.999)).toBe("1:00.00");
    expect(formatPreciseTime(-1)).toBe("0:00.00");
  });
});
