import { describe, expect, it } from "vitest";
import {
  applyPlan, checkLyrics, fitPhrases, fitSummary, formatStamp, MAX_LYRIC_LINES, parseLyrics, planLines, rowAt, sameTimings, stampRow,
} from "./lyrics";

const phrases = [
  { index: 0, start: 10, end: 14 },
  { index: 1, start: 14.5, end: 20 }, // 0.5 s gap after phrase 0: the closest pair
  { index: 2, start: 30, end: 40 }, // the longest
];

describe("parseLyrics", () => {
  it("reads timestamps and skips blank and empty stamped rows", () => {
    expect(parseLyrics("మొదటి లైన్\n\n[01:12.5] రెండో లైన్\n[00:30]\n  [1:05]మూడో  ")).toEqual([
      { row: 0, text: "మొదటి లైన్", timestamp: null, badStamp: false },
      { row: 2, text: "రెండో లైన్", timestamp: 72.5, badStamp: false },
      { row: 4, text: "మూడో", timestamp: 65, badStamp: false },
    ]);
  });

  it("flags seconds of 60 or more", () => {
    expect(parseLyrics("[00:75] a")[0]?.badStamp).toBe(true);
  });

  it("handles Windows line ends", () => {
    expect(parseLyrics("a\r\nb").map((r) => r.row)).toEqual([0, 1]);
  });
});

describe("checkLyrics", () => {
  it("passes good lyrics", () => expect(checkLyrics("a\n[00:12] b", 200)).toBeNull());
  it("asks for lyrics when empty", () => expect(checkLyrics("  \n ", 200)).toBe("Please type your lyrics first."));
  it("needs a line with words", () => expect(checkLyrics("[00:10]", 200)).toBe("Please enter at least one lyric line."));
  it("limits length and line count", () => {
    expect(checkLyrics("a".repeat(5001), 200)).toMatch(/too long/);
    expect(checkLyrics(Array(MAX_LYRIC_LINES + 1).fill("ఆ").join("\n"), 200)).toMatch(/at most 200 lines/);
  });
  it("names the line with a bad or late stamp", () => {
    expect(checkLyrics("a\n[00:61] b", 200)).toBe("Line 2: timestamps must look like [mm:ss], with seconds under 60.");
    expect(checkLyrics("[03:20] a", 200)).toBe("Line 1: that timestamp is later than the end of the song.");
    expect(checkLyrics("[03:20] a", null)).toBeNull();
  });
});

describe("stamps", () => {
  it("formats stamps the server can read", () => {
    expect(formatStamp(72.54)).toBe("[01:12.5]");
    expect(formatStamp(5)).toBe("[00:05.0]");
    expect(formatStamp(59.97)).toBe("[01:00.0]");
    expect(formatStamp(-1)).toBe("[00:00.0]");
    expect(parseLyrics(`${formatStamp(125.3)} x`)[0]?.timestamp).toBeCloseTo(125.3);
  });

  it("adds or replaces the stamp on one row", () => {
    expect(stampRow("a\nb", 1, 12)).toBe("a\n[00:12.0] b");
    expect(stampRow("[00:01] a", 0, 3.25)).toBe("[00:03.3] a");
    expect(stampRow("a\n", 1, 4)).toBe("a\n[00:04.0] ");
    expect(stampRow("a", 5, 4)).toBe("a");
  });

  it("finds the row under the cursor", () => {
    expect(rowAt("ab\ncd\nef", 0)).toBe(0);
    expect(rowAt("ab\ncd\nef", 4)).toBe(1);
    expect(rowAt("ab\ncd\nef", 99)).toBe(2);
  });
});

describe("fitPhrases (same rule as the server)", () => {
  it("keeps phrases when counts match", () => {
    expect(fitPhrases(3, phrases)).toEqual([{ start: 10, end: 14 }, { start: 14.5, end: 20 }, { start: 30, end: 40 }]);
  });

  it("joins the closest neighbours when there are fewer lines", () => {
    expect(fitPhrases(2, phrases)).toEqual([{ start: 10, end: 20 }, { start: 30, end: 40 }]);
  });

  it("splits the longest phrase when there are more lines", () => {
    expect(fitPhrases(4, phrases)).toEqual([
      { start: 10, end: 14 }, { start: 14.5, end: 20 }, { start: 30, end: 35 }, { start: 35, end: 40 },
    ]);
  });

  it("returns nothing without phrases or lines", () => {
    expect(fitPhrases(3, [])).toEqual([]);
    expect(fitPhrases(0, phrases)).toEqual([]);
  });
});

describe("planLines / fitSummary", () => {
  it("gives every line its phrase start when nothing is stamped", () => {
    expect(planLines("a\nb", phrases).map((l) => l.start)).toEqual([10, 30]);
  });

  it("only knows stamped starts once a stamp is used", () => {
    expect(planLines("a\n[00:50] b", phrases)).toEqual([
      { row: 0, text: "a", start: null, end: null, stamped: false },
      { row: 1, text: "b", start: 50, end: null, stamped: true },
    ]);
  });

  it("puts the server's timings on the lines as typed", () => {
    const planned = [
      { text: "a", start: 10, end: 14, stamped: false },
      { text: "b", start: 49.8, end: 53, stamped: true },
    ];
    expect(applyPlan("\na!\n[00:50] b", planned)).toEqual([
      { row: 1, text: "a!", start: 10, end: 14, stamped: false },
      { row: 2, text: "b", start: 49.8, end: 53, stamped: true },
    ]);
    expect(applyPlan("a", planned)).toBeNull();
  });

  it("knows which edits leave the timings alone", () => {
    expect(sameTimings("a\n[00:50] b", "x y\n\n[0:50] z")).toBe(true);
    expect(sameTimings("a\nb", "a")).toBe(false);
    expect(sameTimings("[00:50] b", "[00:51] b")).toBe(false);
  });

  it("explains how lines meet phrases", () => {
    expect(fitSummary("", 3)).toBeNull();
    expect(fitSummary("a\nb\nc", 3)).toBe("One line for each phrase. Nice.");
    expect(fitSummary("a\nb", 3)).toMatch(/2 lines for 3 phrases: some neighbouring phrases will be joined/);
    expect(fitSummary("a\nb\nc\nd", 3)).toMatch(/longest phrases will be split/);
    expect(fitSummary("a", 0)).toMatch(/spread evenly/);
    expect(fitSummary("[00:01] a", 3)).toMatch(/Every line has a timestamp/);
    expect(fitSummary("[00:01] a\nb", 3)).toMatch(/the others share/);
  });
});
