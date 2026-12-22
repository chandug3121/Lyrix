import { describe, expect, it } from "vitest";
import { doneSong } from "../test/fixtures";
import { edgeLimits, editWindow, hasRoom, moveEdge, songLength } from "./phrases";

const phrases = doneSong().phrases; // 10-14.5, 15-20, 62-70.25

describe("moveEdge", () => {
  it("moves one edge and leaves the rest alone", () => {
    const moved = moveEdge(phrases, 1, "end", 22.004, 200);
    expect(moved[1]).toEqual({ index: 1, start: 15, end: 22 });
    expect(moved[0]).toBe(phrases[0]);
    expect(phrases[1]!.end).toBe(20);
  });

  it("stops at the neighbours", () => {
    expect(moveEdge(phrases, 1, "start", 3, 200)[1]!.start).toBe(14.5);
    expect(moveEdge(phrases, 1, "end", 99, 200)[1]!.end).toBe(62);
  });

  it("stops at the start and end of the song", () => {
    expect(moveEdge(phrases, 0, "start", -5, 200)[0]!.start).toBe(0);
    expect(moveEdge(phrases, 2, "end", 500, 200)[2]!.end).toBe(200);
  });

  it("keeps a phrase at least half a second long", () => {
    expect(moveEdge(phrases, 0, "start", 14.4, 200)[0]!.start).toBe(14);
    expect(moveEdge(phrases, 0, "end", 1, 200)[0]!.end).toBe(10.5);
  });
});

describe("limits and zoom", () => {
  it("gives the range of each edge", () => {
    expect(edgeLimits(phrases, 1, "start", 200)).toEqual([14.5, 19.5]);
    expect(edgeLimits(phrases, 1, "end", 200)).toEqual([15.5, 62]);
  });

  it("zooms in around a phrase, inside the song", () => {
    expect(editWindow({ start: 2, end: 5 }, 200)).toEqual({ start: 0, end: 9 });
    expect(editWindow({ start: 190, end: 199 }, 200)).toEqual({ start: 186, end: 200 });
  });

  it("knows when an edge is too close to the side", () => {
    const view = { start: 6, end: 18 };
    expect(hasRoom(view, { start: 10, end: 14 }, 200)).toBe(true);
    expect(hasRoom(view, { start: 10, end: 17.5 }, 200)).toBe(false);
    expect(hasRoom({ start: 0, end: 18 }, { start: 0, end: 14 }, 200)).toBe(true);
  });

  it("uses the last phrase when the song length is unknown", () => {
    expect(songLength(doneSong({ duration: null }))).toBe(70.25);
  });
});
