import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { PhraseEdits } from "../hooks/usePhraseEdits";
import { doneSong } from "../test/fixtures";
import { PhraseEditor } from "./PhraseEditor";

const song = doneSong(); // phrase 2 is 15-20, so the strip shows 11-24 (13 s)

function makeEdits(overrides: Partial<PhraseEdits> = {}): PhraseEdits {
  return { song, status: "idle", error: null, change: vi.fn(), reset: vi.fn(), flush: vi.fn(async () => {}), ...overrides };
}

beforeEach(() => {
  // 100 px per second for phrase 2
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ left: 0, width: 1300 } as DOMRect);
});

const edge = (name: string) => screen.getByRole("slider", { name });

describe("PhraseEditor", () => {
  it("shows nothing to drag until a phrase is chosen", () => {
    render(<PhraseEditor song={song} index={null} edits={makeEdits()} />);
    expect(screen.queryByRole("slider")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reset all phrases" })).not.toBeInTheDocument();
  });

  it("previews a drag and saves it on release", () => {
    const edits = makeEdits();
    render(<PhraseEditor song={song} index={1} edits={edits} />);
    const end = edge("Phrase 2 end");
    fireEvent.pointerDown(end, { clientX: 905, button: 0, pointerId: 1 }); // grabbed 5 px off the edge at 900
    fireEvent.pointerMove(end, { clientX: 1055, pointerId: 1 });
    expect(screen.getByTestId("phrase-edit-times")).toHaveTextContent("0:15.00 to 0:21.50 · 6.5 s");
    expect(edits.change).not.toHaveBeenCalled();

    fireEvent.pointerUp(end, { clientX: 1055, pointerId: 1 });
    expect(edits.change).toHaveBeenCalledExactlyOnceWith([
      song.phrases[0], { index: 1, start: 15, end: 21.5 }, song.phrases[2],
    ]);
  });

  it("does not drag past the phrase before", () => {
    const edits = makeEdits();
    render(<PhraseEditor song={song} index={1} edits={edits} />);
    const start = edge("Phrase 2 start");
    fireEvent.pointerDown(start, { clientX: 400, button: 0, pointerId: 1 });
    fireEvent.pointerUp(start, { clientX: 10, pointerId: 1 });
    expect(vi.mocked(edits.change).mock.calls[0]![0][1]!.start).toBe(14.5);
  });

  it("ignores a plain click and a cancelled drag", () => {
    const edits = makeEdits();
    render(<PhraseEditor song={song} index={1} edits={edits} />);
    const end = edge("Phrase 2 end");
    fireEvent.pointerDown(end, { clientX: 900, button: 0, pointerId: 1 });
    fireEvent.pointerUp(end, { clientX: 900, pointerId: 1 });
    fireEvent.pointerDown(end, { clientX: 900, button: 0, pointerId: 1 });
    fireEvent.pointerMove(end, { clientX: 1000, pointerId: 1 });
    fireEvent.pointerCancel(end, { pointerId: 1 });
    expect(edits.change).not.toHaveBeenCalled();
    expect(end).toHaveAttribute("aria-valuenow", "20");
  });

  it("moves an edge with the keyboard", async () => {
    const edits = makeEdits();
    render(<PhraseEditor song={song} index={1} edits={edits} />);
    const start = edge("Phrase 2 start");
    expect(start).toHaveAttribute("aria-valuemin", "14.5");
    expect(start).toHaveAttribute("aria-valuemax", "19.5");
    start.focus();
    await userEvent.keyboard("{ArrowRight}{Shift>}{ArrowLeft}{/Shift}");
    expect(vi.mocked(edits.change).mock.calls.map((c) => c[0][1]!.start)).toEqual([15.05, 14.5]);
  });

  it("offers a retry after a failed save and a reset after edits", async () => {
    const edits = makeEdits({ status: "failed", error: "We couldn't reach LyriX." });
    render(<PhraseEditor song={{ ...song, phrases_edited: true }} index={null} edits={edits} />);
    expect(screen.getByRole("alert")).toHaveTextContent("We couldn't reach LyriX.");
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(edits.flush).toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Reset all phrases" }));
    expect(edits.reset).toHaveBeenCalled();
  });
});
