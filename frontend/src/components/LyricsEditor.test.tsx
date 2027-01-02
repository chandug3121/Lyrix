import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import type { ParodyRequest } from "../api/types";
import type { ServerPlan } from "../hooks/useLinePlan";
import { EMPTY_DRAFT } from "../hooks/useLyricsDraft";
import { doneSong } from "../test/fixtures";
import { LyricsEditor } from "./LyricsEditor";

function Harness({ onSubmit = vi.fn(async () => {}), currentTime, initial = EMPTY_DRAFT, serverPlan }: {
  onSubmit?: (r: ParodyRequest) => Promise<void>;
  currentTime?: () => number | null;
  initial?: ParodyRequest;
  serverPlan?: ServerPlan;
}) {
  const [draft, setDraft] = useState(initial);
  return (
    <LyricsEditor
      song={doneSong()}
      draft={draft}
      onChange={setDraft}
      onSubmit={onSubmit}
      currentTime={currentTime}
      serverPlan={serverPlan}
    />
  );
}

const box = () => screen.getByLabelText("New lyrics") as HTMLTextAreaElement;

describe("LyricsEditor", () => {
  it("sends trimmed lyrics with the voice settings", async () => {
    const onSubmit = vi.fn(async () => {});
    render(<Harness onSubmit={onSubmit} />);
    fireEvent.change(box(), { target: { value: "  మొదటి లైన్\nరెండో లైన్\nమూడో లైన్\n" } });
    fireEvent.change(screen.getByLabelText(/Pitch shift/), { target: { value: "-3" } });
    fireEvent.change(screen.getByLabelText(/Voice volume/), { target: { value: "4" } });

    expect(screen.getByLabelText(/Pitch shift/)).toHaveAccessibleName("Pitch shift: -3 semitones");
    expect(screen.getByLabelText(/Voice volume/)).toHaveAccessibleName("Voice volume: +4 dB");
    expect(screen.getByText("One line for each phrase. Nice.")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Make my parody" }));
    expect(onSubmit).toHaveBeenCalledWith({ lyrics: "మొదటి లైన్\nరెండో లైన్\nమూడో లైన్", pitch_shift: -3, vocal_gain_db: 4 });
  });

  it("shows where each line will be sung", () => {
    render(<Harness initial={{ ...EMPTY_DRAFT, lyrics: "a\nb" }} />);
    const rows = within(screen.getByRole("list", { name: "Line timings" })).getAllByRole("listitem");
    expect(rows.map((r) => r.textContent)).toEqual(["a0:10", "b1:02"]);
    expect(screen.getByText(/2 lines for 3 phrases/)).toBeInTheDocument();
    expect(screen.getByText("These times are approximate.")).toBeInTheDocument();
  });

  it("shows the server's exact times when it has them", () => {
    const lines = [
      { text: "a", start: 10, end: 14.35, stamped: false },
      { text: "b", start: 62.31, end: 70.25, stamped: true },
    ];
    render(<Harness initial={{ ...EMPTY_DRAFT, lyrics: "a\n[01:02.5] b" }} serverPlan={{ lines, problem: null }} />);
    const rows = within(screen.getByRole("list", { name: "Line timings" })).getAllByRole("listitem");
    expect(rows.map((r) => r.textContent)).toEqual(["a0:10.00 to 0:14.35", "b1:02.31 to 1:10.25 (stamped)"]);
    expect(screen.getByText("This is exactly where each line will be sung.")).toBeInTheDocument();
  });

  it("warns about lyrics the server can't place, and doesn't send them", async () => {
    const onSubmit = vi.fn(async () => {});
    const problem = "Some timestamps are too close together for the lines between them.";
    render(
      <Harness onSubmit={onSubmit} initial={{ ...EMPTY_DRAFT, lyrics: "a" }} serverPlan={{ lines: null, problem }} />,
    );
    expect(screen.getByRole("status")).toHaveTextContent(problem);
    await userEvent.click(screen.getByRole("button", { name: "Make my parody" }));
    expect(screen.getByRole("alert")).toHaveTextContent(problem);
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("checks the lyrics before sending", async () => {
    const onSubmit = vi.fn(async () => {});
    render(<Harness onSubmit={onSubmit} />);
    await userEvent.click(screen.getByRole("button", { name: "Make my parody" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Please type your lyrics first.");
    expect(box()).toHaveAttribute("aria-invalid", "true");

    fireEvent.change(box(), { target: { value: "[04:00] too late" } });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Make my parody" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Line 1: that timestamp is later than the end of the song.");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("shows the server's error", async () => {
    const onSubmit = vi.fn(async () => {
      throw new ApiError(410, "This song's files have expired. Please add it again.");
    });
    render(<Harness onSubmit={onSubmit} initial={{ ...EMPTY_DRAFT, lyrics: "a" }} />);
    await userEvent.click(screen.getByRole("button", { name: "Make my parody" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("files have expired");
    expect(screen.getByRole("button", { name: "Make my parody" })).toBeEnabled();
  });

  it("stamps the line under the cursor with the music's time", async () => {
    render(<Harness currentTime={() => 72.5} initial={{ ...EMPTY_DRAFT, lyrics: "first\nsecond" }} />);
    box().setSelectionRange(8, 8); // inside "second"
    await userEvent.click(screen.getByRole("button", { name: /Stamp line/ }));
    expect(box().value).toBe("first\n[01:12.5] second");
    expect(screen.getByText(/the others share/)).toBeInTheDocument();
  });

  it("disables stamping without a player", () => {
    render(<Harness />);
    expect(screen.getByRole("button", { name: /Stamp line/ })).toBeDisabled();
  });
});
