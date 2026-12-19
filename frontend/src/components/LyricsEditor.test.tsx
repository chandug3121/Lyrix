import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import type { ParodyRequest } from "../api/types";
import { EMPTY_DRAFT } from "../hooks/useLyricsDraft";
import { doneSong } from "../test/fixtures";
import { LyricsEditor } from "./LyricsEditor";

function Harness({ onSubmit = vi.fn(async () => {}), currentTime, initial = EMPTY_DRAFT }: {
  onSubmit?: (r: ParodyRequest) => Promise<void>;
  currentTime?: () => number | null;
  initial?: ParodyRequest;
}) {
  const [draft, setDraft] = useState(initial);
  return <LyricsEditor song={doneSong()} draft={draft} onChange={setDraft} onSubmit={onSubmit} currentTime={currentTime} />;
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
