import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { doneSong } from "../test/fixtures";
import { PhraseView } from "./PhraseView";

describe("PhraseView", () => {
  it("lists every phrase with its times", () => {
    render(<PhraseView song={doneSong()} instrumentalSrc="/api/songs/abc123/instrumental" onStartOver={() => {}} />);

    expect(screen.getByRole("heading")).toHaveTextContent("Naatu Song");
    expect(screen.getByText("3:20 · This song has 3 phrases.")).toBeInTheDocument();
    const items = within(screen.getByRole("list", { name: "Sung phrases" })).getAllByRole("button");
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent("Phrase 1");
    expect(items[0]).toHaveTextContent("0:10 to 0:14 · 4.5 s");
    expect(items[2]).toHaveTextContent("1:02 to 1:10 · 8.3 s");
  });

  it("draws each phrase on the timeline at its place in the song", () => {
    render(<PhraseView song={doneSong()} instrumentalSrc="x" onStartOver={() => {}} />);
    const bars = Array.from(screen.getByTestId("phrase-timeline").children) as HTMLElement[];
    expect(bars).toHaveLength(3);
    expect(bars[0]!.style.left).toBe("5%"); // 10 s of 200 s
    expect(bars[1]!.style.width).toBe("2.5%"); // 5 s of 200 s
  });

  it("plays the instrumental from a clicked phrase", async () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    render(<PhraseView song={doneSong()} instrumentalSrc="/api/songs/abc123/instrumental" onStartOver={() => {}} />);

    const audio = screen.getByLabelText("Music without vocals") as HTMLAudioElement;
    expect(audio.getAttribute("src")).toBe("/api/songs/abc123/instrumental");

    const third = screen.getByRole("button", { name: /Phrase 3/ });
    await userEvent.click(third);
    expect(audio.currentTime).toBe(62);
    expect(play).toHaveBeenCalled();
    expect(third).toHaveAttribute("aria-pressed", "true");
  });

  it("still works when the browser blocks playback", async () => {
    vi.spyOn(HTMLMediaElement.prototype, "play").mockRejectedValue(new Error("NotAllowedError"));
    render(<PhraseView song={doneSong()} instrumentalSrc="x" onStartOver={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /Phrase 1/ }));
    expect(screen.getByRole("button", { name: /Phrase 1/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("explains what to do when no phrases were found", () => {
    render(<PhraseView song={doneSong({ phrases: [], phrase_count: 0, title: null })} instrumentalSrc="x" onStartOver={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Your song");
    expect(screen.getByText(/couldn't find separate sung phrases/)).toBeInTheDocument();
    expect(screen.getByText(/\[01:12\]/)).toBeInTheDocument();
    expect(screen.queryByRole("list")).not.toBeInTheDocument();
  });

  it("offers to start over", async () => {
    const onStartOver = vi.fn();
    render(<PhraseView song={doneSong()} instrumentalSrc="x" onStartOver={onStartOver} />);
    await userEvent.click(screen.getByRole("button", { name: "Use a different song" }));
    expect(onStartOver).toHaveBeenCalled();
  });
});
