import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { PhraseEdits } from "../hooks/usePhraseEdits";
import { doneSong } from "../test/fixtures";
import { PhraseView } from "./PhraseView";

describe("PhraseView", () => {
  it("lists every phrase with its times", () => {
    render(<PhraseView song={doneSong()} instrumentalSrc="/api/songs/abc123/instrumental" vocalsSrc="/api/songs/abc123/vocals" onStartOver={() => {}} />);

    expect(screen.getByRole("heading")).toHaveTextContent("Naatu Song");
    expect(screen.getByText("3:20 · This song has 3 phrases.")).toBeInTheDocument();
    const items = within(screen.getByRole("list", { name: "Sung phrases" })).getAllByRole("button");
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent("Phrase 1");
    expect(items[0]).toHaveTextContent("0:10 to 0:14 · 4.5 s");
    expect(items[2]).toHaveTextContent("1:02 to 1:10 · 8.3 s");
  });

  it("draws each phrase on the timeline at its place in the song", () => {
    render(<PhraseView song={doneSong()} instrumentalSrc="x" vocalsSrc="/api/songs/abc123/vocals" onStartOver={() => {}} />);
    const bars = Array.from(screen.getByTestId("phrase-timeline").children) as HTMLElement[];
    expect(bars).toHaveLength(3);
    expect(bars[0]!.style.left).toBe("5%"); // 10 s of 200 s
    expect(bars[1]!.style.width).toBe("2.5%"); // 5 s of 200 s
  });

  it("plays the instrumental from a clicked phrase", async () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    render(<PhraseView song={doneSong()} instrumentalSrc="/api/songs/abc123/instrumental" vocalsSrc="/api/songs/abc123/vocals" onStartOver={() => {}} />);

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
    render(<PhraseView song={doneSong()} instrumentalSrc="x" vocalsSrc="/api/songs/abc123/vocals" onStartOver={() => {}} />);
    await userEvent.click(screen.getByRole("button", { name: /Phrase 1/ }));
    expect(screen.getByRole("button", { name: /Phrase 1/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("explains what to do when no phrases were found", () => {
    render(<PhraseView song={doneSong({ phrases: [], phrase_count: 0, title: null })} instrumentalSrc="x" vocalsSrc="/api/songs/abc123/vocals" onStartOver={() => {}} />);
    expect(screen.getByRole("heading")).toHaveTextContent("Your song");
    expect(screen.getByText(/couldn't find separate sung phrases/)).toBeInTheDocument();
    expect(screen.getByText(/\[01:12\]/)).toBeInTheDocument();
    expect(screen.queryByRole("list")).not.toBeInTheDocument();
  });

  it("offers to start over", async () => {
    const onStartOver = vi.fn();
    render(<PhraseView song={doneSong()} instrumentalSrc="x" vocalsSrc="/api/songs/abc123/vocals" onStartOver={onStartOver} />);
    await userEvent.click(screen.getByRole("button", { name: "Use a different song" }));
    expect(onStartOver).toHaveBeenCalled();
  });

  describe("Music / Singer switch", () => {
    const view = (props: { edits?: PhraseEdits } = {}) =>
      render(<PhraseView song={doneSong()} instrumentalSrc="/music" vocalsSrc="/singer" onStartOver={() => {}} {...props} />);
    const player = () => document.querySelector("audio")!;

    it("starts on the music and switches to the singer at the same moment", async () => {
      const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
      view();
      expect(screen.getByRole("radio", { name: "Music" })).toBeChecked();
      player().currentTime = 42;

      await userEvent.click(screen.getByRole("radio", { name: "Singer" }));
      expect(player()).toHaveAttribute("src", "/singer");
      expect(player()).toHaveAccessibleName("Singer without music");
      expect(player().currentTime).toBe(42);
      expect(play).not.toHaveBeenCalled(); // it was paused, so it stays paused

      await userEvent.click(screen.getByRole("radio", { name: "Music" }));
      expect(player()).toHaveAttribute("src", "/music");
      expect(player().currentTime).toBe(42);
    });

    it("keeps playing when switched mid-song", async () => {
      const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
      view();
      vi.spyOn(player(), "paused", "get").mockReturnValue(false);
      await userEvent.click(screen.getByRole("radio", { name: "Singer" }));
      expect(play).toHaveBeenCalledOnce();
    });

    it("plays a clicked phrase on the chosen track", async () => {
      vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
      view();
      await userEvent.click(screen.getByRole("radio", { name: "Singer" }));
      await userEvent.click(screen.getByRole("button", { name: /Phrase 3/ }));
      expect(player()).toHaveAttribute("src", "/singer");
      expect(player().currentTime).toBe(62);
    });

    it("seeks again if the browser forgot the place while loading", async () => {
      view();
      player().currentTime = 42;
      await userEvent.click(screen.getByRole("radio", { name: "Singer" }));
      player().currentTime = 0;
      fireEvent.loadedMetadata(player());
      expect(player().currentTime).toBe(42);
    });

    it("shows the same choice in the phrase editor", async () => {
      vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
      const edits: PhraseEdits = {
        song: doneSong(), status: "idle", error: null, change: vi.fn(), reset: vi.fn(), flush: vi.fn(async () => {}),
      };
      view({ edits });
      await userEvent.click(screen.getByRole("button", { name: /Phrase 2/ }));
      const inEditor = within(screen.getByRole("group", { name: "Adjust phrase 2" }));
      await userEvent.click(inEditor.getByRole("radio", { name: "Singer" }));
      expect(player()).toHaveAttribute("src", "/singer");
      const atPlayer = within(screen.getByRole("radiogroup", { name: "What to play" }));
      expect(atPlayer.getByRole("radio", { name: "Singer" })).toBeChecked();
    });

    it("says when a track can't be played, until another one is chosen", async () => {
      view();
      await userEvent.click(screen.getByRole("radio", { name: "Singer" }));
      fireEvent.error(player());
      expect(screen.getByRole("alert")).toHaveTextContent("We couldn't play the singer's voice.");
      await userEvent.click(screen.getByRole("radio", { name: "Music" }));
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });
  });
});
