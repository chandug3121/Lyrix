import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import { SongInput } from "./SongInput";

const mp3 = () => new File(["audio"], "song.mp3", { type: "audio/mpeg" });

describe("SongInput", () => {
  it("submits a chosen file", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<SongInput onSubmit={onSubmit} />);
    const user = userEvent.setup();

    await user.upload(screen.getByLabelText("Song file"), mp3());
    expect(screen.getByText("song.mp3")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Prepare song" }));

    expect(onSubmit).toHaveBeenCalledWith({ kind: "upload", file: expect.objectContaining({ name: "song.mp3" }) });
  });

  it("asks for a file before submitting", async () => {
    const onSubmit = vi.fn();
    render(<SongInput onSubmit={onSubmit} />);
    await userEvent.click(screen.getByRole("button", { name: "Prepare song" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Please choose a song file first.");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("rejects a non-audio file without sending it", async () => {
    const onSubmit = vi.fn();
    render(<SongInput onSubmit={onSubmit} />);
    const user = userEvent.setup({ applyAccept: false });
    await user.upload(screen.getByLabelText("Song file"), new File(["x"], "notes.txt"));
    expect(screen.getByRole("alert")).toHaveTextContent("Please upload an audio file such as MP3, WAV or M4A.");
    await user.click(screen.getByRole("button", { name: "Prepare song" }));
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("submits a YouTube link from the other tab", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<SongInput onSubmit={onSubmit} />);
    const user = userEvent.setup();

    await user.click(screen.getByRole("tab", { name: "YouTube link" }));
    expect(screen.getByRole("tab", { name: "YouTube link" })).toHaveAttribute("aria-selected", "true");
    await user.type(screen.getByLabelText("YouTube link"), " https://youtu.be/abcdefg ");
    await user.click(screen.getByRole("button", { name: "Prepare song" }));

    expect(onSubmit).toHaveBeenCalledWith({ kind: "youtube", url: "https://youtu.be/abcdefg" });
  });

  it("rejects a link that isn't YouTube", async () => {
    const onSubmit = vi.fn();
    render(<SongInput onSubmit={onSubmit} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("tab", { name: "YouTube link" }));
    await user.type(screen.getByLabelText("YouTube link"), "https://vimeo.com/123");
    await user.click(screen.getByRole("button", { name: "Prepare song" }));
    expect(screen.getByRole("alert")).toHaveTextContent("That doesn't look like a YouTube video link.");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("shows the server's message when sending fails and lets the user retry", async () => {
    const onSubmit = vi.fn().mockRejectedValueOnce(new ApiError(503, "LyriX is busy. Please try again in a minute."));
    render(<SongInput onSubmit={onSubmit} />);
    const user = userEvent.setup();
    await user.upload(screen.getByLabelText("Song file"), mp3());
    await user.click(screen.getByRole("button", { name: "Prepare song" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("LyriX is busy. Please try again in a minute.");
    expect(screen.getByRole("button", { name: "Prepare song" })).toBeEnabled();
  });

  it("disables the button while uploading", async () => {
    let finish!: () => void;
    const onSubmit = vi.fn(() => new Promise<void>((resolve) => (finish = resolve)));
    render(<SongInput onSubmit={onSubmit} />);
    const user = userEvent.setup();
    await user.upload(screen.getByLabelText("Song file"), mp3());
    await user.click(screen.getByRole("button", { name: "Prepare song" }));

    const button = screen.getByRole("button", { name: "Uploading..." });
    expect(button).toBeDisabled();
    finish();
    expect(await screen.findByRole("button", { name: "Prepare song" })).toBeEnabled();
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });
});
