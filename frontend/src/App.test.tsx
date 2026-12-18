import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { POLL_MS } from "./hooks/useSong";
import { doneSong, jsonResponse, makeSong, mockFetch } from "./test/fixtures";

afterEach(() => vi.useRealTimers());

const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS); });

describe("App", () => {
  it("goes from upload to preparation progress to the phrase view", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const fetch = mockFetch(
      jsonResponse({ song_id: "abc123", status: "queued", queue_position: 0 }, 202),
      jsonResponse(makeSong({ status: "running", stage: "separate", progress: 40, title: "Samajavaragamana" })),
      jsonResponse(doneSong({ title: "Samajavaragamana" })),
    );
    render(<App />);
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });

    await user.upload(screen.getByLabelText("Song file"), new File(["a"], "song.mp3", { type: "audio/mpeg" }));
    await user.click(screen.getByRole("button", { name: "Prepare song" }));

    expect(await screen.findByRole("progressbar")).toHaveAttribute("aria-valuenow", "40");
    expect(window.location.search).toBe("?song=abc123");

    await tick();
    expect(await screen.findByText("This song has 3 phrases.", { exact: false })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Samajavaragamana");
    expect(fetch.mock.calls.map((c) => c[0])).toEqual(["/api/songs", "/api/songs/abc123", "/api/songs/abc123"]);
  });

  it("resumes a song from the address bar", async () => {
    window.history.replaceState(null, "", "/?song=abc123");
    mockFetch(jsonResponse(doneSong()));
    render(<App />);
    expect(await screen.findByRole("list", { name: "Sung phrases" })).toBeInTheDocument();
  });

  it("shows an expired song and lets the user add another", async () => {
    window.history.replaceState(null, "", "/?song=old");
    mockFetch(jsonResponse({ detail: "We couldn't find that song. It may have expired; please add it again." }, 404));
    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent("It may have expired");
    await userEvent.click(screen.getByRole("button", { name: "Add a song" }));
    expect(screen.getByRole("button", { name: "Prepare song" })).toBeInTheDocument();
    expect(window.location.search).toBe("");
  });

  it("shows a failed preparation and returns to the start", async () => {
    window.history.replaceState(null, "", "/?song=abc123");
    mockFetch(jsonResponse(makeSong({ status: "failed", stage: "fetch", error: "That video is private." })));
    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent("That video is private.");
    await userEvent.click(screen.getByRole("button", { name: "Try another song" }));
    expect(screen.getByRole("tab", { name: "Upload a file" })).toBeInTheDocument();
  });

  it("keeps the form and shows the error when the server refuses the song", async () => {
    mockFetch(jsonResponse({ detail: "That doesn't look like a YouTube video link." }, 400));
    render(<App />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("tab", { name: "YouTube link" }));
    await user.type(screen.getByLabelText("YouTube link"), "https://youtu.be/abcdefg");
    await user.click(screen.getByRole("button", { name: "Prepare song" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("That doesn't look like a YouTube video link.");
    expect(window.location.search).toBe("");
  });

  it("goes back to the form with the browser's Back button", async () => {
    window.history.replaceState(null, "", "/?song=abc123");
    mockFetch(jsonResponse(doneSong()));
    render(<App />);
    await screen.findByRole("list", { name: "Sung phrases" });

    act(() => {
      window.history.replaceState(null, "", "/");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(screen.getByRole("button", { name: "Prepare song" })).toBeInTheDocument();
  });
});
