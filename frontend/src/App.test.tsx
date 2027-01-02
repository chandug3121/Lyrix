import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { POLL_MS } from "./hooks/useSong";
import { doneParody, doneSong, jsonResponse, makeParody, makeSong, mockFetch } from "./test/fixtures";

afterEach(() => {
  vi.useRealTimers();
  window.localStorage.clear();
});

const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS); });

/** POST /plan: line k at k seconds. */
function planReply(init?: RequestInit): Response {
  const { lyrics } = JSON.parse(init!.body as string) as { lyrics: string };
  const lines = lyrics.trim().split("\n").map((text, k) => ({ text, start: k, end: k + 0.5, stamped: false }));
  return jsonResponse({ lines });
}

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

  it("shows the hourly limit under the form", async () => {
    const detail = "You've made a lot of songs in the last hour. Please try again in about 12 minutes.";
    mockFetch(jsonResponse({ detail }, 429));
    render(<App />);
    const user = userEvent.setup();
    await user.upload(screen.getByLabelText("Song file"), new File(["a"], "song.mp3", { type: "audio/mpeg" }));
    await user.click(screen.getByRole("button", { name: "Prepare song" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(detail);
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

describe("App: lyrics to parody", () => {
  /** Answers by URL so the song poll and the parody poll can interleave. */
  function routes(parodyReplies: Response[]) {
    let p = 0;
    return mockFetch((url, init) => {
      if (url === "/api/songs/abc123") return jsonResponse(doneSong());
      if (url === "/api/songs/abc123/plan") return planReply(init);
      if (url === "/api/songs/abc123/parodies" && init?.method === "POST") {
        return jsonResponse({ parody_id: "p1", status: "queued", queue_position: 0 }, 202);
      }
      if (url === "/api/parodies/p1") return parodyReplies[Math.min(p++, parodyReplies.length - 1)]!.clone();
      return jsonResponse({ detail: "unexpected" }, 500);
    });
  }

  it("writes lyrics, follows the render and plays the result", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    window.history.replaceState(null, "", "/?song=abc123");
    const fetch = routes([
      jsonResponse(makeParody({ status: "running", stage: "guide", progress: 30 })),
      jsonResponse(doneParody()),
    ]);
    render(<App />);
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });

    await user.type(await screen.findByLabelText("New lyrics"), "ఒకటి{enter}రెండు{enter}మూడు");
    expect(await screen.findByText("0:02.00 to 0:02.50")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Make my parody" }));

    expect(await screen.findByRole("heading", { name: "Making your parody..." })).toBeInTheDocument();
    expect(window.location.search).toBe("?song=abc123&parody=p1");
    const post = fetch.mock.calls.find((c) => c[0] === "/api/songs/abc123/parodies")!;
    expect(JSON.parse(post[1]!.body as string)).toEqual({ lyrics: "ఒకటి\nరెండు\nమూడు", pitch_shift: 0, vocal_gain_db: 0 });

    await tick();
    expect(await screen.findByRole("link", { name: "Download MP3" })).toHaveAttribute("href", "/api/parodies/p1/download");
    expect(screen.getByRole("heading", { level: 2 })).toHaveTextContent("Naatu Song");

    // back to the editor: the lyrics are still there
    await user.click(screen.getByRole("button", { name: "Change the lyrics and make it again" }));
    expect(window.location.search).toBe("?song=abc123");
    expect(await screen.findByLabelText("New lyrics")).toHaveValue("ఒకటి\nరెండు\nమూడు");
  });

  it("saves moved phrases before rendering and keeps them on the way back", async () => {
    window.history.replaceState(null, "", "/?song=abc123");
    const calls: string[] = [];
    mockFetch((url, init) => {
      if (url === "/api/songs/abc123/plan") return planReply(init);
      if (init?.method) calls.push(`${init.method} ${url}`);
      if (init?.method === "PUT") {
        const { phrases } = JSON.parse(init.body as string) as { phrases: object[] };
        return jsonResponse({ phrases: phrases.map((p, index) => ({ index, ...p })), phrases_edited: true });
      }
      if (init?.method === "POST") return jsonResponse({ parody_id: "p1", status: "queued", queue_position: 0 }, 202);
      return jsonResponse(url === "/api/parodies/p1" ? doneParody() : doneSong());
    });
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    render(<App />);
    const user = userEvent.setup();

    await user.click(await screen.findByRole("button", { name: /^Phrase 1/ }));
    screen.getByRole("slider", { name: "Phrase 1 start" }).focus();
    await user.keyboard("{Shift>}{ArrowRight}{ArrowRight}{/Shift}");
    await user.type(screen.getByLabelText("New lyrics"), "ఒకటి");
    await user.click(screen.getByRole("button", { name: "Make my parody" }));

    await screen.findByRole("link", { name: "Download MP3" });
    expect(calls.at(-1)).toBe("POST /api/songs/abc123/parodies");
    expect(calls.at(-2)).toBe("PUT /api/songs/abc123/phrases");

    await user.click(screen.getByRole("button", { name: "Change the lyrics and make it again" }));
    expect(await screen.findByRole("button", { name: /^Phrase 1/ })).toHaveTextContent("0:11 to 0:14 · 3.5 s");
  });

  it("resumes a parody from the address bar", async () => {
    window.history.replaceState(null, "", "/?song=abc123&parody=p1");
    routes([jsonResponse(doneParody())]);
    render(<App />);
    expect(await screen.findByLabelText("Parody preview")).toBeInTheDocument();
  });

  it("handles an expired parody link", async () => {
    window.history.replaceState(null, "", "/?song=abc123&parody=p1");
    routes([jsonResponse({ detail: "We couldn't find that parody. It may have expired." }, 404)]);
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("couldn't find that parody");
    await userEvent.click(screen.getByRole("button", { name: "Back to my lyrics" }));
    expect(await screen.findByLabelText("New lyrics")).toBeInTheDocument();
  });

  it("returns to the editor after a failed render", async () => {
    window.history.replaceState(null, "", "/?song=abc123&parody=p1");
    routes([jsonResponse(makeParody({ status: "failed", stage: "convert", error: "The GPU ran out of memory." }))]);
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("The GPU ran out of memory.");
    await userEvent.click(screen.getByRole("button", { name: "Change lyrics and try again" }));
    expect(await screen.findByRole("button", { name: "Make my parody" })).toBeInTheDocument();
  });
});

describe("App: takedown page", () => {
  const site = jsonResponse({ contact_email: "help@lyrix.example", retention_hours: 24 });

  it("opens from a parody with its link filled in, and goes back to it", async () => {
    window.history.replaceState(null, "", "/?song=abc123&parody=p1");
    mockFetch((url) => {
      if (url === "/api/site") return site.clone();
      return jsonResponse(url === "/api/parodies/p1" ? doneParody() : doneSong());
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByLabelText("Parody preview");
    await user.click(screen.getByRole("link", { name: "Ask for a takedown" }));

    expect(window.location.search).toBe("?song=abc123&parody=p1&page=takedown");
    const mail = await screen.findByRole("link", { name: "Email a takedown request" });
    expect(decodeURIComponent(mail.getAttribute("href")!)).toContain(`${window.location.origin}/?song=abc123&parody=p1`);

    await user.click(screen.getByRole("button", { name: "Back to LyriX" }));
    expect(window.location.search).toBe("?song=abc123&parody=p1");
    expect(await screen.findByLabelText("Parody preview")).toBeInTheDocument();
  });

  it("opens straight from its own address", async () => {
    window.history.replaceState(null, "", "/?page=takedown");
    mockFetch(site.clone());
    render(<App />);
    expect(screen.getByRole("heading", { name: "Ask for a takedown" })).toBeInTheDocument();
    expect(await screen.findByText("help@lyrix.example")).toBeInTheDocument();
  });
});
