import { describe, expect, it, vi } from "vitest";
import { jsonResponse, makeSong, mockFetch } from "../test/fixtures";
import { ApiError, apiUrl, createSong, GENERIC_ERROR, getHealth, getSong, resetPhrases, savePhrases, instrumentalUrl, NETWORK_ERROR, normaliseBase, userMessage, vocalsUrl } from "./client";

describe("createSong", () => {
  it("uploads the file as multipart form data", async () => {
    const fetch = mockFetch(jsonResponse({ song_id: "s1", status: "queued", queue_position: 0 }, 202));
    const file = new File(["abc"], "song.mp3", { type: "audio/mpeg" });

    const created = await createSong({ kind: "upload", file });

    expect(created.song_id).toBe("s1");
    const [url, init] = fetch.mock.calls[0]!;
    expect(url).toBe("/api/songs");
    expect(init?.method).toBe("POST");
    const form = init?.body as FormData;
    expect((form.get("file") as File).name).toBe("song.mp3");
    expect(form.has("youtube_url")).toBe(false);
  });

  it("sends a trimmed YouTube link", async () => {
    const fetch = mockFetch(jsonResponse({ song_id: "s2", status: "queued", queue_position: 1 }, 202));
    await createSong({ kind: "youtube", url: "  https://youtu.be/abcdefg " });
    const form = fetch.mock.calls[0]![1]?.body as FormData;
    expect(form.get("youtube_url")).toBe("https://youtu.be/abcdefg");
    expect(form.has("file")).toBe(false);
  });

  it("turns the server's detail into an ApiError", async () => {
    mockFetch(jsonResponse({ detail: "That file is too big. The limit is 50 MB." }, 413));
    const error = await createSong({ kind: "youtube", url: "https://youtu.be/abcdefg" }).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(413);
    expect(error.message).toBe("That file is too big. The limit is 50 MB.");
  });
});

describe("getSong", () => {
  it("fetches and returns the song", async () => {
    const song = makeSong({ status: "running", stage: "separate", progress: 40 });
    const fetch = mockFetch(jsonResponse(song));
    await expect(getSong("abc123")).resolves.toEqual(song);
    expect(fetch.mock.calls[0]![0]).toBe("/api/songs/abc123");
  });

  it("escapes the id", async () => {
    const fetch = mockFetch(jsonResponse(makeSong()));
    await getSong("a/b?c");
    expect(fetch.mock.calls[0]![0]).toBe("/api/songs/a%2Fb%3Fc");
    expect(instrumentalUrl("a/b")).toBe("/api/songs/a%2Fb/instrumental");
    expect(vocalsUrl("a/b")).toBe("/api/songs/a%2Fb/vocals");
  });

  it("gives a friendly message when the server can't be reached", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    mockFetch(new TypeError("Failed to fetch"));
    const error = await getSong("x").catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(0);
    expect(error.message).toBe(NETWORK_ERROR);
  });

  it("gives a generic message for a non-JSON error page", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    mockFetch(new Response("<html>Bad gateway</html>", { status: 502 }));
    const error = await getSong("x").catch((e) => e);
    expect(error.status).toBe(502);
    expect(error.message).toBe(GENERIC_ERROR);
  });

  it("lets an abort through unchanged", async () => {
    mockFetch(new DOMException("aborted", "AbortError"));
    await expect(getSong("x")).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("misc", () => {
  it("reads health", async () => {
    mockFetch(jsonResponse({ gpu: true, models_loaded: false, queue_length: 2 }));
    await expect(getHealth()).resolves.toEqual({ gpu: true, models_loaded: false, queue_length: 2 });
  });

  it("userMessage hides non-API errors", () => {
    expect(userMessage(new ApiError(404, "Not here."))).toBe("Not here.");
    expect(userMessage(new Error("TypeError: x is undefined"))).toBe(GENERIC_ERROR);
  });
});

describe("apiUrl", () => {
  it("uses the same origin when no API server is configured", () => {
    expect(apiUrl("/api/songs")).toBe("/api/songs");
    expect(apiUrl("/api/songs", "")).toBe("/api/songs");
  });

  it("prefixes the configured API server", () => {
    expect(apiUrl("/api/songs", "https://api.example.com")).toBe("https://api.example.com/api/songs");
  });

  it("tidies the configured base", () => {
    expect(normaliseBase(" https://api.example.com/ ")).toBe("https://api.example.com");
    expect(normaliseBase(undefined)).toBe("");
  });
});

describe("phrase edits", () => {
  it("sends only the times of each phrase", async () => {
    const reply = { phrases: [{ index: 0, start: 1, end: 2.5 }], phrases_edited: true };
    const fetch = mockFetch(jsonResponse(reply));
    await expect(savePhrases("a b", reply.phrases)).resolves.toEqual(reply);
    const [url, init] = fetch.mock.calls[0]!;
    expect(url).toBe("/api/songs/a%20b/phrases");
    expect(init!.method).toBe("PUT");
    expect(JSON.parse(init!.body as string)).toEqual({ phrases: [{ start: 1, end: 2.5 }] });
  });

  it("resets with DELETE", async () => {
    const fetch = mockFetch(jsonResponse({ phrases: [], phrases_edited: false }));
    await resetPhrases("abc");
    expect(fetch.mock.calls[0]![0]).toBe("/api/songs/abc/phrases");
    expect(fetch.mock.calls[0]![1]!.method).toBe("DELETE");
  });
});
