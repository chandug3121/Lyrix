import { describe, expect, it } from "vitest";
import { doneParody, jsonResponse, mockFetch } from "../test/fixtures";
import { ApiError, createParody, getParody, parodyDownloadUrl } from "./client";

describe("parody API calls", () => {
  it("posts the lyrics and settings as JSON", async () => {
    const fetch = mockFetch(jsonResponse({ parody_id: "p1", status: "queued", queue_position: 0 }, 202));
    const created = await createParody("abc 123", { lyrics: "లైన్", pitch_shift: -2, vocal_gain_db: 3 });

    expect(created.parody_id).toBe("p1");
    const [url, init] = fetch.mock.calls[0]!;
    expect(url).toBe("/api/songs/abc%20123/parodies");
    expect(init?.method).toBe("POST");
    expect((init?.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
    expect(JSON.parse(init?.body as string)).toEqual({ lyrics: "లైన్", pitch_shift: -2, vocal_gain_db: 3 });
  });

  it("passes the server's validation sentence through", async () => {
    mockFetch(jsonResponse({ detail: "Please type your lyrics first." }, 422));
    const error = await createParody("s", { lyrics: " ", pitch_shift: 0, vocal_gain_db: 0 }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).message).toBe("Please type your lyrics first.");
  });

  it("reads a parody and builds its download link", async () => {
    const fetch = mockFetch(jsonResponse(doneParody()));
    expect((await getParody("p1")).download_url).toBe("/api/parodies/p1/download");
    expect(fetch.mock.calls[0]![0]).toBe("/api/parodies/p1");
    expect(parodyDownloadUrl("a/b")).toBe("/api/parodies/a%2Fb/download");
  });
});
