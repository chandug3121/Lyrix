import { describe, expect, it } from "vitest";
import { checkFile, checkYoutubeUrl, isYoutubeUrl } from "./validate";

const file = (name: string, size = 10) => new File([new Uint8Array(size)], name);

describe("isYoutubeUrl", () => {
  it.each([
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "youtube.com/watch?feature=share&v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ",
    "https://m.youtube.com/shorts/abcdefg",
    "https://music.youtube.com/watch?v=abcdefg",
    "  https://youtu.be/abcdefg  ",
  ])("accepts %s", (url) => expect(isYoutubeUrl(url)).toBe(true));

  it.each(["https://vimeo.com/123456", "https://youtube.com/", "youtu.be/abc", "not a link", ""])(
    "rejects %s",
    (url) => expect(isYoutubeUrl(url)).toBe(false),
  );
});

describe("checkYoutubeUrl", () => {
  it("asks for a link when empty", () => expect(checkYoutubeUrl("  ")).toBe("Please paste a YouTube link."));
  it("rejects other sites", () => expect(checkYoutubeUrl("https://vimeo.com/1")).toMatch(/YouTube video link/));
  it("passes a good link", () => expect(checkYoutubeUrl("https://youtu.be/abcdefg")).toBeNull());
});

describe("checkFile", () => {
  it("accepts audio files in any case", () => {
    expect(checkFile(file("song.MP3"))).toBeNull();
    expect(checkFile(file("పాట.m4a"))).toBeNull();
  });

  it("rejects non-audio extensions", () => {
    expect(checkFile(file("notes.txt"))).toMatch(/audio file/);
    expect(checkFile(file("noext"))).toMatch(/audio file/);
  });

  it("rejects empty and too-big files", () => {
    expect(checkFile(file("a.mp3", 0))).toBe("That file is empty.");
    expect(checkFile(file("a.mp3", 2 * 1024 * 1024), 1)).toBe("That file is too big. The limit is 1 MB.");
  });
});
