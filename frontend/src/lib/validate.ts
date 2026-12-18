// Client-side checks that mirror the server's, so users hear about a wrong
// file or link before a 50 MB upload. The server still checks everything.

export const ALLOWED_EXTENSIONS = [
  ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".flac", ".opus", ".webm", ".mp4", ".mkv", ".wma",
] as const;

export const MAX_UPLOAD_MB = 50;

const YOUTUBE_URL =
  /^(https?:\/\/)?(www\.|m\.|music\.)?(youtube\.com\/(watch\?(.*&)?v=|shorts\/|embed\/|live\/)|youtu\.be\/)[\w-]{6,}/i;

export function isYoutubeUrl(url: string): boolean {
  return YOUTUBE_URL.test(url.trim());
}

/** A friendly sentence if the file can't be sent, otherwise null. */
export function checkFile(file: File, maxMb: number = MAX_UPLOAD_MB): string | null {
  const dot = file.name.lastIndexOf(".");
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
  if (!(ALLOWED_EXTENSIONS as readonly string[]).includes(ext)) {
    return "Please upload an audio file such as MP3, WAV or M4A.";
  }
  if (file.size === 0) return "That file is empty.";
  if (file.size > maxMb * 1024 * 1024) return `That file is too big. The limit is ${maxMb} MB.`;
  return null;
}

/** A friendly sentence if the link can't be sent, otherwise null. */
export function checkYoutubeUrl(url: string): string | null {
  if (!url.trim()) return "Please paste a YouTube link.";
  if (!isYoutubeUrl(url)) return "That doesn't look like a YouTube video link.";
  return null;
}
