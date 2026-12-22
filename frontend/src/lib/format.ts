/** 75.4 -> "1:15". Negative or missing values show as "0:00". */
export function formatTime(seconds: number | null | undefined): string {
  const total = Math.max(0, Math.floor(seconds ?? 0));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

/** 75.4 -> "1:15.40", for placing phrase edges. */
export function formatPreciseTime(seconds: number): string {
  const total = Math.max(0, Math.round(seconds * 100));
  const m = Math.floor(total / 6000);
  return `${m}:${((total % 6000) / 100).toFixed(2).padStart(5, "0")}`;
}

export function formatDuration(seconds: number): string {
  return `${Math.max(0, seconds).toFixed(1)} s`;
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** Seconds left as a short phrase: "about 40 s", "about 2 min". */
export function formatEta(seconds: number | null | undefined): string | null {
  if (seconds == null || seconds <= 0) return null;
  if (seconds < 60) return `about ${Math.max(5, Math.round(seconds / 5) * 5)} s`;
  return `about ${Math.round(seconds / 60)} min`;
}
