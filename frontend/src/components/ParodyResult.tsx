import { parodyDownloadUrl } from "../api/client";
import type { Parody } from "../api/types";
import { formatTime } from "../lib/format";

interface Props {
  parody: Parody;
  title: string | null;
  onEditLyrics: () => void;
  onStartOver: () => void;
}

function totalSeconds(parody: Parody): number {
  return Object.values(parody.timings ?? {}).reduce((sum, t) => sum + t, 0);
}

export function ParodyResult({ parody, title, onEditLyrics, onStartOver }: Props) {
  const src = parodyDownloadUrl(parody.parody_id);
  const took = totalSeconds(parody);

  return (
    <section aria-labelledby="result-heading" className="space-y-6">
      <div className="space-y-1">
        <p className="text-sm font-medium uppercase tracking-wide text-emerald-400">Parody ready</p>
        <div className="flex flex-wrap items-center gap-3">
          <h2 id="result-heading" className="text-2xl font-semibold">{title ?? "Your parody"}</h2>
          <span className="rounded-full bg-amber-400 px-3 py-0.5 text-xs font-bold uppercase tracking-wide text-slate-950">
            AI parody
          </span>
        </div>
        {took > 0 && <p className="text-slate-400">Made in {formatTime(took)}.</p>}
      </div>

      <audio controls preload="metadata" src={src} className="w-full" aria-label="Parody preview">
        Your browser can't play audio here.
      </audio>

      <a
        href={src}
        download
        className="block w-full rounded-xl bg-violet-600 px-4 py-3 text-center font-semibold hover:bg-violet-500"
      >
        Download MP3
      </a>

      <p className="rounded-lg bg-slate-900 px-4 py-3 text-sm text-slate-300">
        This is an AI parody. The MP3 is tagged as one; please say so when you share it, and get permission from the
        song's owners first.
      </p>

      <div className="flex flex-wrap justify-between gap-3 text-sm">
        <button type="button" onClick={onEditLyrics} className="text-slate-300 underline hover:text-white">
          Change the lyrics and make it again
        </button>
        <button type="button" onClick={onStartOver} className="text-slate-400 underline hover:text-slate-200">
          Use a different song
        </button>
      </div>
    </section>
  );
}
