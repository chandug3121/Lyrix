import { SONG_STAGES, type Song, type SongStage } from "../api/types";
import { plural } from "../lib/format";

const STAGE_LABELS: Record<SongStage, string> = {
  fetch: "Getting the song",
  separate: "Separating the voice from the music",
  analyse: "Finding the sung phrases and melody",
};

type StepState = "done" | "active" | "pending";

export function stepStates(song: Song | null): StepState[] {
  if (!song || song.status === "queued") return SONG_STAGES.map(() => "pending");
  if (song.status === "done") return SONG_STAGES.map(() => "done");
  const current = SONG_STAGES.indexOf(song.stage as SongStage);
  const active = current < 0 ? 0 : current;
  return SONG_STAGES.map((_, i) => (i < active ? "done" : i === active ? "active" : "pending"));
}

function headline(song: Song | null): string {
  if (!song) return "Sending your song...";
  if (song.status === "queued") {
    const ahead = song.queue_position ?? 0;
    return ahead > 0 ? `Waiting in line: ${plural(ahead, "song")} ahead of yours.` : "Starting soon...";
  }
  if (song.status === "failed") return "We couldn't prepare this song.";
  return "Preparing your song...";
}

const MARK: Record<StepState, string> = { done: "✓", active: "•", pending: "" };

interface Props {
  song: Song | null;
  /** A temporary problem reaching the server (polling continues). */
  warning?: string | null;
  onStartOver: () => void;
}

export function PreparationProgress({ song, warning, onStartOver }: Props) {
  const failed = song?.status === "failed";
  const progress = Math.round(Math.min(100, Math.max(0, song?.progress ?? 0)));
  const states = stepStates(song);

  return (
    <section aria-labelledby="prep-heading" className="space-y-6">
      <div className="space-y-1">
        <h2 id="prep-heading" className="text-xl font-semibold">{headline(song)}</h2>
        {song?.title && <p className="text-slate-400">{song.title}</p>}
      </div>

      {!failed && (
        <div
          role="progressbar"
          aria-label="Preparation progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={progress}
          className="h-3 overflow-hidden rounded-full bg-slate-800"
        >
          <div className="h-full rounded-full bg-violet-500 transition-[width] duration-500" style={{ width: `${progress}%` }} />
        </div>
      )}

      <ol className="space-y-3">
        {SONG_STAGES.map((stage, i) => {
          const state = states[i] ?? "pending";
          return (
            <li key={stage} data-state={state} className="flex items-center gap-3">
              <span
                aria-hidden="true"
                className={`flex h-6 w-6 items-center justify-center rounded-full text-xs ${
                  state === "done" ? "bg-emerald-600" : state === "active" ? "animate-pulse bg-violet-600" : "bg-slate-800"
                }`}
              >
                {MARK[state]}
              </span>
              <span className={state === "pending" ? "text-slate-500" : ""}>
                {STAGE_LABELS[stage]}
                <span className="sr-only"> ({state === "active" ? "in progress" : state})</span>
              </span>
            </li>
          );
        })}
      </ol>

      {failed && (
        <p role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">
          {song?.error ?? "Something went wrong. Please try again."}
        </p>
      )}
      {!failed && warning && (
        <p role="status" className="text-sm text-amber-300">{warning} We'll keep trying.</p>
      )}

      <button type="button" onClick={onStartOver} className="text-sm text-slate-400 underline hover:text-slate-200">
        {failed ? "Try another song" : "Choose another song instead"}
      </button>
    </section>
  );
}
