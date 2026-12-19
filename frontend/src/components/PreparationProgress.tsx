import { SONG_STAGES, type Song, type SongStage } from "../api/types";
import { plural } from "../lib/format";
import { ProgressBar, stageStates, StageSteps, type StepState } from "./StageSteps";

const STAGE_LABELS: Record<SongStage, string> = {
  fetch: "Getting the song",
  separate: "Separating the voice from the music",
  analyse: "Finding the sung phrases and melody",
};

export function stepStates(song: Song | null): StepState[] {
  return stageStates(SONG_STAGES, song);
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

interface Props {
  song: Song | null;
  /** A temporary problem reaching the server (polling continues). */
  warning?: string | null;
  onStartOver: () => void;
}

export function PreparationProgress({ song, warning, onStartOver }: Props) {
  const failed = song?.status === "failed";

  return (
    <section aria-labelledby="prep-heading" className="space-y-6">
      <div className="space-y-1">
        <h2 id="prep-heading" className="text-xl font-semibold">{headline(song)}</h2>
        {song?.title && <p className="text-slate-400">{song.title}</p>}
      </div>

      {!failed && <ProgressBar value={song?.progress ?? 0} label="Preparation progress" />}

      <StageSteps stages={SONG_STAGES} labels={STAGE_LABELS} states={stepStates(song)} label="Preparation steps" />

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
