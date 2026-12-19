import { PARODY_STAGES, type Parody, type ParodyStage } from "../api/types";
import { formatEta, plural } from "../lib/format";
import { ProgressBar, stageStates, StageSteps } from "./StageSteps";

const STAGE_LABELS: Record<ParodyStage, string> = {
  align: "Matching your lines to the song",
  guide: "Making a guide vocal on the melody",
  convert: "Singing it in the original singer's voice",
  mix: "Mixing with the music",
};

function headline(parody: Parody | null): string {
  if (!parody) return "Sending your lyrics...";
  if (parody.status === "queued") {
    const ahead = parody.queue_position ?? 0;
    return ahead > 0 ? `Waiting in line: ${plural(ahead, "job")} ahead of yours.` : "Starting soon...";
  }
  if (parody.status === "failed") return "We couldn't make this parody.";
  return "Making your parody...";
}

interface Props {
  parody: Parody | null;
  /** A temporary problem reaching the server (polling continues). */
  warning?: string | null;
  onEditLyrics: () => void;
}

export function RenderProgress({ parody, warning, onEditLyrics }: Props) {
  const failed = parody?.status === "failed";
  const eta = failed ? null : formatEta(parody?.eta_seconds);

  return (
    <section aria-labelledby="render-heading" className="space-y-6">
      <div className="space-y-1">
        <h2 id="render-heading" className="text-xl font-semibold">{headline(parody)}</h2>
        {eta && <p className="text-slate-400">Ready in {eta}.</p>}
      </div>

      {!failed && <ProgressBar value={parody?.progress ?? 0} label="Parody progress" />}

      <StageSteps stages={PARODY_STAGES} labels={STAGE_LABELS} states={stageStates(PARODY_STAGES, parody)} label="Parody steps" />

      {failed && (
        <p role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">
          {parody?.error ?? "Something went wrong. Please try again."}
        </p>
      )}
      {!failed && warning && (
        <p role="status" className="text-sm text-amber-300">{warning} We'll keep trying.</p>
      )}

      <button
        type="button"
        onClick={onEditLyrics}
        className={failed ? "rounded-xl bg-violet-600 px-4 py-2 font-semibold" : "text-sm text-slate-400 underline hover:text-slate-200"}
      >
        {failed ? "Change lyrics and try again" : "Back to my lyrics"}
      </button>
    </section>
  );
}
