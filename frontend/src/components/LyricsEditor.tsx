import { useId, useRef, useState, type FormEvent } from "react";
import { userMessage } from "../api/client";
import type { ParodyRequest, Song } from "../api/types";
import { NO_PLAN, type ServerPlan } from "../hooks/useLinePlan";
import { formatPreciseTime, formatTime } from "../lib/format";
import { applyPlan, checkLyrics, fitSummary, MAX_LYRICS_CHARS, planLines, rowAt, stampRow } from "../lib/lyrics";

export type LyricsDraft = ParodyRequest;

interface Props {
  song: Song;
  draft: LyricsDraft;
  onChange: (draft: LyricsDraft) => void;
  /** Sends the lyrics to the server. A thrown error is shown under the form. */
  onSubmit: (request: ParodyRequest) => Promise<void>;
  /** The music player's position in seconds, for the "stamp this line" button. */
  currentTime?: () => number | null;
  /** The server's answer for this draft; without one the timings are the browser's guess. */
  serverPlan?: ServerPlan;
}

export function LyricsEditor({ song, draft, onChange, onSubmit, currentTime, serverPlan = NO_PLAN }: Props) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const ids = { lyrics: useId(), help: useId(), error: useId(), pitch: useId(), gain: useId() };

  const phraseCount = song.phrases.length;
  const summary = fitSummary(draft.lyrics, phraseCount);
  const exact = serverPlan.lines && applyPlan(draft.lyrics, serverPlan.lines);
  const plan = exact ?? planLines(draft.lyrics, song.phrases);
  const update = (patch: Partial<LyricsDraft>) => {
    setError(null);
    onChange({ ...draft, ...patch });
  };

  const stamp = () => {
    const el = textarea.current;
    const time = currentTime?.();
    if (!el || time == null) return;
    const row = rowAt(draft.lyrics, el.selectionStart ?? draft.lyrics.length);
    update({ lyrics: stampRow(draft.lyrics, row, time) });
    el.focus();
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    const problem = checkLyrics(draft.lyrics, song.duration) ?? serverPlan.problem;
    if (problem) return setError(problem);
    setError(null);
    setBusy(true);
    try {
      await onSubmit({ ...draft, lyrics: draft.lyrics.trim() });
    } catch (err) {
      setError(userMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} noValidate aria-labelledby="lyrics-heading" className="space-y-4 border-t border-slate-800 pt-6">
      <div className="space-y-1">
        <h3 id="lyrics-heading" className="text-xl font-semibold">Your new lyrics</h3>
        <p id={ids.help} className="text-sm text-slate-400">
          Type one Telugu line for each phrase. To place a line yourself, start it with a time like [01:12], or play the
          music, put the cursor on the line and press "Stamp line".
        </p>
      </div>

      <label htmlFor={ids.lyrics} className="sr-only">New lyrics</label>
      <textarea
        id={ids.lyrics}
        ref={textarea}
        lang="te"
        value={draft.lyrics}
        onChange={(e) => update({ lyrics: e.target.value })}
        rows={Math.min(20, Math.max(8, phraseCount + 1))}
        spellCheck={false}
        placeholder={"నా కొత్త పాట మొదటి లైన్\n[01:12] ఈ లైన్ 1:12 దగ్గర మొదలవుతుంది"}
        aria-describedby={[ids.help, error ? ids.error : ""].filter(Boolean).join(" ")}
        aria-invalid={error ? true : undefined}
        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 font-mono text-base leading-7 focus:border-violet-400 focus:outline-none"
      />

      <div className="flex flex-wrap items-center justify-between gap-3 text-sm">
        <button
          type="button"
          onClick={stamp}
          disabled={!currentTime}
          className="rounded-lg border border-slate-700 px-3 py-1.5 hover:border-slate-500 disabled:opacity-50"
        >
          Stamp line at the music's current time
        </button>
        <span className="tabular-nums text-slate-500">
          {draft.lyrics.length} / {MAX_LYRICS_CHARS}
        </span>
      </div>

      {summary && (
        <p role="status" className={`text-sm ${serverPlan.problem ? "text-amber-300" : "text-slate-300"}`}>
          {serverPlan.problem ?? summary}
        </p>
      )}

      {plan.length > 0 && (
        <details className="rounded-lg bg-slate-900 px-4 py-2 text-sm">
          <summary className="cursor-pointer text-slate-300">Where each line goes</summary>
          <p className="mt-2 text-slate-400">
            {exact ? "This is exactly where each line will be sung." : "These times are approximate."}
          </p>
          <ol aria-label="Line timings" className="mt-2 space-y-1">
            {plan.map((line) => (
              <li key={line.row} className="flex justify-between gap-4">
                <span className="truncate" lang="te">{line.text}</span>
                <span className="shrink-0 tabular-nums text-slate-400">
                  {line.start == null
                    ? "automatic"
                    : line.end == null
                      ? formatTime(line.start)
                      : `${formatPreciseTime(line.start)} to ${formatPreciseTime(line.end)}`}
                  {line.stamped && " (stamped)"}
                </span>
              </li>
            ))}
          </ol>
        </details>
      )}

      <details className="rounded-lg bg-slate-900 px-4 py-2 text-sm">
        <summary className="cursor-pointer text-slate-300">Voice settings</summary>
        <div className="mt-3 grid gap-4 sm:grid-cols-2">
          <div className="space-y-1">
            <label htmlFor={ids.pitch} className="block">
              Pitch shift: {draft.pitch_shift > 0 ? "+" : ""}{draft.pitch_shift} semitones
            </label>
            <input
              id={ids.pitch}
              type="range"
              min={-12}
              max={12}
              step={1}
              value={draft.pitch_shift}
              onChange={(e) => update({ pitch_shift: Number(e.target.value) })}
              className="w-full accent-violet-500"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor={ids.gain} className="block">
              Voice volume: {draft.vocal_gain_db > 0 ? "+" : ""}{draft.vocal_gain_db} dB
            </label>
            <input
              id={ids.gain}
              type="range"
              min={-12}
              max={12}
              step={1}
              value={draft.vocal_gain_db}
              onChange={(e) => update({ vocal_gain_db: Number(e.target.value) })}
              className="w-full accent-violet-500"
            />
          </div>
        </div>
      </details>

      {error && (
        <p id={ids.error} role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">{error}</p>
      )}

      <button
        type="submit"
        disabled={busy}
        className="w-full rounded-xl bg-violet-600 px-4 py-3 font-semibold hover:bg-violet-500 disabled:opacity-60"
      >
        {busy ? "Sending..." : "Make my parody"}
      </button>
    </form>
  );
}
