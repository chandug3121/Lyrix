import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import type { Song } from "../api/types";
import type { PhraseEdits } from "../hooks/usePhraseEdits";
import { formatDuration, formatPreciseTime } from "../lib/format";
import { edgeLimits, editWindow, hasRoom, moveEdge, songLength, type Edge, type Span } from "../lib/phrases";

interface Props {
  song: Song;
  /** The phrase being edited, or null when none is selected yet. */
  index: number | null;
  edits: PhraseEdits;
  /** Shown beside the strip: the switch for what the player plays. */
  trackSwitch?: ReactNode;
}

const EDGES: readonly Edge[] = ["start", "end"];
const STEP = 0.05;
const BIG_STEP = 0.5;

const STATUS_TEXT = { idle: "", saving: "Saving...", saved: "Saved", failed: "" } as const;

/** A zoomed-in strip around one phrase, with a handle on each edge to drag or move with the arrow keys. */
export function PhraseEditor({ song, index, edits, trackSwitch }: Props) {
  return (
    <div className="space-y-3">
      {index != null && song.phrases[index] && (
        <EdgeStrip key={index} song={song} index={index} edits={edits} trackSwitch={trackSwitch} />
      )}

      {edits.error && (
        <p role="alert" className="flex items-center justify-between gap-3 rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">
          {edits.error}
          <button type="button" onClick={() => edits.flush().catch(() => {})} className="shrink-0 underline">
            Try again
          </button>
        </p>
      )}
      <div className="flex min-h-5 items-center justify-between text-sm text-slate-400">
        <span role="status" aria-label="Phrase changes">{STATUS_TEXT[edits.status]}</span>
        {song.phrases_edited && (
          <button type="button" onClick={edits.reset} className="underline hover:text-slate-200">
            Reset all phrases
          </button>
        )}
      </div>
    </div>
  );
}

function EdgeStrip({ song, index, edits, trackSwitch }: Props & { index: number }) {
  const length = songLength(song);
  const saved = song.phrases[index]!;
  const strip = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{ edge: Edge; time: number; grab: number } | null>(null);
  const [view, setView] = useState<Span>(() => editWindow(saved, length));

  // Follow the phrase when it nears the side of the strip, but never mid-drag.
  useEffect(() => {
    setView((v) => (hasRoom(v, saved, length) ? v : editWindow(saved, length)));
  }, [saved, length]);

  const phrases = drag ? moveEdge(song.phrases, index, drag.edge, drag.time, length) : song.phrases;
  const phrase = phrases[index]!;
  const zoom = view.end - view.start;
  const percent = (t: number) => ((t - view.start) / zoom) * 100;

  const timeAt = (clientX: number): number | null => {
    const box = strip.current?.getBoundingClientRect();
    return box && box.width > 0 ? view.start + ((clientX - box.left) / box.width) * zoom : null;
  };

  const onPointerDown = (edge: Edge) => (event: PointerEvent<HTMLElement>) => {
    const at = timeAt(event.clientX);
    if (event.button !== 0 || at == null) return;
    event.currentTarget.setPointerCapture?.(event.pointerId);
    // remember where in the handle it was grabbed, so the edge doesn't jump
    setDrag({ edge, time: saved[edge], grab: at - saved[edge] });
  };

  const onPointerMove = (event: PointerEvent<HTMLElement>) => {
    const at = timeAt(event.clientX);
    if (drag && at != null) setDrag({ ...drag, time: at - drag.grab });
  };

  const onPointerUp = (event: PointerEvent<HTMLElement>) => {
    if (!drag) return;
    setDrag(null);
    // read the release point itself: the last move may not have rendered yet
    const at = timeAt(event.clientX);
    const time = at == null ? drag.time : at - drag.grab;
    if (Math.abs(time - saved[drag.edge]) < 0.005) return; // a click, not a drag
    const moved = moveEdge(song.phrases, index, drag.edge, time, length);
    if (moved[index]![drag.edge] !== saved[drag.edge]) edits.change(moved);
  };

  const onKeyDown = (edge: Edge) => (event: KeyboardEvent<HTMLElement>) => {
    const direction = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
    if (!direction || drag) return;
    event.preventDefault();
    const step = event.shiftKey ? BIG_STEP : STEP;
    const moved = moveEdge(song.phrases, index, edge, saved[edge] + direction * step, length);
    if (moved[index]![edge] !== saved[edge]) edits.change(moved);
  };

  return (
    <div role="group" aria-label={`Adjust phrase ${index + 1}`} className="space-y-2 rounded-lg border border-slate-800 p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="font-medium">Adjust phrase {index + 1}</span>
        <span className="text-sm tabular-nums text-slate-400" data-testid="phrase-edit-times">
          {formatPreciseTime(phrase.start)} to {formatPreciseTime(phrase.end)} · {formatDuration(phrase.end - phrase.start)}
        </span>
      </div>

      <div ref={strip} className="relative h-14 rounded-lg bg-slate-950" data-testid="phrase-strip">
        <div className="absolute inset-0 overflow-hidden rounded-lg" aria-hidden="true">
          {phrases.map((p, i) =>
            p.end > view.start && p.start < view.end ? (
              <span
                key={p.index}
                className={`absolute inset-y-2 flex items-center justify-center overflow-hidden rounded text-xs ${
                  i === index ? "bg-violet-600" : "bg-slate-800 text-slate-400"
                }`}
                style={{ left: `${percent(p.start)}%`, width: `${percent(p.end) - percent(p.start)}%` }}
              >
                {i + 1}
              </span>
            ) : null,
          )}
        </div>
        {EDGES.map((edge) => {
          const [min, max] = edgeLimits(song.phrases, index, edge, length);
          return (
            <span
              key={edge}
              role="slider"
              tabIndex={0}
              aria-label={`Phrase ${index + 1} ${edge}`}
              aria-valuemin={min}
              aria-valuemax={max}
              aria-valuenow={phrase[edge]}
              aria-valuetext={formatPreciseTime(phrase[edge])}
              onPointerDown={onPointerDown(edge)}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={() => setDrag(null)}
              onKeyDown={onKeyDown(edge)}
              className={`group absolute inset-y-0 flex w-6 cursor-ew-resize touch-none focus:outline-none ${
                edge === "start" ? "-translate-x-full justify-end" : "justify-start"
              }`}
              style={{ left: `${percent(phrase[edge])}%` }}
            >
              <span className="h-full w-1.5 rounded bg-violet-300 group-hover:bg-white group-focus-visible:bg-white group-focus-visible:ring-2 group-focus-visible:ring-violet-400" />
            </span>
          );
        })}
      </div>

      <div className="flex justify-between text-xs tabular-nums text-slate-500" aria-hidden="true">
        <span>{formatPreciseTime(view.start)}</span>
        <span>{formatPreciseTime(view.end)}</span>
      </div>
      {trackSwitch}
      <p className="text-sm text-slate-400">
        Drag an edge to change when your line starts or ends. With the keyboard, use the arrow keys (hold Shift for bigger steps).
      </p>
    </div>
  );
}
