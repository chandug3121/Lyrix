import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import type { Phrase, Song } from "../api/types";
import type { PhraseEdits } from "../hooks/usePhraseEdits";
import { formatDuration, formatTime, plural } from "../lib/format";
import { songLength } from "../lib/phrases";
import { PhraseEditor } from "./PhraseEditor";
import { TrackSwitch, type Track } from "./TrackSwitch";

interface Props {
  song: Song;
  /** URL of the instrumental MP3, so a phrase can be played without the singer. */
  instrumentalSrc: string;
  /** URL of the MP3 with only the original singer. */
  vocalsSrc: string;
  onStartOver: () => void;
  /** Lets a parent (the lyrics editor) read the player's current time. */
  audioRef?: RefObject<HTMLAudioElement | null>;
  /** Turns on the phrase editor. */
  edits?: PhraseEdits;
}

export function PhraseView({ song, instrumentalSrc, vocalsSrc, onStartOver, audioRef, edits }: Props) {
  const ownAudio = useRef<HTMLAudioElement>(null);
  const audio = audioRef ?? ownAudio;
  const [selected, setSelected] = useState<number | null>(null);
  const [track, setTrack] = useState<Track>("music");
  const [failed, setFailed] = useState(false);
  // what to carry over to the other track once its src is in place
  const handover = useRef<{ time: number; playing: boolean } | null>(null);
  // a seek made before the file has loaded, which some browsers forget
  const pendingSeek = useRef<number | null>(null);
  const length = songLength(song);
  const count = song.phrases.length;

  const seek = (el: HTMLAudioElement, time: number) => {
    pendingSeek.current = el.readyState === 0 ? time : null;
    el.currentTime = time;
  };

  const play = (el: HTMLAudioElement) => {
    el.play()?.catch(() => {
      // autoplay blocked or file not ready: the user can press play
    });
  };

  const playFrom = (phrase: Phrase) => {
    setSelected(phrase.index);
    const el = audio.current;
    if (!el) return;
    if (el.error) el.load(); // a failed file is only fetched again when asked
    seek(el, phrase.start);
    play(el);
  };

  const switchTrack = (next: Track) => {
    const el = audio.current;
    if (el) handover.current = { time: pendingSeek.current ?? el.currentTime, playing: !el.paused };
    setFailed(false);
    setTrack(next);
  };

  // Changing src rewinds and stops the player: carry on from the same moment.
  useLayoutEffect(() => {
    const el = audio.current;
    const from = handover.current;
    handover.current = null;
    if (!el || !from) return;
    seek(el, from.time);
    if (from.playing) play(el);
  }, [track, audio]);

  const onLoadedMetadata = () => {
    setFailed(false);
    const el = audio.current;
    const time = pendingSeek.current;
    pendingSeek.current = null;
    if (el && time != null && Math.abs(el.currentTime - time) > 0.5) el.currentTime = time;
  };

  return (
    <section aria-labelledby="phrases-heading" className="space-y-6">
      <div className="space-y-1">
        <p className="text-sm font-medium uppercase tracking-wide text-emerald-400">Song ready</p>
        <h2 id="phrases-heading" className="text-2xl font-semibold">{song.title ?? "Your song"}</h2>
        <p className="text-slate-400">
          {song.duration != null && <>{formatTime(song.duration)} · </>}
          {count > 0 ? `This song has ${plural(count, "phrase")}.` : "We couldn't find separate sung phrases."}
        </p>
      </div>

      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-sm text-slate-400">
            {track === "music" ? "The music without the singer" : "The original singer without the music"}
          </span>
          <TrackSwitch label="What to play" track={track} onChange={switchTrack} />
        </div>
        <audio
          ref={audio}
          controls
          preload="none"
          src={track === "music" ? instrumentalSrc : vocalsSrc}
          onLoadedMetadata={onLoadedMetadata}
          onError={() => setFailed(true)}
          className="w-full"
          aria-label={track === "music" ? "Music without vocals" : "Singer without music"}
        >
          Your browser can't play audio here.
        </audio>
        {failed && (
          <p role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">
            We couldn't play {track === "music" ? "the music" : "the singer's voice"}. The song's files may have expired.
          </p>
        )}
      </div>

      {count > 0 ? (
        <>
          <div className="relative h-10 rounded-lg bg-slate-900" aria-hidden="true" data-testid="phrase-timeline">
            {song.phrases.map((p) => (
              <span
                key={p.index}
                className={`absolute top-1 bottom-1 rounded ${selected === p.index ? "bg-violet-400" : "bg-violet-700"}`}
                style={{ left: `${(p.start / length) * 100}%`, width: `${Math.max(((p.end - p.start) / length) * 100, 0.4)}%` }}
              />
            ))}
          </div>

          <p className="text-sm text-slate-400">
            Each phrase is one line the singer sings. Write one new lyric line for each phrase below.
            Click a phrase to play it{edits ? " and to adjust where it starts and ends" : ""}. Choose Singer to hear the original words.
          </p>

          {edits && (
            <PhraseEditor
              song={song}
              index={selected}
              edits={edits}
              trackSwitch={<TrackSwitch label="What to play while adjusting" track={track} onChange={switchTrack} />}
            />
          )}

          <ol className="grid gap-2 sm:grid-cols-2" aria-label="Sung phrases">
            {song.phrases.map((p) => (
              <li key={p.index}>
                <button
                  type="button"
                  onClick={() => playFrom(p)}
                  aria-pressed={selected === p.index}
                  className={`flex w-full items-center justify-between rounded-lg border px-4 py-2 text-left transition ${
                    selected === p.index ? "border-violet-400 bg-violet-950/50" : "border-slate-800 hover:border-slate-600"
                  }`}
                >
                  <span className="font-medium">Phrase {p.index + 1}</span>
                  <span className="text-sm tabular-nums text-slate-400">
                    {formatTime(p.start)} to {formatTime(p.end)} · {formatDuration(p.end - p.start)}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </>
      ) : (
        <p className="rounded-lg bg-slate-900 px-4 py-3 text-slate-300">
          You can still write lyrics: add a time like [01:12] at the start of each line to place it.
        </p>
      )}

      <button type="button" onClick={onStartOver} className="text-sm text-slate-400 underline hover:text-slate-200">
        Use a different song
      </button>
    </section>
  );
}
