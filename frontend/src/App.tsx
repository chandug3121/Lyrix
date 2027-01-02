import { useRef, type ReactNode } from "react";
import { createParody, createSong, instrumentalUrl, vocalsUrl, type SongSource } from "./api/client";
import type { ParodyRequest, Song } from "./api/types";
import { LyricsEditor } from "./components/LyricsEditor";
import { ParodyResult } from "./components/ParodyResult";
import { PhraseView } from "./components/PhraseView";
import { PreparationProgress } from "./components/PreparationProgress";
import { RenderProgress } from "./components/RenderProgress";
import { SongInput } from "./components/SongInput";
import { TakedownPage } from "./components/TakedownPage";
import { useLinePlan } from "./hooks/useLinePlan";
import { useLyricsDraft } from "./hooks/useLyricsDraft";
import { usePhraseEdits, type PhraseEdits } from "./hooks/usePhraseEdits";
import { useParody } from "./hooks/useParody";
import { TAKEDOWN_PAGE, useRoute } from "./hooks/useRoute";
import { useSong } from "./hooks/useSong";

function NotFound({ message, action, onAction }: { message: string | null; action: string; onAction: () => void }) {
  return (
    <div className="space-y-4">
      <p role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">{message}</p>
      <button type="button" onClick={onAction} className="rounded-xl bg-violet-600 px-4 py-2 font-semibold">
        {action}
      </button>
    </div>
  );
}

/** A prepared song: its phrases and music player, with the lyrics editor below. */
function SongWorkspace({ song, edits, onStartOver, onParody }: {
  song: Song;
  edits: PhraseEdits;
  onStartOver: () => void;
  onParody: (parodyId: string) => void;
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [draft, setDraft] = useLyricsDraft(song.song_id);
  // the server plans with its own copy of the phrases, so wait until edits are saved
  const serverPlan = useLinePlan(song, draft.lyrics, edits.status === "idle" || edits.status === "saved");

  const submit = async (request: ParodyRequest) => {
    await edits.flush(); // the render reads the phrases from the server
    const created = await createParody(song.song_id, request);
    onParody(created.parody_id);
  };

  return (
    <div className="space-y-8">
      <PhraseView
        song={song}
        instrumentalSrc={instrumentalUrl(song.song_id)}
        vocalsSrc={vocalsUrl(song.song_id)}
        onStartOver={onStartOver}
        audioRef={audio}
        edits={edits}
      />
      <LyricsEditor
        song={song}
        draft={draft}
        onChange={setDraft}
        onSubmit={submit}
        currentTime={() => audio.current?.currentTime ?? null}
        serverPlan={serverPlan}
      />
    </div>
  );
}

function ParodyScreen({ parodyId, song, onEditLyrics, onStartOver }: {
  parodyId: string;
  song: Song | null;
  onEditLyrics: () => void;
  onStartOver: () => void;
}) {
  const { parody, error, stopped } = useParody(parodyId);
  if (parody?.status === "done") {
    return <ParodyResult parody={parody} title={song?.title ?? null} onEditLyrics={onEditLyrics} onStartOver={onStartOver} />;
  }
  if (stopped && !parody) return <NotFound message={error} action="Back to my lyrics" onAction={onEditLyrics} />;
  return <RenderProgress parody={parody} warning={stopped ? null : error} onEditLyrics={onEditLyrics} />;
}

/** The address of a parody's page, as it would be shared. */
function pageLink(songId: string, parodyId: string): string {
  return `${window.location.origin}/?${new URLSearchParams({ song: songId, parody: parodyId })}`;
}

export default function App() {
  const { songId, parodyId, takedown, openSong, openParody, openTakedown, closeTakedown } = useRoute();
  const { song: loadedSong, error, stopped } = useSong(songId);
  // kept here, not in SongWorkspace, so edits survive a visit to the parody screen
  const edits = usePhraseEdits(loadedSong);
  const song = edits.song;

  const submit = async (source: SongSource) => {
    const created = await createSong(source);
    openSong(created.song_id);
  };
  const startOver = () => openSong(null);
  const editLyrics = () => openParody(null);

  let body: ReactNode;
  if (takedown) {
    body = <TakedownPage parodyLink={parodyId && songId ? pageLink(songId, parodyId) : null} onClose={closeTakedown} />;
  } else if (!songId) {
    body = <SongInput onSubmit={submit} />;
  } else if (parodyId) {
    body = <ParodyScreen parodyId={parodyId} song={song} onEditLyrics={editLyrics} onStartOver={startOver} />;
  } else if (song?.status === "done") {
    body = <SongWorkspace song={song} edits={edits} onStartOver={startOver} onParody={openParody} />;
  } else if (stopped && !song) {
    // the server doesn't know this song (expired link, typo in the URL)
    body = <NotFound message={error} action="Add a song" onAction={startOver} />;
  } else {
    body = <PreparationProgress song={song} warning={stopped ? null : error} onStartOver={startOver} />;
  }

  return (
    <div className="mx-auto flex min-h-screen max-w-2xl flex-col px-5 py-10">
      <header className="mb-10 space-y-2">
        <h1 className="text-4xl font-bold tracking-tight">
          Lyri<span className="text-violet-400">X</span>
        </h1>
        <p className="text-slate-400">New Telugu lyrics, sung in the original singer's voice.</p>
      </header>
      <main className="rounded-3xl bg-slate-900/60 p-6 shadow-xl ring-1 ring-slate-800 sm:p-8">{body}</main>
      <footer className="mt-auto pt-8 text-center text-xs text-slate-500">
        LyriX makes AI parodies for personal fun. Label them as AI parodies and get permission before sharing.{" "}
        <a
          href={`?page=${TAKEDOWN_PAGE}`}
          onClick={(event) => {
            if (event.metaKey || event.ctrlKey || event.shiftKey) return; // open in a new tab as usual
            event.preventDefault();
            openTakedown();
          }}
          className="underline hover:text-slate-300"
        >
          Ask for a takedown
        </a>
      </footer>
    </div>
  );
}
