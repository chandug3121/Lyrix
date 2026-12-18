import { createSong, instrumentalUrl, type SongSource } from "./api/client";
import { PhraseView } from "./components/PhraseView";
import { PreparationProgress } from "./components/PreparationProgress";
import { SongInput } from "./components/SongInput";
import { useSong } from "./hooks/useSong";
import { useSongIdParam } from "./hooks/useSongIdParam";

export default function App() {
  const [songId, setSongId] = useSongIdParam();
  const { song, error, stopped } = useSong(songId);

  const submit = async (source: SongSource) => {
    const created = await createSong(source);
    setSongId(created.song_id);
  };
  const startOver = () => setSongId(null);

  let body;
  if (!songId) {
    body = <SongInput onSubmit={submit} />;
  } else if (song?.status === "done") {
    body = <PhraseView song={song} instrumentalSrc={instrumentalUrl(song.song_id)} onStartOver={startOver} />;
  } else if (stopped && !song) {
    // the server doesn't know this song (expired link, typo in the URL)
    body = (
      <div className="space-y-4">
        <p role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">{error}</p>
        <button type="button" onClick={startOver} className="rounded-xl bg-violet-600 px-4 py-2 font-semibold">
          Add a song
        </button>
      </div>
    );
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
        LyriX makes AI parodies for personal fun. Label them as AI parodies and get permission before sharing.
      </footer>
    </div>
  );
}
