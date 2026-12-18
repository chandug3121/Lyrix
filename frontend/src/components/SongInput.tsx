import { useId, useRef, useState, type DragEvent, type FormEvent } from "react";
import { userMessage, type SongSource } from "../api/client";
import { ALLOWED_EXTENSIONS, checkFile, checkYoutubeUrl, MAX_UPLOAD_MB } from "../lib/validate";

type Mode = "upload" | "youtube";

interface Props {
  /** Sends the song to the server. A thrown error is shown under the form. */
  onSubmit: (source: SongSource) => Promise<void>;
}

const tabClass = (active: boolean) =>
  `flex-1 rounded-lg px-4 py-2 text-sm font-medium transition ${
    active ? "bg-violet-600 text-white shadow" : "text-slate-300 hover:bg-slate-800"
  }`;

export function SongInput({ onSubmit }: Props) {
  const [mode, setMode] = useState<Mode>("upload");
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const ids = { file: useId(), url: useId(), error: useId() };

  const switchMode = (next: Mode) => {
    setMode(next);
    setError(null);
  };

  const pickFile = (picked: File | undefined) => {
    if (!picked) return;
    setFile(picked);
    setError(checkFile(picked));
  };

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragging(false);
    pickFile(event.dataTransfer.files[0]);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    let source: SongSource;
    if (mode === "upload") {
      if (!file) return setError("Please choose a song file first.");
      const problem = checkFile(file);
      if (problem) return setError(problem);
      source = { kind: "upload", file };
    } else {
      const problem = checkYoutubeUrl(url);
      if (problem) return setError(problem);
      source = { kind: "youtube", url: url.trim() };
    }
    setError(null);
    setBusy(true);
    try {
      await onSubmit(source);
    } catch (err) {
      setError(userMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} className="space-y-5" aria-describedby={error ? ids.error : undefined} noValidate>
      <div role="tablist" aria-label="How to add the song" className="flex gap-1 rounded-xl bg-slate-900 p-1">
        <button type="button" role="tab" aria-selected={mode === "upload"} className={tabClass(mode === "upload")}
          onClick={() => switchMode("upload")}>
          Upload a file
        </button>
        <button type="button" role="tab" aria-selected={mode === "youtube"} className={tabClass(mode === "youtube")}
          onClick={() => switchMode("youtube")}>
          YouTube link
        </button>
      </div>

      {mode === "upload" ? (
        <label
          htmlFor={ids.file}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed px-6 py-10 text-center transition ${
            dragging ? "border-violet-400 bg-violet-950/40" : "border-slate-700 hover:border-slate-500"
          }`}
        >
          <span className="text-base font-medium">{file ? file.name : "Drop a Telugu song here, or click to choose"}</span>
          <span className="text-sm text-slate-400">MP3, WAV, M4A, FLAC and more · up to {MAX_UPLOAD_MB} MB · up to 5 minutes</span>
          <input
            id={ids.file}
            ref={fileInput}
            type="file"
            aria-label="Song file"
            accept={["audio/*", ...ALLOWED_EXTENSIONS].join(",")}
            className="sr-only"
            onChange={(e) => pickFile(e.target.files?.[0])}
          />
        </label>
      ) : (
        <div className="space-y-2">
          <label htmlFor={ids.url} className="block text-sm font-medium text-slate-300">YouTube link</label>
          <input
            id={ids.url}
            type="url"
            inputMode="url"
            placeholder="https://www.youtube.com/watch?v=..."
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            className="w-full rounded-xl border border-slate-700 bg-slate-900 px-4 py-3 text-base outline-none focus:border-violet-500"
          />
          <p className="text-xs text-slate-500">Only use songs you have the right to use. Songs up to 5 minutes.</p>
        </div>
      )}

      {error && (
        <p id={ids.error} role="alert" className="rounded-lg bg-rose-950/60 px-4 py-2 text-sm text-rose-200">
          {error}
        </p>
      )}

      <button
        type="submit"
        disabled={busy}
        className="w-full rounded-xl bg-violet-600 px-4 py-3 font-semibold text-white transition hover:bg-violet-500 disabled:cursor-wait disabled:opacity-60"
      >
        {busy ? (mode === "upload" ? "Uploading..." : "Sending...") : "Prepare song"}
      </button>
    </form>
  );
}
