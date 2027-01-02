import { useId } from "react";

export type Track = "music" | "singer";

const TRACKS: readonly { value: Track; label: string }[] = [
  { value: "music", label: "Music" },
  { value: "singer", label: "Singer" },
];

interface Props {
  /** Names the group for screen readers, since a page can show two switches. */
  label: string;
  track: Track;
  onChange: (track: Track) => void;
}

/** Chooses what the song player plays: the music alone or the original singer alone. */
export function TrackSwitch({ label, track, onChange }: Props) {
  const name = useId();
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg bg-slate-950 p-1 text-sm ring-1 ring-slate-800">
      {TRACKS.map(({ value, label: text }) => (
        <label
          key={value}
          className={`cursor-pointer rounded-md px-3 py-1 font-medium transition has-focus-visible:ring-2 has-focus-visible:ring-violet-300 ${
            track === value ? "bg-violet-600 text-white" : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <input
            type="radio"
            name={name}
            value={value}
            checked={track === value}
            onChange={() => onChange(value)}
            className="sr-only"
          />
          {text}
        </label>
      ))}
    </div>
  );
}
