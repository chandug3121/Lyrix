import { useEffect, useState } from "react";
import { getSite, userMessage } from "../api/client";
import type { SiteInfo } from "../api/types";

interface Props {
  /** The parody that was open when the page was, to fill in the email. */
  parodyLink: string | null;
  onClose: () => void;
}

export function takedownMailto(email: string, parodyLink: string | null): string {
  const body = [
    `Link to the parody or where you found it: ${parodyLink ?? ""}`,
    "Song and singer: ",
    "Your name, and how you're connected to the song: ",
    "What you'd like removed: ",
  ].join("\r\n\r\n");
  const params = `subject=${encodeURIComponent("LyriX takedown request")}&body=${encodeURIComponent(body)}`;
  return `mailto:${encodeURIComponent(email).replace("%40", "@")}?${params}`;
}

/** For singers, songwriters and labels who want a parody removed. */
export function TakedownPage({ parodyLink, onClose }: Props) {
  const [site, setSite] = useState<SiteInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getSite(controller.signal).then(setSite, (err: unknown) => {
      if (!controller.signal.aborted) setError(userMessage(err));
    });
    return () => controller.abort();
  }, []);

  return (
    <section aria-labelledby="takedown-heading" className="space-y-6">
      <div className="space-y-2">
        <h2 id="takedown-heading" className="text-2xl font-semibold">Ask for a takedown</h2>
        <p className="text-slate-300">
          LyriX makes AI parodies: new words sung by an AI copy of the singer's voice. If your song or voice was used
          and you want it removed, write to us.
        </p>
      </div>

      <div>
        <h3 className="font-semibold">What to include</h3>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-slate-300">
          <li>A link to the parody, or where you found it</li>
          <li>The song and the singer</li>
          <li>Your name, and how you're connected to the song</li>
        </ul>
      </div>

      {error && <p role="alert" className="rounded-lg bg-rose-950/60 px-4 py-3 text-rose-200">{error}</p>}
      {!site && !error && <p role="status" className="text-slate-400">Loading the contact address...</p>}
      {site && (site.contact_email ? (
        <div className="space-y-2">
          <a
            href={takedownMailto(site.contact_email, parodyLink)}
            className="block w-full rounded-xl bg-violet-600 px-4 py-3 text-center font-semibold hover:bg-violet-500"
          >
            Email a takedown request
          </a>
          <p className="text-center text-sm text-slate-400">
            or write to <span className="select-all text-slate-200">{site.contact_email}</span>
          </p>
        </div>
      ) : (
        <p className="rounded-lg bg-slate-900 px-4 py-3 text-slate-300">
          This LyriX server has no contact address yet. Please ask the person who shared the parody or the site with you.
        </p>
      ))}
      {site && (
        <p className="text-sm text-slate-400">
          LyriX deletes songs and parodies about {site.retention_hours} {site.retention_hours === 1 ? "hour" : "hours"}{" "}
          after they're made. Copies that someone downloaded and posted elsewhere have to be removed by that site.
        </p>
      )}

      <button type="button" onClick={onClose} className="text-sm text-slate-300 underline hover:text-white">
        Back to LyriX
      </button>
    </section>
  );
}
