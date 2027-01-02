// Mirrors backend/lyrix/api/schemas.py and domain/models.py.

export type JobStatus = "queued" | "running" | "done" | "failed";

export type StageName = "fetch" | "separate" | "analyse" | "align" | "guide" | "convert" | "mix";

export type SongStage = Extract<StageName, "fetch" | "separate" | "analyse">;

export const SONG_STAGES: readonly SongStage[] = ["fetch", "separate", "analyse"];

export interface SongCreated {
  song_id: string;
  status: JobStatus;
  queue_position: number;
}

export interface Phrase {
  index: number;
  start: number;
  end: number;
}

/** Reply to PUT and DELETE /api/songs/{id}/phrases. */
export interface PhrasesResult {
  phrases: Phrase[];
  phrases_edited: boolean;
}

export interface Song {
  song_id: string;
  status: JobStatus;
  stage: StageName | null;
  progress: number;
  title: string | null;
  duration: number | null;
  phrase_count: number | null;
  phrases: Phrase[];
  /** True when the user has moved phrase boundaries. */
  phrases_edited: boolean;
  queue_position?: number | null;
  error: string | null;
}

/** Reply to GET /api/site. */
export interface SiteInfo {
  /** Where takedown requests go; null when the server has none set. */
  contact_email: string | null;
  retention_hours: number;
}

export interface Health {
  gpu: boolean;
  models_loaded: boolean;
  queue_length: number;
}

export function isFinished(status: JobStatus): boolean {
  return status === "done" || status === "failed";
}

export type ParodyStage = Extract<StageName, "align" | "guide" | "convert" | "mix">;

export const PARODY_STAGES: readonly ParodyStage[] = ["align", "guide", "convert", "mix"];

/** Body of POST /api/songs/{id}/parodies. */
export interface ParodyRequest {
  lyrics: string;
  /** Semitones, -12 to 12. */
  pitch_shift: number;
  /** Loudness of the new vocals against the music, -12 to 12 dB. */
  vocal_gain_db: number;
}

/** One lyric line in the reply to POST /api/songs/{id}/plan. */
export interface PlannedLine {
  text: string;
  start: number;
  end: number;
  stamped: boolean;
}

export interface ParodyCreated {
  parody_id: string;
  status: JobStatus;
  queue_position: number;
}

export interface Parody {
  parody_id: string;
  song_id: string;
  status: JobStatus;
  stage: StageName | null;
  progress: number;
  queue_position?: number | null;
  eta_seconds: number | null;
  timings: Record<string, number>;
  error: string | null;
  download_url: string | null;
}
