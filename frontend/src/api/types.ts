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

export interface Song {
  song_id: string;
  status: JobStatus;
  stage: StageName | null;
  progress: number;
  title: string | null;
  duration: number | null;
  phrase_count: number | null;
  phrases: Phrase[];
  queue_position?: number | null;
  error: string | null;
}

export interface Health {
  gpu: boolean;
  models_loaded: boolean;
  queue_length: number;
}

export function isFinished(status: JobStatus): boolean {
  return status === "done" || status === "failed";
}
