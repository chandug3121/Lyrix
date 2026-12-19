import type { JobStatus, StageName } from "../api/types";

export type StepState = "done" | "active" | "pending";

/** Steps before the job's current stage are done, the current one is active. */
export function stageStates<S extends StageName>(
  stages: readonly S[],
  job: { status: JobStatus; stage: StageName | null } | null,
): StepState[] {
  if (!job || job.status === "queued") return stages.map(() => "pending");
  if (job.status === "done") return stages.map(() => "done");
  const current = stages.indexOf(job.stage as S);
  const active = current < 0 ? 0 : current;
  return stages.map((_, i) => (i < active ? "done" : i === active ? "active" : "pending"));
}

const MARK: Record<StepState, string> = { done: "✓", active: "•", pending: "" };

interface Props<S extends string> {
  stages: readonly S[];
  labels: Record<S, string>;
  states: StepState[];
  label: string;
}

/** A vertical list of pipeline steps with a done / in progress / pending mark. */
export function StageSteps<S extends string>({ stages, labels, states, label }: Props<S>) {
  return (
    <ol className="space-y-3" aria-label={label}>
      {stages.map((stage, i) => {
        const state = states[i] ?? "pending";
        return (
          <li key={stage} data-state={state} className="flex items-center gap-3">
            <span
              aria-hidden="true"
              className={`flex h-6 w-6 items-center justify-center rounded-full text-xs ${
                state === "done" ? "bg-emerald-600" : state === "active" ? "animate-pulse bg-violet-600" : "bg-slate-800"
              }`}
            >
              {MARK[state]}
            </span>
            <span className={state === "pending" ? "text-slate-500" : ""}>
              {labels[stage]}
              <span className="sr-only"> ({state === "active" ? "in progress" : state})</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}

export function ProgressBar({ value, label }: { value: number; label: string }) {
  const pct = Math.round(Math.min(100, Math.max(0, value)));
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      className="h-3 overflow-hidden rounded-full bg-slate-800"
    >
      <div className="h-full rounded-full bg-violet-500 transition-[width] duration-500" style={{ width: `${pct}%` }} />
    </div>
  );
}
