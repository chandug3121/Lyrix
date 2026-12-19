import { useEffect, useState } from "react";
import { ApiError, userMessage } from "../api/client";

export const POLL_MS = 2000;

export interface PollState<T> {
  data: T | null;
  /** A sentence to show. With `stopped` false it's a temporary hiccup and polling goes on. */
  error: string | null;
  /** True once polling has ended: the job finished, or the server said it doesn't exist. */
  stopped: boolean;
}

function retryable(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 0 || error.status >= 500);
}

/**
 * Calls `fetchOnce(id)` every `intervalMs` until `isDone` says the result is
 * final. Network and 5xx errors are shown but polling continues; any other
 * error (e.g. 404) stops it. Nothing happens while `id` is null.
 */
export function usePolling<T>(
  id: string | null,
  fetchOnce: (id: string, signal: AbortSignal) => Promise<T>,
  isDone: (data: T) => boolean,
  intervalMs: number = POLL_MS,
): PollState<T> {
  const [state, setState] = useState<PollState<T>>({ data: null, error: null, stopped: false });

  useEffect(() => {
    setState({ data: null, error: null, stopped: false });
    if (!id) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    const poll = async () => {
      try {
        const data = await fetchOnce(id, controller.signal);
        if (controller.signal.aborted) return;
        const stopped = isDone(data);
        setState({ data, error: null, stopped });
        if (!stopped) timer = setTimeout(poll, intervalMs);
      } catch (error) {
        if (controller.signal.aborted) return;
        const keepGoing = retryable(error);
        setState((prev) => ({ data: prev.data, error: userMessage(error), stopped: !keepGoing }));
        if (keepGoing) timer = setTimeout(poll, intervalMs);
      }
    };
    void poll();

    return () => {
      controller.abort();
      clearTimeout(timer);
    };
    // fetchOnce and isDone are module-level functions in every caller
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, intervalMs]);

  return state;
}
