import {
  type ActiveWindow,
  QUIT_LINE,
  parseProbeLine,
  requestLine,
  toActiveWindow,
} from "./probe_protocol";

/**
 * Keeping one probe alive, and never letting its problems become the app's.
 *
 * Every way this can go wrong is someone else's process misbehaving: PowerShell missing,
 * killed, wedged, or answering something unparseable. None of it should reach a turn as an
 * exception, so every path here resolves to a result the caller can put in front of the
 * model or the user.
 *
 * The spawner is injected, which is what makes timeouts, deaths and late answers testable
 * without starting a real PowerShell.
 */

/**
 * Cold start measured 370-690ms on this machine and an answer 44ms, so the first request
 * has to tolerate the best part of a second. Later ones inherit the same budget rather
 * than a tighter one: it costs nothing when the probe is healthy, and the alternative is
 * two constants that both have to be right.
 */
export const PROBE_TIMEOUT_MS = 2_000;

export interface ProbeChannel {
  write(line: string): void;
  kill(): void;
}

export interface ProbeHandlers {
  /** One call per line of the probe's stdout. */
  readonly onLine: (line: string) => void;
  /** Called once when the process is gone, for any reason. */
  readonly onEnd: (reason: string) => void;
}

export type ProbeSpawn = (handlers: ProbeHandlers) => ProbeChannel;

export interface ProbeSuccess {
  readonly ok: true;
  readonly window: ActiveWindow;
}

export interface ProbeFailure {
  readonly ok: false;
  /** Plain enough to show in the panel and to hand back to the model as a tool result. */
  readonly reason: string;
}

export type ProbeResult = ProbeSuccess | ProbeFailure;

export interface WindowProbe {
  /** Never rejects. */
  activeWindow(): Promise<ProbeResult>;
  dispose(): void;
}

interface Pending {
  readonly settle: (result: ProbeResult) => void;
  readonly timer: ReturnType<typeof setTimeout>;
}

export function createWindowProbe(
  spawn: ProbeSpawn,
  timeoutMs: number = PROBE_TIMEOUT_MS,
): WindowProbe {
  const pending = new Map<string, Pending>();
  let channel: ProbeChannel | null = null;
  let disposed = false;
  let sequence = 0;

  const failAll = (reason: string) => {
    // Copied out first: settling can start another request, and a Map being iterated is
    // not the place to discover that.
    const waiting = [...pending.values()];
    pending.clear();
    for (const one of waiting) {
      clearTimeout(one.timer);
      one.settle({ ok: false, reason });
    }
  };

  const handleLine = (line: string) => {
    const parsed = parseProbeLine(line);
    // Unparseable output, or an answer to a request that already gave up: both are
    // nothing to do, and neither is worth disturbing a working probe over.
    if (parsed === null) return;
    const waiting = pending.get(parsed.id);
    if (waiting === undefined) return;

    pending.delete(parsed.id);
    clearTimeout(waiting.timer);
    waiting.settle(
      parsed.ok
        ? { ok: true, window: toActiveWindow(parsed) }
        : { ok: false, reason: parsed.error },
    );
  };

  const handleEnd = (reason: string) => {
    channel = null;
    failAll(`the window probe stopped (${reason})`);
  };

  const ensureChannel = (): ProbeChannel | ProbeFailure => {
    if (channel !== null) return channel;
    try {
      channel = spawn({ onLine: handleLine, onEnd: handleEnd });
      return channel;
    } catch (error: unknown) {
      const detail = error instanceof Error ? error.message : "unknown error";
      return { ok: false, reason: `the window probe could not be started (${detail})` };
    }
  };

  const discardChannel = () => {
    const going = channel;
    channel = null;
    if (going === null) return;
    try {
      going.kill();
    } catch {
      // Already dead, which is the state being asked for.
    }
  };

  return {
    activeWindow() {
      if (disposed) {
        return Promise.resolve<ProbeResult>({ ok: false, reason: "the window probe is closed" });
      }

      const started = ensureChannel();
      if ("ok" in started) return Promise.resolve(started);

      sequence += 1;
      const id = `p${sequence}`;

      return new Promise<ProbeResult>((resolve) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          // A probe that missed its deadline may be wedged rather than slow, and there is
          // no way to tell from here. Dropping it costs one cold start on the next
          // question; keeping it risks every question after this one timing out too.
          discardChannel();
          resolve({
            ok: false,
            reason: `the window probe did not answer within ${timeoutMs}ms`,
          });
        }, timeoutMs);

        // Registered before the write, because a probe can answer inside it.
        pending.set(id, { settle: resolve, timer });

        try {
          started.write(requestLine(id));
        } catch (error: unknown) {
          const waiting = pending.get(id);
          if (waiting === undefined) return;
          pending.delete(id);
          clearTimeout(waiting.timer);
          discardChannel();
          const detail = error instanceof Error ? error.message : "unknown error";
          waiting.settle({ ok: false, reason: `the window probe could not be asked (${detail})` });
        }
      });
    },

    dispose() {
      disposed = true;
      const going = channel;
      failAll("the window probe is closed");
      if (going === null) return;
      try {
        // Asked to leave before being killed, so it can close its own handles.
        going.write(`${QUIT_LINE}\n`);
      } catch {
        // Nothing to say to a process that is already gone.
      }
      discardChannel();
    },
  };
}
