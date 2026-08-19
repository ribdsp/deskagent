import { describe, expect, it, vi } from "vitest";
import {
  createWindowProbe,
  type ProbeChannel,
  type ProbeHandlers,
} from "../../src/desktop/window_probe";

/**
 * A probe that answers whatever the test tells it to, and can also be told to die, go
 * quiet, or answer late -- which is the whole point: every one of those is a thing a real
 * PowerShell does, and none of them may reach a turn as an exception.
 */
function fakeProbe(reply: (id: string) => string | null = defaultReply) {
  const written: string[] = [];
  let live: ProbeHandlers | null = null;
  let spawns = 0;
  let kills = 0;
  let failNextWrite: string | null = null;

  const spawn = (handlers: ProbeHandlers): ProbeChannel => {
    spawns += 1;
    live = handlers;
    return {
      write(line: string) {
        written.push(line);
        if (failNextWrite !== null) {
          const message = failNextWrite;
          failNextWrite = null;
          throw new Error(message);
        }
        const answer = reply(line.trim());
        // Split, so a test can put a stray line in front of a real answer the way
        // PowerShell does when it writes a warning to stdout.
        if (answer !== null) for (const one of answer.split("\n")) handlers.onLine(one);
      },
      kill() {
        kills += 1;
        live = null;
      },
    };
  };

  return {
    spawn,
    written,
    get spawns() {
      return spawns;
    },
    get kills() {
      return kills;
    },
    breakNextWrite(message: string) {
      failNextWrite = message;
    },
    say(line: string) {
      live?.onLine(line);
    },
    die(reason: string) {
      const handlers = live;
      live = null;
      handlers?.onEnd(reason);
    },
  };
}

function answerFor(id: string, overrides: Record<string, unknown> = {}): string {
  return JSON.stringify({
    id,
    ok: true,
    title: "Mixxx 2.5.4",
    process: "mixxx",
    pid: 11012,
    rect: [0, 0, 1536, 816],
    ...overrides,
  });
}

function defaultReply(id: string): string {
  return answerFor(id);
}

describe("createWindowProbe", () => {
  it("answers with the window in front", async () => {
    const probe = createWindowProbe(fakeProbe().spawn);
    const result = await probe.activeWindow();
    expect(result).toEqual({
      ok: true,
      window: {
        title: "Mixxx 2.5.4",
        process: "mixxx",
        pid: 11012,
        bounds: { x: 0, y: 0, width: 1536, height: 816 },
        isMinimised: false,
      },
    });
    probe.dispose();
  });

  it("starts one process and keeps it for later questions", async () => {
    const fake = fakeProbe();
    const probe = createWindowProbe(fake.spawn);
    await probe.activeWindow();
    await probe.activeWindow();
    await probe.activeWindow();
    expect(fake.spawns).toBe(1);
    expect(fake.written).toHaveLength(3);
    probe.dispose();
  });

  it("gives every question its own id", async () => {
    const fake = fakeProbe();
    const probe = createWindowProbe(fake.spawn);
    await probe.activeWindow();
    await probe.activeWindow();
    expect(new Set(fake.written).size).toBe(2);
    probe.dispose();
  });

  it("passes a refusal through as a reason rather than an error", async () => {
    const fake = fakeProbe((id) => JSON.stringify({ id, ok: false, error: "no foreground window" }));
    const probe = createWindowProbe(fake.spawn);
    expect(await probe.activeWindow()).toEqual({ ok: false, reason: "no foreground window" });
    probe.dispose();
  });

  it("keeps waiting through output it cannot parse", async () => {
    // A warning first, then the real answer -- one stray line must not lose the answer.
    const fake = fakeProbe((id) => `WARNING: noise\n${answerFor(id)}`);
    const probe = createWindowProbe(fake.spawn);
    expect(await probe.activeWindow()).toMatchObject({ ok: true });
    probe.dispose();
  });

  it("fails the question when the probe cannot be started at all", async () => {
    const probe = createWindowProbe(() => {
      throw new Error("ENOENT");
    });
    const result = await probe.activeWindow();
    expect(result.ok).toBe(false);
    expect(result.ok === false && result.reason).toContain("ENOENT");
  });

  it("fails the question when the probe dies mid-flight, and starts a new one next time", async () => {
    const fake = fakeProbe(() => null);
    // A short deadline: the second question here is never answered either, and this test
    // is about the corpse being replaced, not about how long the wait is.
    const probe = createWindowProbe(fake.spawn, 20);

    const inFlight = probe.activeWindow();
    fake.die("exited with 1");
    const result = await inFlight;
    expect(result.ok).toBe(false);
    expect(result.ok === false && result.reason).toContain("exited with 1");

    // The next question must not be answered by the corpse.
    const after = await probe.activeWindow();
    expect(after.ok).toBe(false);
    expect(fake.spawns).toBe(2);
    probe.dispose();
  });

  it("fails the question when the write itself throws", async () => {
    const fake = fakeProbe();
    const probe = createWindowProbe(fake.spawn);
    fake.breakNextWrite("EPIPE");
    const result = await probe.activeWindow();
    expect(result.ok).toBe(false);
    expect(result.ok === false && result.reason).toContain("EPIPE");
    probe.dispose();
  });

  it("gives up after the timeout and drops the process", async () => {
    vi.useFakeTimers();
    try {
      const fake = fakeProbe(() => null);
      const probe = createWindowProbe(fake.spawn, 2_000);

      const inFlight = probe.activeWindow();
      await vi.advanceTimersByTimeAsync(2_000);

      const result = await inFlight;
      expect(result.ok).toBe(false);
      expect(result.ok === false && result.reason).toContain("2000ms");
      // Wedged rather than slow is indistinguishable from here, so it is not kept.
      expect(fake.kills).toBe(1);
      probe.dispose();
    } finally {
      vi.useRealTimers();
    }
  });

  it("ignores an answer that arrives after its question gave up", async () => {
    vi.useFakeTimers();
    try {
      const fake = fakeProbe(() => null);
      const probe = createWindowProbe(fake.spawn, 2_000);

      const abandoned = probe.activeWindow();
      await vi.advanceTimersByTimeAsync(2_000);
      expect((await abandoned).ok).toBe(false);

      // The dropped probe's late answer, arriving while a new question is outstanding.
      const asked = probe.activeWindow();
      fake.say(answerFor("p1", { title: "Stale" }));
      await vi.advanceTimersByTimeAsync(2_000);

      const result = await asked;
      expect(result.ok).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("answers two questions asked at once, each with its own answer", async () => {
    const fake = fakeProbe();
    const probe = createWindowProbe(fake.spawn);
    const [first, second] = await Promise.all([probe.activeWindow(), probe.activeWindow()]);
    expect(first).toMatchObject({ ok: true });
    expect(second).toMatchObject({ ok: true });
    probe.dispose();
  });

  it("asks the probe to leave before killing it", () => {
    const fake = fakeProbe();
    const probe = createWindowProbe(fake.spawn);
    void probe.activeWindow();
    probe.dispose();
    expect(fake.written.at(-1)).toBe("quit\n");
    expect(fake.kills).toBe(1);
  });

  it("fails whatever was in flight when it is closed", async () => {
    const fake = fakeProbe(() => null);
    const probe = createWindowProbe(fake.spawn);
    const inFlight = probe.activeWindow();
    probe.dispose();
    expect((await inFlight).ok).toBe(false);
  });

  it("refuses questions once closed instead of starting a process for them", async () => {
    const fake = fakeProbe();
    const probe = createWindowProbe(fake.spawn);
    probe.dispose();
    const result = await probe.activeWindow();
    expect(result.ok).toBe(false);
    expect(fake.spawns).toBe(0);
  });
});
