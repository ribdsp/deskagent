import { describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { type PushTarget, defineChannel, definePush, guard, pushTo } from "../../src/ipc/validate";

/**
 * The renderer displays markdown a language model wrote, so every payload arriving
 * from it is treated as hostile. These tests pin the two properties that makes
 * safe: a handler never runs on a shape it did not ask for, and a rejection never
 * carries the payload back out.
 */

const echo = defineChannel(
  // Not a real channel; the name only has to be a string the error can quote.
  "panel:hide",
  z.object({ id: z.string(), count: z.number().int() }),
  z.string(),
);

describe("guard", () => {
  it("passes a valid payload through to the handler", async () => {
    const handler = vi.fn((request: { id: string; count: number }) => `${request.id}:${request.count}`);

    const result = await guard(echo, handler)({}, { id: "a", count: 2 });

    expect(result).toBe("a:2");
    expect(handler).toHaveBeenCalledWith({ id: "a", count: 2 });
  });

  it("never invokes the handler on a payload that does not match", async () => {
    const handler = vi.fn(() => "ran");

    await expect(guard(echo, handler)({}, { id: "a", count: 1.5 })).rejects.toThrow();
    await expect(guard(echo, handler)({}, { id: 7, count: 1 })).rejects.toThrow();
    await expect(guard(echo, handler)({}, undefined)).rejects.toThrow();
    await expect(guard(echo, handler)({}, "not an object at all")).rejects.toThrow();

    expect(handler).not.toHaveBeenCalled();
  });

  it("names the channel in the rejection but does not echo the payload", async () => {
    const secret = "sk-live-do-not-repeat-this";

    const error = await guard(echo, () => "unused")({}, { id: secret, count: "x" }).catch(
      (thrown: unknown) => thrown,
    );

    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain("panel:hide");
    // An error message is the easiest way for a value to escape the process that
    // was supposed to hold it. Zod's own message would have included it.
    expect((error as Error).message).not.toContain(secret);
  });

  it("strips keys the contract did not ask for", async () => {
    const handler = vi.fn(() => "ok");

    await guard(echo, handler)({}, { id: "a", count: 1, __proto__unexpected: "extra" });

    expect(handler).toHaveBeenCalledWith({ id: "a", count: 1 });
  });

  it("awaits an asynchronous handler", async () => {
    const result = await guard(echo, async (request) => {
      await Promise.resolve();
      return request.id;
    })({}, { id: "later", count: 0 });

    expect(result).toBe("later");
  });

  it("ignores the IpcMainInvokeEvent it is handed", async () => {
    const handler = vi.fn(() => "ok");

    // The event carries a `sender` a handler could use to reach back into the
    // window. Nothing downstream of guard() ever sees it.
    await guard(echo, handler)({ sender: { id: 1 } }, { id: "a", count: 0 });

    expect(handler).toHaveBeenCalledWith({ id: "a", count: 0 });
  });
});

/**
 * Pushes run the other way: main talks, the renderer listens. A streaming answer is
 * the only thing in the app that main starts on its own, and the window it is aimed at
 * can be hidden, reloaded or gone by the time a delta arrives.
 */
const tick = definePush("chat:update", z.object({ text: z.string() }));

function target(overrides: Partial<PushTarget> = {}): PushTarget & { sent: unknown[][] } {
  const sent: unknown[][] = [];
  return {
    sent,
    isDestroyed: () => false,
    send: (channel: string, payload: unknown) => {
      sent.push([channel, payload]);
    },
    ...overrides,
  };
}

describe("pushTo", () => {
  it("sends the payload on the channel's own name", () => {
    const panel = target();

    expect(pushTo(panel, tick, { text: "delta" })).toBe(true);
    expect(panel.sent).toEqual([["chat:update", { text: "delta" }]]);
  });

  it("says nothing was delivered when there is no window yet", () => {
    // Startup order is not something a turn should have to know about.
    expect(pushTo(undefined, tick, { text: "delta" })).toBe(false);
  });

  it("does not send to a destroyed window", () => {
    const panel = target({ isDestroyed: () => true });

    expect(pushTo(panel, tick, { text: "delta" })).toBe(false);
    expect(panel.sent).toEqual([]);
  });

  it("survives a window that dies between the check and the send", () => {
    // A reload or a quit lands here, and this is called from a detached turn: an
    // exception would go nowhere anyone can see it.
    const panel = target({
      send: () => {
        throw new Error("Object has been destroyed");
      },
    });
    const logged = vi.spyOn(console, "error").mockImplementation(() => undefined);

    expect(pushTo(panel, tick, { text: "delta" })).toBe(false);
    expect(logged).toHaveBeenCalled();
    logged.mockRestore();
  });
});
