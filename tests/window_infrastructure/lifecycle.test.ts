import { describe, expect, it, vi } from "vitest";
import { createPanelLifecycle } from "@/window_infrastructure/lifecycle";

function fakeWindow() {
  let closeListener: ((event: { preventDefault: () => void }) => void) | undefined;
  const hide = vi.fn();
  return {
    hide,
    on(_event: "close", listener: (event: { preventDefault: () => void }) => void) {
      closeListener = listener;
      return this;
    },
    /** Simulates the user clicking X, and reports whether the close was vetoed. */
    close(): { vetoed: boolean } {
      const preventDefault = vi.fn();
      closeListener?.({ preventDefault });
      return { vetoed: preventDefault.mock.calls.length > 0 };
    },
  };
}

/**
 * Electron's `app` and the panel window, reduced to the ability to fire the two
 * events that mean the process is going away for a reason that is not the X button.
 * `before-quit` comes from the app; `session-end` is a window event on Windows.
 */
function fakeQuitSource() {
  const listeners = new Map<"before-quit" | "session-end", Array<() => void>>();
  return {
    on(event: "before-quit" | "session-end", listener: () => void) {
      listeners.set(event, [...(listeners.get(event) ?? []), listener]);
      return this;
    },
    emit(event: "before-quit" | "session-end"): void {
      for (const listener of listeners.get(event) ?? []) listener();
    },
    /** Whether anything is listening -- a wiring mistake looks like nothing at all. */
    isListeningTo(event: "before-quit" | "session-end"): boolean {
      return (listeners.get(event) ?? []).length > 0;
    },
  };
}

describe("createPanelLifecycle", () => {
  it("turns the close button into a hide, keeping the session alive", () => {
    const lifecycle = createPanelLifecycle();
    const window = fakeWindow();
    lifecycle.keepAliveOnClose(window);

    const { vetoed } = window.close();

    expect(vetoed).toBe(true);
    expect(window.hide).toHaveBeenCalledOnce();
  });

  it("hides again on every subsequent close, not just the first", () => {
    const lifecycle = createPanelLifecycle();
    const window = fakeWindow();
    lifecycle.keepAliveOnClose(window);

    window.close();
    window.close();

    expect(window.hide).toHaveBeenCalledTimes(2);
  });

  it("lets the window close for real once a quit is underway", () => {
    const lifecycle = createPanelLifecycle();
    const window = fakeWindow();
    lifecycle.keepAliveOnClose(window);

    lifecycle.beginQuit();
    const { vetoed } = window.close();

    expect(vetoed).toBe(false);
    expect(window.hide).not.toHaveBeenCalled();
  });

  it("starts out not quitting", () => {
    const lifecycle = createPanelLifecycle();
    expect(lifecycle.isQuitting).toBe(false);
    lifecycle.beginQuit();
    expect(lifecycle.isQuitting).toBe(true);
  });
});

describe("allowQuitFrom", () => {
  it("listens for both ways out that are not the close button", () => {
    const lifecycle = createPanelLifecycle();
    const source = fakeQuitSource();

    lifecycle.allowQuitFrom(source);
    lifecycle.allowQuitOnSessionEnd(source);

    expect(source.isListeningTo("before-quit")).toBe(true);
    expect(source.isListeningTo("session-end")).toBe(true);
  });

  it("lets a Windows shutdown close the window instead of hiding it", () => {
    // The bug this exists for: Electron does not emit `before-quit` when a Windows
    // session ends, so the close veto survived a shutdown -- the panel hid and the
    // process ran on until Windows force-killed it, mid-write once there is a
    // database to tear.
    const lifecycle = createPanelLifecycle();
    const source = fakeQuitSource();
    const window = fakeWindow();
    lifecycle.keepAliveOnClose(window);
    lifecycle.allowQuitOnSessionEnd(source);

    source.emit("session-end");
    const { vetoed } = window.close();

    expect(vetoed).toBe(false);
    expect(window.hide).not.toHaveBeenCalled();
  });

  it("lets Electron's own quit through", () => {
    const lifecycle = createPanelLifecycle();
    const source = fakeQuitSource();
    const window = fakeWindow();
    lifecycle.keepAliveOnClose(window);
    lifecycle.allowQuitFrom(source);

    source.emit("before-quit");

    expect(lifecycle.isQuitting).toBe(true);
    expect(window.close().vetoed).toBe(false);
  });

  it("does not treat one way out as the other", () => {
    // Each registration has to stand on its own: a session ending is not an
    // `app.quit()`, and wiring only one of them would leave a real gap.
    const beforeQuitOnly = createPanelLifecycle();
    const sessionEndOnly = createPanelLifecycle();
    const source = fakeQuitSource();

    beforeQuitOnly.allowQuitFrom(source);
    sessionEndOnly.allowQuitOnSessionEnd(source);
    source.emit("session-end");

    expect(beforeQuitOnly.isQuitting).toBe(false);
    expect(sessionEndOnly.isQuitting).toBe(true);
  });

  it("leaves the close button hiding until one of those events arrives", () => {
    // Registering the listeners must not by itself put the app into quitting state,
    // or X would kill the session -- the whole point of the panel is that it does not.
    const lifecycle = createPanelLifecycle();
    const window = fakeWindow();
    lifecycle.keepAliveOnClose(window);
    lifecycle.allowQuitFrom(fakeQuitSource());
    lifecycle.allowQuitOnSessionEnd(fakeQuitSource());

    const { vetoed } = window.close();

    expect(vetoed).toBe(true);
    expect(window.hide).toHaveBeenCalledOnce();
    expect(lifecycle.isQuitting).toBe(false);
  });
});
