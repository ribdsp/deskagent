/**
 * The rule that makes the panel a *session* rather than a window: closing it must
 * not end anything. The X button hides; only the tray's Quit really quits, and a
 * streaming answer keeps arriving while the panel is out of sight because the
 * stream lives in the main process.
 *
 * Split from `tray.ts` so the decision "is this close a hide or a real quit?" can
 * be tested without an Electron window.
 */

export interface HideableWindow {
  on(event: "close", listener: (event: { preventDefault: () => void }) => void): unknown;
  hide(): void;
}

/**
 * The Electron `app`, narrowed to the event that means "this process is going away
 * for a reason that is not the close button".
 *
 * One event per interface, deliberately: Electron types `on` as a long list of
 * overloads keyed on literal event names, and a port declaring two of them matches
 * none of them -- a union event type is not assignable to any single overload.
 */
export interface QuitSource {
  on(event: "before-quit", listener: () => void): unknown;
}

/**
 * A window Windows will notify when the session ends. This is a *window* event in
 * Electron, not an app one, and by the time it arrives the shutdown can no longer
 * be prevented -- `query-session-end` is the preventable cousin, which this app has
 * no reason to veto.
 */
export interface SessionEndSource {
  on(event: "session-end", listener: () => void): unknown;
}

export interface PanelLifecycle {
  /** True once a real quit is underway, so `close` may proceed. */
  readonly isQuitting: boolean;
  /** Called by the tray's Quit item, and only by it. */
  beginQuit(): void;
  /** Turns a window's close button into a hide until `beginQuit()` is called. */
  keepAliveOnClose(window: HideableWindow): void;
  /** Lets Electron's own quit through the close veto. */
  allowQuitFrom(source: QuitSource): void;
  /** Lets a Windows shutdown or logoff through the close veto. */
  allowQuitOnSessionEnd(window: SessionEndSource): void;
}

export function createPanelLifecycle(): PanelLifecycle {
  let quitting = false;

  return {
    get isQuitting(): boolean {
      return quitting;
    },
    beginQuit(): void {
      quitting = true;
    },
    keepAliveOnClose(window: HideableWindow): void {
      window.on("close", (event) => {
        if (quitting) return;
        // Vetoing the close leaves the window -- and every conversation, grant and
        // in-flight request attached to it -- alive and merely hidden.
        event.preventDefault();
        window.hide();
      });
    },
    allowQuitFrom(source: QuitSource): void {
      // Without this, the veto above applies to Electron's own shutdown too: a
      // `app.quit()` from anywhere but the tray would hide the panel and leave the
      // process running. The X button is unaffected -- that raises `close` on the
      // window, not a quit.
      source.on("before-quit", () => {
        quitting = true;
      });
    },
    allowQuitOnSessionEnd(window: SessionEndSource): void {
      // Electron does not emit `before-quit` on Windows when the session ends by
      // shutdown or logoff, so `allowQuitFrom` alone would leave the veto in force
      // exactly when the machine is trying to turn off: the panel would hide and the
      // process would linger until it was force-killed, which is how a half-written
      // database happens.
      window.on("session-end", () => {
        quitting = true;
      });
    },
  };
}
