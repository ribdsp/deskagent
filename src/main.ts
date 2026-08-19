import path from "node:path";
import { BrowserWindow, type Tray, app, dialog, globalShortcut, screen } from "electron";
import squirrelStartup from "electron-squirrel-startup";
import { ConfigError } from "./config/env";
import { type LoadedConfig, describeMissingProviderSetup, loadConfig } from "./config/load";
import { resolveConfigSources } from "./config/paths";
import { createConversationStore } from "./conversation/store";
import { type SendTurn, createTurnService } from "./conversation/turn";
import { type OpenedDatabase, openDatabase } from "./db/open";
import { registerChatHandlers } from "./ipc/handlers/chat";
import { registerPanelHandlers } from "./ipc/handlers/panel";
import { streamTurn } from "./provider/client";
import { buildResponsesRequest } from "./provider/responses_request";
import { pinAboveOtherWindows } from "./window_infrastructure/always_on_top";
import { applyDockedBounds, dockedBounds } from "./window_infrastructure/dock_right";
import { registerToggleHotkey } from "./window_infrastructure/hotkey";
import { createPanelLifecycle } from "./window_infrastructure/lifecycle";
import { createPanelTray } from "./window_infrastructure/tray";

// The bundles are CommonJS -- package.json deliberately has no "type": "module".
// A sandboxed preload script cannot be an ES module in Electron, and the native
// modules this app is heading towards (better-sqlite3) are CJS as well. Hence
// __dirname rather than import.meta.dirname below.

// Squirrel runs the freshly installed exe with its own flags to create shortcuts;
// without this the app briefly opens a window during install.
if (squirrelStartup) {
  app.quit();
}

const lifecycle = createPanelLifecycle();

// Registered before the first window exists, because nothing guarantees a quit
// waits for the app to be ready. Closing the panel still only hides it; this is what
// keeps that veto from applying to a real shutdown as well.
lifecycle.allowQuitFrom(app);

// Held for the process lifetime: a Tray that gets garbage collected takes its icon
// out of the notification area with it, which would strand the only way back in.
let tray: Tray | undefined;

/**
 * Startup configuration, read once from disk.
 *
 * Kept at module scope because the provider client and the permission gate both
 * need it later, and neither should re-read the files -- a config that can change
 * halfway through a turn is a config nobody can reason about. The API key inside is
 * a `Secret`, so it stays out of logs even if this object is inspected.
 */
let loaded: LoadedConfig | undefined;

/**
 * The history database, open for as long as the process lives.
 *
 * One connection, held here, because SQLite is fastest and simplest that way and
 * because the streaming turn and the history list are the same process. Closed on
 * `will-quit` so the write-ahead log is checkpointed rather than left for the next
 * launch to replay.
 */
let history: OpenedDatabase | undefined;

/**
 * Reads config, or explains why it could not and returns nothing.
 *
 * This runs before the first window exists, so there is no UI to put the message in
 * -- a native error box is the only place left to say what to fix. Anything other
 * than a ConfigError is a bug in here rather than in the user's files, and is left
 * to crash loudly.
 */
function loadStartupConfig(): LoadedConfig | undefined {
  try {
    return loadConfig(resolveConfigSources(), process.env);
  } catch (error: unknown) {
    if (!(error instanceof ConfigError)) throw error;
    dialog.showErrorBox("deskagent cannot start", error.message);
    return undefined;
  }
}

/**
 * Opens the history database, or says why it could not and returns nothing.
 *
 * Fatal on purpose. An app that opened without its history would keep accepting
 * turns and quietly drop every one of them, which is a worse failure than not
 * starting: the user would only find out later, with nothing to recover.
 */
function openHistory(): OpenedDatabase | undefined {
  // %APPDATA%/deskagent on Windows. Beside the config and profiles it already
  // reads from, and it survives a reinstall.
  const filePath = path.join(app.getPath("userData"), "history.sqlite");
  try {
    return openDatabase(filePath);
  } catch (error: unknown) {
    dialog.showErrorBox(
      "deskagent cannot open its history",
      `${filePath}\n\n${error instanceof Error ? error.message : String(error)}`,
    );
    return undefined;
  }
}

/**
 * A panel pinned to the right edge of whichever display the cursor is on.
 *
 * This overlays other windows rather than reserving space the way a real Windows
 * AppBar would -- `SHAppBarMessage` is not exposed by Electron -- so windows
 * underneath keep their size and the panel sits on top of them.
 */
function createPanel(requestedWidth: number): BrowserWindow {
  const display = screen.getDisplayNearestPoint(screen.getCursorScreenPoint());
  const bounds = dockedBounds(display.workArea, requestedWidth);

  const panel = new BrowserWindow({
    ...bounds,
    frame: false,
    skipTaskbar: true,
    // Shown by hand once the renderer has painted. Electron's default
    // `show: true` combined with touching the z-order before first paint left a
    // window that existed, reported `isVisible() === true`, and never composited
    // anything -- `ready-to-show` simply never fired. Deferring the show is what
    // fixed it, and the graphite background means the first frame is not a white
    // flash.
    show: false,
    backgroundColor: "#0e1113",
    // Nothing in this window is trusted with more than drawing. The API key
    // never leaves the main process, so the renderer cannot leak what it never
    // receives.
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
    },
  });

  // A failed load leaves a blank window and no explanation, which is the worst
  // possible way to find out the dev server moved. Report it instead.
  panel.webContents.on("did-fail-load", (_event, code, description, url) => {
    console.error(`[panel] load failed: ${url} -> ${description} (${code})`);
  });
  panel.webContents.on("render-process-gone", (_event, details) => {
    console.error(`[panel] renderer gone: ${details.reason} (exit ${details.exitCode})`);
  });

  panel.once("ready-to-show", () => {
    // Placed again here rather than trusting the constructor: the bounds passed to
    // `new BrowserWindow` have come back clipped to a fraction of the work area on
    // this machine, on a launch identical to two that worked. Docking at first
    // paint, then once more after the window is actually on screen, makes the
    // geometry something the app asserts rather than hopes for.
    dockToCursorDisplay(panel, requestedWidth);
    panel.show();
    if (!pinAboveOtherWindows(panel)) {
      console.error("[panel] always-on-top was refused; the panel can be covered");
    }
    dockToCursorDisplay(panel, requestedWidth);
  });

  // Closing hides. Quitting happens from the tray, and nowhere else -- except a
  // Windows shutdown, which arrives at the window itself and must be let through.
  lifecycle.keepAliveOnClose(panel);
  lifecycle.allowQuitOnSessionEnd(panel);

  const target = MAIN_WINDOW_VITE_DEV_SERVER_URL
    ? panel.loadURL(MAIN_WINDOW_VITE_DEV_SERVER_URL)
    : panel.loadFile(path.join(__dirname, `../renderer/${MAIN_WINDOW_VITE_NAME}/index.html`));

  void target.catch((error: unknown) => {
    console.error("[panel] could not load the renderer", error);
  });

  return panel;
}

/**
 * Composes the provider path into the single function a turn needs.
 *
 * The turn service knows nothing about HTTP, and nothing here knows what a turn is.
 * The key is read from the loaded config at the moment the header is written and is
 * never held anywhere the renderer can reach.
 *
 * A missing key or an unset `model.chat` throws out of `buildResponsesRequest`, which
 * the turn service writes into the transcript as an error the user can read -- rather
 * than a request that fails confusingly at the gateway.
 */
function createSendTurn(config: LoadedConfig): SendTurn {
  return (messages, signal) =>
    streamTurn({
      request: buildResponsesRequest({
        provider: config.config.provider,
        model: config.config.model,
        apiKey: config.apiKey,
        messages,
      }),
      timeoutMs: config.config.provider.timeoutMs,
      signal,
    });
}

/**
 * Docks the panel to the right edge of the display the cursor is on, and says so
 * when Windows puts it somewhere else.
 *
 * A misplaced panel is the kind of thing a person notices and the app never
 * mentions; the log line is what turns "it looked wrong once" into something with a
 * measurement attached.
 */
function dockToCursorDisplay(panel: BrowserWindow, requestedWidth?: number): void {
  const display = screen.getDisplayNearestPoint(screen.getCursorScreenPoint());
  const width = requestedWidth ?? panel.getBounds().width;
  const outcome = applyDockedBounds(panel, display.workArea, width);

  if (!outcome.honoured) {
    console.error(
      `[panel] asked for ${JSON.stringify(outcome.wanted)} on work area ${JSON.stringify(display.workArea)}, got ${JSON.stringify(outcome.actual)}`,
    );
  }
}

/**
 * Brings the panel back to the display the cursor is on now, which is rarely the
 * one it was opened on. Re-docking on show is what keeps a hidden panel from
 * reappearing on a monitor that has since been unplugged.
 */
function showPanel(panel: BrowserWindow): void {
  dockToCursorDisplay(panel);
  panel.show();
  pinAboveOtherWindows(panel);
}

function togglePanel(panel: BrowserWindow): void {
  if (panel.isVisible()) {
    panel.hide();
    return;
  }
  showPanel(panel);
}

void app.whenReady().then(() => {
  loaded = loadStartupConfig();
  if (!loaded) {
    // The box has already said what is wrong. Nothing here can work without a
    // gateway to talk to, so do not leave a panel behind that cannot answer.
    app.quit();
    return;
  }

  // Not fatal, and not a crash: the app opens, the history is readable, and the UI
  // says which half of the setup is missing.
  const missingSetup = describeMissingProviderSetup(loaded);
  if (missingSetup) console.warn(`[config] ${missingSetup}`);

  history = openHistory();
  if (!history) {
    app.quit();
    return;
  }
  // Says where history is and which schema it is on, because "the app lost my
  // conversations" is otherwise impossible to tell apart from "the app is reading a
  // different file than you think".
  console.info(`[db] ${history.filePath} at schema v${history.schemaVersion}`);

  const panel = createPanel(loaded.config.panel.width);

  // The renderer's only reach into the window: hide it. Not close, not quit --
  // the port it gets handed has exactly one method.
  registerPanelHandlers({ hide: () => panel.hide() });

  // The turn service holds the streaming state, so it lives out here rather than in
  // the window: this is what makes hiding the panel mid-answer harmless.
  const turns = createTurnService({
    store: createConversationStore({ db: history.db }),
    sendTurn: createSendTurn(loaded),
  });
  // Looked up per update, not captured: a reloaded renderer is the same window with
  // different webContents, and the old one would take every delta with it.
  const unsubscribeChat = registerChatHandlers({
    service: turns,
    target: () => (panel.isDestroyed() ? undefined : panel.webContents),
  });

  tray = createPanelTray(
    {
      togglePanel: () => togglePanel(panel),
      quit: () => {
        // The one path that actually ends the session: flip the flag first so the
        // panel's close handler stops vetoing, then let Electron tear down.
        lifecycle.beginQuit();
        app.quit();
      },
    },
    () => panel.isVisible(),
  );

  const hotkey = registerToggleHotkey(globalShortcut, loaded.config.panel.hotkey, () =>
    togglePanel(panel),
  );
  if (!hotkey.ok) {
    // Not fatal: the tray icon is still there. Worth saying out loud, because a
    // hotkey that does nothing looks like a broken app.
    console.error(`[hotkey] ${hotkey.reason ?? "registration failed"}`);
  }

  app.on("will-quit", () => {
    hotkey.release();
    tray?.destroy();
    unsubscribeChat();
    // A turn still in flight would otherwise hold the process open with a socket
    // nobody is listening to.
    turns.cancel();
    // Last, and unconditionally: closing checkpoints the WAL. Skipping it is how a
    // `-wal` file survives to the next launch and the history looks truncated.
    history?.close();
  });

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0 && loaded) createPanel(loaded.config.panel.width);
  });
});

// Deliberately no `window-all-closed` -> quit. Closing the panel hides it; the
// session outlives the window, and only the tray's Quit ends it.
