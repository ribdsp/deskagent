/**
 * The global hotkey that summons the panel.
 *
 * Windows hands an accelerator to whoever asks first, so registration is a
 * request that can be refused -- and a hotkey that silently did not register is a
 * feature the user will assume is broken. The registrar is injected so that
 * refusal, not just success, is covered by a test.
 */

export const DEFAULT_TOGGLE_ACCELERATOR = "Alt+Space";

export interface ShortcutRegistrar {
  register(accelerator: string, callback: () => void): boolean;
  isRegistered(accelerator: string): boolean;
  unregister(accelerator: string): void;
}

export interface HotkeyRegistration {
  readonly ok: boolean;
  /** Human-readable, and safe to show in Settings, when `ok` is false. */
  readonly reason?: string;
  release(): void;
}

export function registerToggleHotkey(
  registrar: ShortcutRegistrar,
  accelerator: string,
  handler: () => void,
): HotkeyRegistration {
  let registered = false;

  try {
    registered = registrar.register(accelerator, handler);
  } catch (error: unknown) {
    // An accelerator string Electron cannot parse throws rather than returning
    // false; a bad value in config must not take the whole app down with it.
    return {
      ok: false,
      reason: `${accelerator} is not a valid shortcut (${error instanceof Error ? error.message : "unknown error"})`,
      release: () => undefined,
    };
  }

  if (!registered) {
    return {
      ok: false,
      reason: `${accelerator} is already taken by another application`,
      release: () => undefined,
    };
  }

  return {
    ok: true,
    release: () => {
      if (registrar.isRegistered(accelerator)) registrar.unregister(accelerator);
    },
  };
}
