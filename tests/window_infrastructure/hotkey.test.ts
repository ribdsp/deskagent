import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_TOGGLE_ACCELERATOR,
  type ShortcutRegistrar,
  registerToggleHotkey,
} from "@/window_infrastructure/hotkey";

function fakeRegistrar(overrides: Partial<ShortcutRegistrar> = {}): ShortcutRegistrar {
  const taken = new Set<string>();
  return {
    register: (accelerator) => {
      taken.add(accelerator);
      return true;
    },
    isRegistered: (accelerator) => taken.has(accelerator),
    unregister: (accelerator) => {
      taken.delete(accelerator);
    },
    ...overrides,
  };
}

describe("registerToggleHotkey", () => {
  it("registers the accelerator and reports success", () => {
    const register = vi.fn(() => true);
    const handler = vi.fn();

    const result = registerToggleHotkey(fakeRegistrar({ register }), DEFAULT_TOGGLE_ACCELERATOR, handler);

    expect(result.ok).toBe(true);
    expect(result.reason).toBeUndefined();
    expect(register).toHaveBeenCalledWith(DEFAULT_TOGGLE_ACCELERATOR, handler);
  });

  it("says who is to blame when another application owns the shortcut", () => {
    const result = registerToggleHotkey(
      fakeRegistrar({ register: () => false }),
      "Alt+Space",
      vi.fn(),
    );

    expect(result.ok).toBe(false);
    expect(result.reason).toContain("Alt+Space");
    expect(result.reason).toContain("already taken");
  });

  it("survives an accelerator Electron cannot parse", () => {
    const result = registerToggleHotkey(
      fakeRegistrar({
        register: () => {
          throw new Error("Invalid accelerator");
        },
      }),
      "Alt+NotAKey",
      vi.fn(),
    );

    expect(result.ok).toBe(false);
    expect(result.reason).toContain("not a valid shortcut");
    expect(result.reason).toContain("Invalid accelerator");
  });

  it("releases the accelerator it holds", () => {
    const unregister = vi.fn();
    const registrar = fakeRegistrar({ unregister });

    registerToggleHotkey(registrar, "Alt+Space", vi.fn()).release();

    expect(unregister).toHaveBeenCalledWith("Alt+Space");
  });

  it("does not unregister a shortcut it never held", () => {
    const unregister = vi.fn();
    const registrar = fakeRegistrar({ register: () => false, unregister });

    registerToggleHotkey(registrar, "Alt+Space", vi.fn()).release();

    expect(unregister).not.toHaveBeenCalled();
  });
});
