import { describe, expect, it, vi } from "vitest";
import { panelTrayMenu } from "@/window_infrastructure/tray_menu";

const actions = { togglePanel: vi.fn(), quit: vi.fn() };

describe("panelTrayMenu", () => {
  it("offers to show the panel while it is hidden", () => {
    expect(panelTrayMenu(false, actions)[0]?.label).toBe("Show panel");
  });

  it("offers to hide the panel while it is visible", () => {
    expect(panelTrayMenu(true, actions)[0]?.label).toBe("Hide panel");
  });

  it("keeps Quit away from the toggle with a separator", () => {
    const items = panelTrayMenu(false, actions);
    expect(items.map((item) => item.type ?? "normal")).toEqual(["normal", "separator", "normal"]);
  });

  it("wires the only exit the app has", () => {
    const quit = vi.fn();
    const items = panelTrayMenu(false, { togglePanel: vi.fn(), quit });
    const quitItem = items.find((item) => item.label === "Quit deskagent");

    expect(quitItem).toBeDefined();
    quitItem?.click?.();
    expect(quit).toHaveBeenCalledOnce();
  });

  it("wires the toggle to the toggle action", () => {
    const togglePanel = vi.fn();
    panelTrayMenu(true, { togglePanel, quit: vi.fn() })[0]?.click?.();
    expect(togglePanel).toHaveBeenCalledOnce();
  });
});
