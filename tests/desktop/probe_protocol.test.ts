import { describe, expect, it } from "vitest";
import { encodeCommand, PROBE_SCRIPT, probeArgs } from "../../src/desktop/probe_script";
import { parseProbeLine, requestLine, toActiveWindow } from "../../src/desktop/probe_protocol";

describe("probeArgs", () => {
  it("passes the script as UTF-16LE base64, which is what -EncodedCommand reads", () => {
    const args = probeArgs("Write-Output 'hi'");
    const encoded = args[args.indexOf("-EncodedCommand") + 1];
    expect(Buffer.from(encoded, "base64").toString("utf16le")).toBe("Write-Output 'hi'");
  });

  it("starts PowerShell without a user profile, which could print to stdout", () => {
    expect(probeArgs()).toContain("-NoProfile");
    expect(probeArgs()).toContain("-NonInteractive");
  });

  it("round-trips the real script", () => {
    expect(Buffer.from(encodeCommand(PROBE_SCRIPT), "base64").toString("utf16le")).toBe(
      PROBE_SCRIPT,
    );
  });

  it("keeps the encoded command inside the Windows command line limit", () => {
    // Over roughly 32k the whole invocation fails, and it would fail as a spawn error with
    // nothing pointing at the script having grown.
    expect(encodeCommand(PROBE_SCRIPT).length).toBeLessThan(30_000);
  });
});

describe("requestLine", () => {
  it("is one newline-terminated id", () => {
    expect(requestLine("p7")).toBe("p7\n");
  });
});

describe("parseProbeLine", () => {
  const answer = {
    id: "p1",
    ok: true,
    title: "Mixxx 2.5.4",
    process: "mixxx",
    pid: 11012,
    rect: [0, 0, 1536, 816],
  };

  it("reads an answer", () => {
    expect(parseProbeLine(JSON.stringify(answer))).toEqual(answer);
  });

  it("reads a refusal", () => {
    const refusal = { id: "p2", ok: false, error: "no foreground window" };
    expect(parseProbeLine(JSON.stringify(refusal))).toEqual(refusal);
  });

  it("keeps a title that is not ASCII intact", () => {
    const line = JSON.stringify({ ...answer, title: "Æblegrød — Notepad 日本語" });
    expect(parseProbeLine(line)).toMatchObject({ title: "Æblegrød — Notepad 日本語" });
  });

  it("accepts an empty title, which plenty of real windows have", () => {
    expect(parseProbeLine(JSON.stringify({ ...answer, title: "" }))).toMatchObject({ title: "" });
  });

  it("ignores a blank line", () => {
    expect(parseProbeLine("")).toBeNull();
    expect(parseProbeLine("   \r")).toBeNull();
  });

  it("ignores output that is not JSON, such as a PowerShell warning", () => {
    expect(parseProbeLine("WARNING: something happened")).toBeNull();
  });

  it("ignores JSON of the wrong shape", () => {
    expect(parseProbeLine(JSON.stringify({ id: "p1", ok: true }))).toBeNull();
    expect(parseProbeLine(JSON.stringify({ ok: true, title: "x" }))).toBeNull();
    expect(parseProbeLine(JSON.stringify([1, 2, 3]))).toBeNull();
  });

  it("ignores a rect that is not four numbers", () => {
    expect(parseProbeLine(JSON.stringify({ ...answer, rect: [0, 0, 1536] }))).toBeNull();
    expect(parseProbeLine(JSON.stringify({ ...answer, rect: "0,0,1536,816" }))).toBeNull();
  });

  it("tolerates the trailing carriage return Windows adds", () => {
    expect(parseProbeLine(`${JSON.stringify(answer)}\r`)).toEqual(answer);
  });
});

describe("toActiveWindow", () => {
  it("turns left/top/right/bottom into an x/y/width/height rectangle", () => {
    const window = toActiveWindow({
      id: "p1",
      ok: true,
      title: "Mixxx 2.5.4",
      process: "mixxx",
      pid: 11012,
      rect: [0, 0, 1536, 816],
    });
    expect(window).toEqual({
      title: "Mixxx 2.5.4",
      process: "mixxx",
      pid: 11012,
      bounds: { x: 0, y: 0, width: 1536, height: 816 },
      isMinimised: false,
    });
  });

  it("keeps a window on a display at negative coordinates where it is", () => {
    const window = toActiveWindow({
      id: "p1",
      ok: true,
      title: "Explorer",
      process: "explorer",
      pid: 4,
      rect: [-1366, 100, -666, 700],
    });
    expect(window.bounds).toEqual({ x: -1366, y: 100, width: 700, height: 600 });
    expect(window.isMinimised).toBe(false);
  });

  it("names a minimised window instead of trusting where Windows parked it", () => {
    const window = toActiveWindow({
      id: "p1",
      ok: true,
      title: "Notepad",
      process: "notepad",
      pid: 900,
      rect: [-32000, -32000, -31840, -31972],
    });
    expect(window.isMinimised).toBe(true);
  });

  it("never reports a negative size", () => {
    const window = toActiveWindow({
      id: "p1",
      ok: true,
      title: "",
      process: "",
      pid: 0,
      rect: [100, 100, 40, 40],
    });
    expect(window.bounds.width).toBe(0);
    expect(window.bounds.height).toBe(0);
  });
});
