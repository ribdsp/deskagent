import { spawn } from "node:child_process";
import { PROBE_COMMAND, probeArgs } from "./probe_script";
import type { ProbeChannel, ProbeHandlers } from "./window_probe";

/**
 * The real process behind the probe: `node:child_process` plus line splitting.
 *
 * Separate from `window_probe.ts` on purpose. Everything interesting about the probe --
 * timeouts, deaths, late answers -- is testable against a fake channel, and this file is
 * the part that cannot be tested without actually starting PowerShell.
 */

/** Enough of a failing probe's complaint to be worth reading, and no more. */
const STDERR_KEEP = 500;

export function spawnProbe(handlers: ProbeHandlers): ProbeChannel {
  const child = spawn(PROBE_COMMAND, [...probeArgs()], {
    // Without this, a console window flashes on every cold start.
    windowsHide: true,
    stdio: ["pipe", "pipe", "pipe"],
  });

  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");

  let buffered = "";
  child.stdout.on("data", (chunk: string) => {
    buffered += chunk;
    // A JSON object can arrive split across chunks, so only whole lines are handed on;
    // the remainder stays buffered until its newline turns up.
    const lines = buffered.split("\n");
    buffered = lines.pop() ?? "";
    for (const line of lines) handlers.onLine(line);
  });

  let complaint = "";
  child.stderr.on("data", (chunk: string) => {
    complaint = `${complaint}${chunk}`.slice(-STDERR_KEEP);
  });

  let ended = false;
  const end = (reason: string) => {
    if (ended) return;
    ended = true;
    handlers.onEnd(complaint.trim() === "" ? reason : `${reason}: ${complaint.trim()}`);
  };

  // `error` is how a missing or blocked `powershell.exe` arrives -- asynchronously, well
  // after `spawn` returned a child object that looked fine.
  child.on("error", (error: Error) => end(error.message));
  child.on("exit", (code, signal) => end(`exited with ${signal ?? code ?? "no status"}`));

  return {
    write(line: string) {
      if (child.stdin.destroyed) throw new Error("the probe's input is closed");
      child.stdin.write(line);
    },
    kill() {
      // Closing stdin first is the gentle route: the script's read loop ends on EOF, which
      // is also what saves us if this app dies without getting to call this at all.
      child.stdin.end();
      child.kill();
    },
  };
}
