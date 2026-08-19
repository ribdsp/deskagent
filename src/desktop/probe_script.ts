/**
 * The PowerShell that answers "what window is in front".
 *
 * Why PowerShell at all: Smart App Control on this machine refuses unsigned binaries, so
 * the usual answer -- a small native addon or a bundled helper .exe -- is not available.
 * `powershell.exe` is signed by Microsoft and already trusted, and P/Invoke through
 * `Add-Type` reaches the same `user32` calls a native helper would.
 *
 * Why one long-lived process: starting it costs 370-690ms on this machine, answering costs
 * 44ms. Spawning per question would put half a second of latency in front of every turn.
 *
 * The script is passed as `-EncodedCommand`, which keeps stdin free for the request
 * protocol and sidesteps execution policy -- nothing is ever written to disk to be run.
 */

/**
 * Rects come from `GetWindowRect` in a DPI-unaware process, so Windows virtualises them:
 * they arrive in the same DIP space Electron's `screen` module reports, which is why
 * `geometry.ts` can consume them directly. Measured on this machine at 125%: a maximised
 * window on a 1920x1080 panel reports 1536x816, not 1920x1080.
 */
export const PROBE_SCRIPT = `
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class DeskagentProbe
{
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

    [DllImport("user32.dll")]
    public static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern int GetWindowTextW(IntPtr hWnd, StringBuilder text, int count);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);

    [DllImport("user32.dll", SetLastError = true)]
    public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);

    public static string TitleOf(IntPtr hWnd)
    {
        StringBuilder text = new StringBuilder(1024);
        int length = GetWindowTextW(hWnd, text, text.Capacity);
        return length > 0 ? text.ToString() : "";
    }
}
"@

function Send-Line($payload) {
  [Console]::Out.WriteLine(($payload | ConvertTo-Json -Compress))
  [Console]::Out.Flush()
}

while ($true) {
  $line = [Console]::In.ReadLine()
  if ($null -eq $line) { break }
  $id = $line.Trim()
  if ($id -eq '') { continue }
  if ($id -eq 'quit') { break }

  try {
    $handle = [DeskagentProbe]::GetForegroundWindow()
    if ($handle -eq [IntPtr]::Zero) {
      Send-Line ([ordered]@{ id = $id; ok = $false; error = 'no foreground window' })
      continue
    }

    $rect = New-Object 'DeskagentProbe+RECT'
    [void][DeskagentProbe]::GetWindowRect($handle, [ref]$rect)

    $procId = [uint32]0
    [void][DeskagentProbe]::GetWindowThreadProcessId($handle, [ref]$procId)

    $name = ''
    try { $name = (Get-Process -Id $procId -ErrorAction Stop).ProcessName } catch { $name = '' }

    Send-Line ([ordered]@{
      id = $id
      ok = $true
      title = [DeskagentProbe]::TitleOf($handle)
      process = $name
      pid = [int]$procId
      rect = @([int]$rect.Left, [int]$rect.Top, [int]$rect.Right, [int]$rect.Bottom)
    })
  } catch {
    Send-Line ([ordered]@{ id = $id; ok = $false; error = [string]$_ })
  }
}
`;

export const PROBE_COMMAND = "powershell.exe";

/**
 * UTF-16LE base64, which is what `-EncodedCommand` expects. Anything else arrives as
 * mojibake and the script fails to parse.
 */
export function encodeCommand(script: string): string {
  return Buffer.from(script, "utf16le").toString("base64");
}

/** Argv for a probe process. `-NoProfile` matters: a user profile can print to stdout. */
export function probeArgs(script: string = PROBE_SCRIPT): readonly string[] {
  return ["-NoProfile", "-NonInteractive", "-EncodedCommand", encodeCommand(script)];
}
