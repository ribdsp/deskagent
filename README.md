# deskagent

A desktop assistant that sits on the right edge of your screen. You chat with it
the way you would chat with a website, except it can also see which window you
have open and help you there — after asking.

Windows first. Any OpenAI-compatible gateway.

> **Status: in development.** The panel and the toolchain work; the chat surface,
> screen awareness and permission gate are being built phase by phase. Nothing
> below is claimed to work until this README says it does.

## Why this exists

Version 1 was voice-first: hold a key, speak, get spoken back, watch a circle get
drawn on screen. It worked, and it was only useful when the question was *about*
the screen. This version is chat-first, because that is how an assistant actually
gets used all day — and it keeps the part that made v1 interesting: it knows what
is in front of you.

The Python version is preserved on the `v1-python` branch and the `v1.0-python`
tag.

## Design commitments

These are the decisions the code is held to, not aspirations:

- **Closing the panel does not end the session.** The connection to the model
  lives in the main process. Hide the panel mid-answer, reopen it from the
  notification area, and the answer is still there — finished. Quitting is only
  possible from the tray menu.
- **Nothing about your machine is read in the background.** There is no polling
  loop. Window titles, screenshots and clipboard are read when a turn starts or a
  tool is called, never on a timer.
- **Reading needs a grant, acting needs a confirmation.** Read-tier tools ask
  once and can be scoped to this call, this session, or always. Write-tier tools
  — typing, clicking, running commands, writing files — show you exactly what
  will happen and wait for a click, every single time. There is no "always" for
  write.
- **Some things are off the table regardless of settings.** No typing into
  password fields, a process blocklist, destructive key combinations refused, and
  a panic hotkey that kills write access for the rest of the session. Every
  permission decision is appended to an audit log.
- **The API key lives in the main process only.** The renderer displays markdown
  a model wrote; it never receives a credential, and every IPC message crossing
  into it is schema-validated.

## Honest limits

- The panel **overlays** other windows; it does not reserve desktop space the way
  a docked toolbar does. Electron does not expose the Windows AppBar API.
- Image generation depends on an image model being available on your gateway. If
  it is not, the button is disabled with a clear reason instead of failing.
- Video generation is built behind a flag and **has not been verified to work
  against any gateway**.
- Realtime voice conversation is not implemented. Push-to-talk transcription into
  the composer is the planned first step.

## Requirements

- Windows 10/11
- Node 22+
- An OpenAI-compatible endpoint that supports `/v1/responses`

## Setup

```bash
npm install
cp .env.example .env      # then fill in DESKAGENT_API_KEY
npm start
```

Configuration is layered: `config/default.yaml` < `profiles/<name>.yaml` < the
environment. Profiles hold the endpoint and model names; **API keys are only ever
read from the environment**, never from a YAML file. `profiles/example.yaml` is
the template — copy it, and your copy stays out of git.

## Development

```bash
npm run typecheck
npm test
npm start
npm run make      # packaged installer in out/
```

`better-sqlite3` is a native module, so its binary is compiled for exactly one
ABI at a time: `npm start` has electron-forge rebuild it for Electron, and Node —
which is what the tests run on — then refuses to load it. `npm test` rebuilds it
back first (about two seconds, a prebuilt download), so switching between the two
costs nothing but is never a mystery.

Conversation history is a SQLite database at
`%APPDATA%\deskagent\history.sqlite`, migrated on open and reported at startup as
`[db] <path> at schema v<n>`. Deleting that file loses your history and nothing
else.

## License

MIT
