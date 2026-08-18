# Contributing

Thanks for looking. This project is early, so the most useful contributions are
concrete: a bug with a repro, a platform that misbehaves, or a small focused
patch.

## Setup

```bash
python -m venv .venv && . .venv/Scripts/activate   # macOS/Linux: . .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

Tests must pass without a network connection, without a display, and without a
provider key. Anything that needs a real provider or a real microphone goes behind
`@pytest.mark.integration`.

## Ground rules that are not negotiable

These exist because breaking them is silent and expensive.

1. **No secrets in YAML.** Configuration names an environment variable
   (`provider.api_key_env`); the value is read from the environment. A test
   enforces this.
2. **Nothing private becomes committable.** `profiles/` is gitignored except
   `example.yaml`. Do not add your own endpoint, model names or organisation to
   any committed file. `tests/test_repo_hygiene.py` fails the build if you do.
3. **All coordinate conversion lives in `deskagent/vision/geometry.py`.** If you
   find yourself dividing by a DPI ratio anywhere else, that is the bug. Add a
   test case with real numbers instead.
4. **Never draw at a guessed position.** A model estimate must go through the
   grounding layer. When a target cannot be resolved, explain it in words.
5. **Control mode stays gated.** No code path may click or type without explicit
   consent plus per-action confirmation. The hard limits (password fields, process
   blocklist, destructive combinations, rate limit, panic hotkey, action log) are
   not configurable, and patches that make them configurable will be declined.
6. **Screenshots are not written to disk by default.** If you add a code path that
   persists screen content, it needs a config flag that defaults to off.

## Style

- `ruff check .` and `ruff format .` before pushing.
- Small modules. Roughly 200–400 lines, 800 as a hard ceiling.
- Return new objects rather than mutating arguments, especially in config and
  geometry code.
- Handle errors where they happen and say something useful. Do not swallow
  exceptions to keep a demo looking smooth.
- Comments explain *why*. The code already says what.

## Tests

Write the test first when fixing a bug — a failing test that captures the
behaviour is worth more than the fix itself. Coverage is enforced on the logic
modules (`core/`, `vision/`, `llm/`, `control/`), not on GUI or audio glue, which
are smoke-tested instead.

## Platforms

Windows is currently the only platform tested on real hardware. If you use macOS
or Linux, bug reports with `deskagent doctor` output are especially valuable.
Per-OS code belongs in `deskagent/platformx/` behind the shared protocol, with a
capability flag rather than an exception when something is unavailable.

## Pull requests

Keep them focused on one thing, explain what you verified and on which OS, and
mention anything you deliberately left out. Draft PRs for work in progress are
welcome.
