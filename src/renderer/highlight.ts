import { type HighlighterCore, createHighlighterCore } from "shiki/core";
import { createJavaScriptRegexEngine } from "shiki/engine/javascript";

/**
 * Syntax highlighting for code the model wrote.
 *
 * Two deliberate choices here. First, tokens rather than HTML: shiki can hand back a
 * finished `<pre>`, but taking it would mean `dangerouslySetInnerHTML` on a string derived
 * from model output, and this app has none of that anywhere. The caller renders spans.
 *
 * Second, everything loads on demand. The highlighter, its theme and each grammar arrive
 * the first time a code block needs them, so a panel that only ever holds prose never
 * pays for a megabyte of TextMate grammars. The JavaScript regex engine is used instead
 * of Oniguruma for the same reason -- no WebAssembly to fetch.
 */

/**
 * Warm, low-contrast, and close to the panel's own background.
 *
 * Chosen over the usual blue-heavy defaults because the panel's one accent is amber; a
 * theme that fights it would make every code block the loudest thing on screen.
 */
const THEME = "ayu-dark";

/**
 * Grammars worth having, each behind its own import.
 *
 * A curated list rather than shiki's full bundle: unknown languages fall back to plain
 * text, which is what a mislabelled fence deserves anyway.
 */
const GRAMMARS: Readonly<Record<string, () => Promise<unknown>>> = {
  bash: () => import("@shikijs/langs/bash"),
  c: () => import("@shikijs/langs/c"),
  cpp: () => import("@shikijs/langs/cpp"),
  csharp: () => import("@shikijs/langs/csharp"),
  css: () => import("@shikijs/langs/css"),
  diff: () => import("@shikijs/langs/diff"),
  docker: () => import("@shikijs/langs/docker"),
  go: () => import("@shikijs/langs/go"),
  html: () => import("@shikijs/langs/html"),
  ini: () => import("@shikijs/langs/ini"),
  java: () => import("@shikijs/langs/java"),
  javascript: () => import("@shikijs/langs/javascript"),
  json: () => import("@shikijs/langs/json"),
  jsx: () => import("@shikijs/langs/jsx"),
  kotlin: () => import("@shikijs/langs/kotlin"),
  lua: () => import("@shikijs/langs/lua"),
  markdown: () => import("@shikijs/langs/markdown"),
  php: () => import("@shikijs/langs/php"),
  powershell: () => import("@shikijs/langs/powershell"),
  python: () => import("@shikijs/langs/python"),
  ruby: () => import("@shikijs/langs/ruby"),
  rust: () => import("@shikijs/langs/rust"),
  sql: () => import("@shikijs/langs/sql"),
  swift: () => import("@shikijs/langs/swift"),
  toml: () => import("@shikijs/langs/toml"),
  tsx: () => import("@shikijs/langs/tsx"),
  typescript: () => import("@shikijs/langs/typescript"),
  xml: () => import("@shikijs/langs/xml"),
  yaml: () => import("@shikijs/langs/yaml"),
};

/** What people actually type after the fence. */
const ALIASES: Readonly<Record<string, string>> = {
  "c++": "cpp",
  "c#": "csharp",
  cs: "csharp",
  dockerfile: "docker",
  htm: "html",
  js: "javascript",
  jsonc: "json",
  md: "markdown",
  mjs: "javascript",
  ps1: "powershell",
  py: "python",
  rb: "ruby",
  rs: "rust",
  sh: "bash",
  shell: "bash",
  ts: "typescript",
  yml: "yaml",
  zsh: "bash",
};

/**
 * The grammar id for a fence label, or null when there is nothing to highlight with.
 *
 * Exported because the mapping is a table that is easy to break and easy to test.
 */
export function grammarFor(label: string): string | null {
  const cleaned = label.trim().toLowerCase();
  if (cleaned === "") return null;
  const resolved = ALIASES[cleaned] ?? cleaned;
  return resolved in GRAMMARS ? resolved : null;
}

export interface CodeToken {
  readonly content: string;
  /** Absent when the theme has nothing to say about it. */
  readonly color?: string;
  readonly italic?: boolean;
  readonly bold?: boolean;
}

/** One rendered line. Empty lines come back as an empty token list. */
export type CodeLine = readonly CodeToken[];

/** Shiki's font style bitmask. */
const ITALIC = 1;
const BOLD = 2;

let highlighter: Promise<HighlighterCore> | null = null;

function core(): Promise<HighlighterCore> {
  highlighter ??= createHighlighterCore({
    themes: [import("@shikijs/themes/ayu-dark")],
    langs: [],
    // No WebAssembly: the JavaScript engine covers every grammar listed above and keeps
    // the panel's cold start honest.
    engine: createJavaScriptRegexEngine(),
  });
  return highlighter;
}

const loaded = new Set<string>();

/**
 * Highlights code, or answers null when it cannot.
 *
 * Null covers an unknown language and a grammar that failed to load. Both mean the same
 * thing to the caller: draw the code plainly. Highlighting is decoration, and decoration
 * that throws would take the message with it.
 */
export async function highlight(code: string, label: string): Promise<readonly CodeLine[] | null> {
  const grammar = grammarFor(label);
  if (grammar === null) return null;

  try {
    const shiki = await core();
    if (!loaded.has(grammar)) {
      await shiki.loadLanguage((await GRAMMARS[grammar]()) as never);
      loaded.add(grammar);
    }

    const { tokens } = shiki.codeToTokens(code, { lang: grammar, theme: THEME });
    return tokens.map((line) =>
      line.map((token) => {
        const style = token.fontStyle ?? 0;
        return {
          content: token.content,
          color: token.color,
          italic: (style & ITALIC) !== 0,
          bold: (style & BOLD) !== 0,
        };
      }),
    );
  } catch (error: unknown) {
    console.error(`[highlight] ${grammar} did not load`, error);
    return null;
  }
}
