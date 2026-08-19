import type { Element, ElementContent } from "hast";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { CodeBlock } from "./CodeBlock";

/**
 * Markdown written by a model, rendered as React.
 *
 * Two things are load-bearing here. Raw HTML is not enabled -- `rehype-raw` is
 * deliberately absent, so a `<script>` or an `onerror=` in an answer is text, not markup,
 * and there is no `dangerouslySetInnerHTML` anywhere in this app to give it a way in.
 *
 * And remote images are not fetched. A markdown image in an answer would otherwise make
 * the panel request a URL the model chose, which is a tracking pixel with extra steps and
 * a way to learn that someone read a particular answer. The alt text and the address are
 * shown instead.
 *
 * The styling is set here rather than through a prose plugin because the panel is a narrow
 * column: the spacing between a paragraph and the list under it matters more at 380px than
 * any typographic scale does.
 */

/** Which schemes a link may even claim to be. */
const SAFE_SCHEMES = new Set(["http:", "https:", "mailto:"]);

function safeHref(href: string | undefined): string | null {
  if (href === undefined || href === "") return null;
  try {
    return SAFE_SCHEMES.has(new URL(href).protocol) ? href : null;
  } catch {
    // Relative or malformed. Nothing in a chat answer legitimately links to a path
    // inside the panel, so there is nothing to resolve it against.
    return null;
  }
}

/** Pulls the text out of a fenced block's `<code>` node. */
function textOf(node: ElementContent): string {
  if (node.type === "text") return node.value;
  if (node.type === "element") return node.children.map(textOf).join("");
  return "";
}

function labelOf(node: Element): string {
  const raw = node.properties?.className;
  const names = Array.isArray(raw) ? raw.join(" ") : String(raw ?? "");
  return /language-([\w+#.-]+)/.exec(names)?.[1] ?? "";
}

const COMPONENTS: Components = {
  p: ({ children }) => <p className="my-2 first:mt-0 last:mb-0">{children}</p>,

  /**
   * Fenced code is intercepted here rather than at `code`.
   *
   * An unlabelled fence carries no class name, so it is indistinguishable from inline
   * code one level down. The `pre` wrapper is the only place the difference is certain.
   */
  pre: ({ node, children }) => {
    const inner = node?.children?.[0];
    if (inner?.type === "element" && inner.tagName === "code") {
      return (
        <CodeBlock code={inner.children.map(textOf).join("").replace(/\n$/, "")} label={labelOf(inner)} />
      );
    }
    return <pre className="my-2 overflow-x-auto font-mono text-[12px]">{children}</pre>;
  },

  code: ({ children }) => (
    <code className="rounded border border-line/60 bg-sunken px-1 py-px font-mono text-[0.92em] text-ink-dim">
      {children}
    </code>
  ),

  a: ({ href, children }) => {
    const safe = safeHref(href);
    if (safe === null) return <span className="text-ink-dim">{children}</span>;
    return (
      // Not navigable yet: opening a URL belongs to the main process, and that channel
      // arrives with web search, where citations make it worth having. Until then the
      // address is at least readable rather than silently swallowed.
      <span
        title={safe}
        className="cursor-help text-signal underline decoration-signal-dim decoration-from-font underline-offset-2"
      >
        {children}
      </span>
    );
  },

  h1: ({ children }) => (
    <h1 className="mt-4 mb-1.5 text-[15px] leading-tight font-semibold first:mt-0">{children}</h1>
  ),
  h2: ({ children }) => (
    <h2 className="mt-4 mb-1.5 text-[14px] leading-tight font-semibold first:mt-0">{children}</h2>
  ),
  h3: ({ children }) => (
    <h3 className="mt-3 mb-1 text-[13px] leading-tight font-semibold first:mt-0">{children}</h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-3 mb-1 font-mono text-[11px] tracking-[0.06em] text-ink-dim uppercase first:mt-0">
      {children}
    </h4>
  ),

  ul: ({ children }) => <ul className="my-2 space-y-1 pl-4 [&_ul]:my-1">{children}</ul>,
  ol: ({ children }) => <ol className="my-2 list-decimal space-y-1 pl-5">{children}</ol>,
  li: ({ children }) => (
    <li className="marker:text-muted [ul>&]:list-[square] [ul>&]:marker:text-line-strong">
      {children}
    </li>
  ),

  blockquote: ({ children }) => (
    <blockquote className="my-2 border-l border-line-strong pl-2.5 text-ink-dim">
      {children}
    </blockquote>
  ),

  hr: () => <hr className="my-3 border-line" />,

  strong: ({ children }) => <strong className="font-semibold text-ink">{children}</strong>,
  em: ({ children }) => <em className="italic">{children}</em>,

  table: ({ children }) => (
    <div className="my-2.5 overflow-x-auto rounded border border-line">
      <table className="w-full border-collapse text-[12px]">{children}</table>
    </div>
  ),
  th: ({ children }) => (
    <th className="border-b border-line bg-sunken px-2 py-1 text-left font-mono text-[10px] tracking-[0.06em] text-muted uppercase">
      {children}
    </th>
  ),
  td: ({ children }) => <td className="border-b border-line/60 px-2 py-1 align-top">{children}</td>,

  img: ({ src, alt }) => (
    // Never fetched. See the note at the top of the file.
    <span className="my-1.5 flex flex-col gap-0.5 rounded border border-dashed border-line px-2 py-1.5">
      <span className="font-mono text-[10px] tracking-[0.06em] text-muted uppercase">
        image not loaded
      </span>
      <span className="text-ink-dim">{alt === "" || alt === undefined ? "no description" : alt}</span>
      <span className="truncate font-mono text-[10px] text-muted">{String(src ?? "")}</span>
    </span>
  ),
};

interface MarkdownProps {
  readonly children: string;
}

export function Markdown({ children }: MarkdownProps) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={COMPONENTS}>
      {children}
    </ReactMarkdown>
  );
}
