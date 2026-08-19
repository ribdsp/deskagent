/**
 * Deep merge for configuration layers: defaults, then profile, then environment.
 *
 * Kept separate from the loader and free of I/O so precedence is testable on its
 * own -- precedence bugs are the kind that only show up as "why is it still using
 * the default model" three phases later.
 */

export type Plain = { [key: string]: unknown };

function isPlainObject(value: unknown): value is Plain {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * `override` wins, key by key, recursing into nested objects.
 *
 * Two deliberate rules:
 *
 * - **Arrays replace, they do not concatenate.** A profile that sets
 *   `permission.fileRoots` means *these* roots, not these plus whatever the
 *   defaults had. Concatenating would make it impossible to narrow a list.
 * - **`undefined` does not override, `null` does.** A key absent from a YAML file
 *   parses to undefined and should leave the lower layer alone; a key written as
 *   `image: null` is someone saying explicitly that there is no image model.
 */
export function deepMerge<T extends Plain>(base: T, override: Plain): T {
  const merged: Plain = { ...base };

  for (const [key, value] of Object.entries(override)) {
    if (value === undefined) continue;

    const existing = merged[key];
    merged[key] =
      isPlainObject(value) && isPlainObject(existing) ? deepMerge(existing, value) : value;
  }

  return merged as T;
}

/** Left to right, each layer overriding the ones before it. */
export function mergeLayers<T extends Plain>(base: T, ...layers: readonly Plain[]): T {
  return layers.reduce<T>((accumulated, layer) => deepMerge(accumulated, layer), base);
}
