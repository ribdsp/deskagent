import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

/**
 * Joins class names, letting a later Tailwind utility win over an earlier one.
 *
 * Without the merge, a component that accepts a `className` cannot override a padding
 * its own base classes set -- both end up in the attribute and the cascade picks by
 * stylesheet order rather than by intent.
 */
export function cn(...inputs: readonly ClassValue[]): string {
  return twMerge(clsx(inputs));
}
