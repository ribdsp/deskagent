/**
 * How long ago something happened, in as few characters as possible.
 *
 * The history list is a narrow column of titles, and a full timestamp on every row would
 * take space the title needs to say anything useful. Precision is not the point: what
 * matters is "this morning" versus "last week".
 */

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
/** Past a week, a count of days stops meaning anything and a date says more. */
const RECENT_DAYS = 7;

export function relativeTime(when: Date, now: Date = new Date()): string {
  const elapsed = now.getTime() - when.getTime();
  // Also covers a negative elapsed time. A row stamped in the future means the clock
  // moved, not that anything is scheduled.
  if (elapsed < MINUTE) return "now";
  if (elapsed < HOUR) return `${Math.floor(elapsed / MINUTE)}m`;
  if (elapsed < DAY) return `${Math.floor(elapsed / HOUR)}h`;
  if (elapsed < RECENT_DAYS * DAY) return `${Math.floor(elapsed / DAY)}d`;
  return when.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
