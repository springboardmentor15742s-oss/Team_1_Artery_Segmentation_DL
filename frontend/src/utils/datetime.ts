function hasTimezone(value: string): boolean {
  return value.endsWith("Z") || /[+-]\d{2}:?\d{2}$/.test(value);
}

/** Parse API timestamps as UTC, including legacy timezone-less UTC values. */
export function parseTimestamp(value: string | null | undefined): Date | null {
  if (!value) return null;
  const input = hasTimezone(value) ? value : value + "Z";
  const parsed = new Date(input);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

export function formatLocalDate(value: string | null | undefined): string {
  return parseTimestamp(value)?.toLocaleDateString() ?? "Not available";
}

export function formatLocalDateTime(value: string | null | undefined): string {
  return parseTimestamp(value)?.toLocaleString() ?? "Not available";
}

export function timestampMillis(value: string | null | undefined): number {
  return parseTimestamp(value)?.getTime() ?? Number.NaN;
}
