/** Formatting helpers matching ui/wizard_panel.py. */

export function formatDistanceLabel(offset) {
  const n = Math.trunc(Number(offset) || 0);
  if (n === 0) return "Fixed (X)";
  if (n > 0) return `Closer (+${n})`;
  return `Farther (${n})`;
}

export function formatSigned(val) {
  const n = Number(val) || 0;
  return (n >= 0 ? "+" : "") + n.toFixed(2);
}
