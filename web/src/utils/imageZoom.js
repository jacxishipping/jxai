export function clampImageZoom(value) {
  if (!Number.isFinite(value)) return 1;
  return Math.max(1, Math.min(3, Number(value.toFixed(1))));
}
