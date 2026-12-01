export const MAX_STORED_JSON_CHARS = 4 * 1024 * 1024;

export function readStoredJsonResult(storage, key, fallback, validate = () => true) {
  try {
    if (!storage) return { value: fallback, ok: false, reason: 'unavailable' };
    const raw = storage.getItem(key);
    if (raw === null) return { value: fallback, ok: true, reason: null };
    if (raw.length > MAX_STORED_JSON_CHARS) return { value: fallback, ok: false, reason: 'too_large' };
    const value = JSON.parse(raw);
    return validate(value)
      ? { value, ok: true, reason: null }
      : { value: fallback, ok: false, reason: 'invalid' };
  } catch {
    return { value: fallback, ok: false, reason: 'invalid' };
  }
}

export function readStoredJson(storage, key, fallback, validate = () => true) {
  return readStoredJsonResult(storage, key, fallback, validate).value;
}

export function writeStoredJson(storage, key, value, maxChars = MAX_STORED_JSON_CHARS) {
  try {
    if (!storage) return { ok: false, reason: 'unavailable' };
    const serialized = JSON.stringify(value);
    if (serialized.length > maxChars) return { ok: false, reason: 'too_large' };
    storage.setItem(key, serialized);
    return { ok: true, reason: null };
  } catch {
    return { ok: false, reason: 'write_failed' };
  }
}

export function getBrowserStorage() {
  try {
    return globalThis.localStorage;
  } catch {
    return null;
  }
}
