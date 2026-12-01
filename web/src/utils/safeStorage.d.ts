export const MAX_STORED_JSON_CHARS: number;

export function readStoredJson<T>(
  storage: Storage | null | undefined,
  key: string,
  fallback: T,
  validate?: (value: unknown) => boolean
): T;

export function readStoredJsonResult<T>(
  storage: Storage | null | undefined,
  key: string,
  fallback: T,
  validate?: (value: unknown) => boolean
): { value: T; ok: boolean; reason: 'unavailable' | 'too_large' | 'invalid' | null };

export function writeStoredJson(
  storage: Storage | null | undefined,
  key: string,
  value: unknown,
  maxChars?: number
): { ok: boolean; reason: 'unavailable' | 'too_large' | 'write_failed' | null };

export function getBrowserStorage(): Storage | null;
