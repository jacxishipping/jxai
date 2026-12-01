import { normalizeSessionCacheSlots } from './chatSlots.js';
import { readStoredJsonResult } from './safeStorage.js';

export const SESSIONS_STORAGE_KEY = 'jxai_sessions_v1';
export const MESSAGES_STORAGE_KEY = 'jxai_messages_v1';

function isSession(value) {
  return value && Number.isSafeInteger(value.slotId) && value.slotId >= 0 &&
    typeof value.title === 'string' && Number.isFinite(value.updatedAt);
}

function isMessage(value) {
  return value && typeof value.id === 'string' &&
    ['user', 'assistant', 'system'].includes(value.role) &&
    typeof value.content === 'string' &&
    (value.reasoning_content === undefined || typeof value.reasoning_content === 'string');
}

export function parseChatExport(value) {
  if (!value || typeof value !== 'object' || !Array.isArray(value.messages) ||
      value.messages.length > 1000) return null;
  const messages = value.messages.filter(isMessage);
  if (messages.length !== value.messages.length || messages.length === 0) return null;
  return {
    title: typeof value.title === 'string' && value.title.trim()
      ? value.title.trim().slice(0, 120)
      : 'Imported conversation',
    messages
  };
}

export function loadChatState(storage, now = Date.now()) {
  const sessionsResult = readStoredJsonResult(storage, SESSIONS_STORAGE_KEY, null,
    value => Array.isArray(value) && value.every(isSession));
  const savedMessages = readStoredJsonResult(storage, MESSAGES_STORAGE_KEY, {},
    value => value !== null && typeof value === 'object' && !Array.isArray(value));
  const unique = sessionsResult.value
    ? [...new Map(sessionsResult.value.map(session => [session.slotId, session])).values()]
    : [];
  const sessions = unique.length > 0
    ? unique
    : [{ slotId: 0, title: 'Session #0', updatedAt: now, cacheSlot: 0, cacheNeedsReset: true }];
  const messages = {};
  for (const [sessionId, list] of Object.entries(savedMessages.value)) {
    if (!/^\d+$/.test(sessionId) || !Number.isSafeInteger(Number(sessionId)) || !Array.isArray(list)) continue;
    const valid = list.filter(isMessage).slice(-1000);
    if (valid.length) messages[sessionId] = valid;
  }
  return {
    sessions: normalizeSessionCacheSlots(sessions),
    messages,
    sessionsWritable: sessionsResult.ok,
    messagesWritable: savedMessages.ok
  };
}

export function loadChatSessions(storage, now = Date.now()) {
  return loadChatState(storage, now).sessions;
}

export function loadChatMessages(storage) {
  return loadChatState(storage).messages;
}
