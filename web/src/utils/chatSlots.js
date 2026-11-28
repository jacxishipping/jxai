export const ENGINE_CHAT_SLOT_COUNT = 64;

function isValidSlot(value, slotCount) {
  return Number.isInteger(value) && value >= 0 && value < slotCount;
}

/** Keep persisted slot assignments unique and give recent chats first access. */
export function normalizeSessionCacheSlots(sessions, slotCount = ENGINE_CHAT_SLOT_COUNT) {
  const used = new Set();
  const normalized = sessions.map(session => {
    const slot = session.cacheSlot;
    if (isValidSlot(slot, slotCount) && !used.has(slot)) {
      used.add(slot);
      return session;
    }
    const { cacheSlot: _cacheSlot, ...withoutSlot } = session;
    return withoutSlot;
  });

  const pending = normalized
    .map((session, index) => ({ session, index }))
    .filter(({ session }) => !isValidSlot(session.cacheSlot, slotCount))
    .sort((a, b) => (b.session.updatedAt || 0) - (a.session.updatedAt || 0));

  for (const { session, index } of pending) {
    let slot = 0;
    while (slot < slotCount && used.has(slot)) slot++;
    if (slot >= slotCount) break;
    used.add(slot);
    normalized[index] = {
      ...session,
      cacheSlot: slot,
      cacheNeedsReset: true,
      lastCacheAccess: session.updatedAt || 0
    };
  }
  return normalized;
}

/**
 * Assign a cache slot to a chat and evict the least recently used assignment
 * when all engine slots are occupied. Chat history remains in browser storage;
 * only the engine's acceleration cache is reassigned.
 */
export function allocateSessionCacheSlot(sessions, sessionId, now = Date.now(), slotCount = ENGINE_CHAT_SLOT_COUNT) {
  if (!Number.isSafeInteger(sessionId) || sessionId < 0) {
    throw new RangeError('Session ID must be a non-negative safe integer.');
  }
  if (!Number.isInteger(slotCount) || slotCount < 1) {
    throw new RangeError('Slot count must be a positive integer.');
  }

  const prepared = normalizeSessionCacheSlots(sessions, slotCount);
  const currentIndex = prepared.findIndex(session => session.slotId === sessionId);
  if (currentIndex < 0) throw new RangeError('Session does not exist.');

  const current = prepared[currentIndex];
  if (isValidSlot(current.cacheSlot, slotCount)) {
    const updated = [...prepared];
    updated[currentIndex] = { ...current, lastCacheAccess: now };
    return {
      sessions: updated,
      cacheSlot: current.cacheSlot,
      evictedSessionId: null,
      evictedCacheSlot: null,
      needsReset: current.cacheNeedsReset === true
    };
  }

  const used = new Set(prepared.map(session => session.cacheSlot).filter(slot => isValidSlot(slot, slotCount)));
  let cacheSlot = 0;
  while (cacheSlot < slotCount && used.has(cacheSlot)) cacheSlot++;

  let victim = null;
  if (cacheSlot >= slotCount) {
    const candidates = prepared
      .map((session, index) => ({ session, index }))
      .filter(({ session }) => session.slotId !== sessionId && isValidSlot(session.cacheSlot, slotCount))
      .sort((a, b) => {
        const aLast = a.session.lastCacheAccess ?? a.session.updatedAt ?? 0;
        const bLast = b.session.lastCacheAccess ?? b.session.updatedAt ?? 0;
        return aLast - bLast || a.session.slotId - b.session.slotId;
      });
    victim = candidates[0] || null;
    if (!victim) throw new RangeError('No cache slot can be allocated.');
    cacheSlot = victim.session.cacheSlot;
  }

  const updated = [...prepared];
  if (victim) {
    const { cacheSlot: _cacheSlot, ...withoutSlot } = updated[victim.index];
    updated[victim.index] = withoutSlot;
  }
  updated[currentIndex] = {
    ...updated[currentIndex],
    cacheSlot,
    cacheNeedsReset: true,
    lastCacheAccess: now
  };
  return {
    sessions: updated,
    cacheSlot,
    evictedSessionId: victim?.session.slotId ?? null,
    evictedCacheSlot: victim?.session.cacheSlot ?? null,
    needsReset: true
  };
}
