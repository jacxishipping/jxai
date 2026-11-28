export const ENGINE_CHAT_SLOT_COUNT: 64;

export function normalizeSessionCacheSlots(sessions: ChatSessionCacheMeta[], slotCount?: number): ChatSessionCacheMeta[];

export function allocateSessionCacheSlot(
  sessions: ChatSessionCacheMeta[],
  sessionId: number,
  now?: number,
  slotCount?: number
): {
  sessions: ChatSessionCacheMeta[];
  cacheSlot: number;
  evictedSessionId: number | null;
  evictedCacheSlot: number | null;
  needsReset: boolean;
};

export interface ChatSessionCacheMeta {
  slotId: number;
  title: string;
  updatedAt: number;
  cacheSlot?: number;
  cacheNeedsReset?: boolean;
  lastCacheAccess?: number;
}
