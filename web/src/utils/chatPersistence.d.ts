import type { ChatMessage, ChatSessionMeta } from '../types';

export const SESSIONS_STORAGE_KEY: string;
export function parseChatExport(value: unknown): { title: string; messages: ChatMessage[] } | null;
export const MESSAGES_STORAGE_KEY: string;
export function loadChatState(storage: Storage | null | undefined, now?: number): {
  sessions: ChatSessionMeta[];
  messages: Record<number, ChatMessage[]>;
  sessionsWritable: boolean;
  messagesWritable: boolean;
};
export function loadChatSessions(storage: Storage | null | undefined, now?: number): ChatSessionMeta[];
export function loadChatMessages(storage: Storage | null | undefined): Record<number, ChatMessage[]>;
