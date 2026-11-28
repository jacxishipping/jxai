import React, { useState, useEffect } from 'react';
import {
  MessageSquare,
  Activity,
  Image as ImageIcon,
  Target,
  Settings,
  Cpu,
  Search,
  Plus,
  Sun,
  Moon
} from 'lucide-react';
import { ChatWorkspace } from './components/ChatWorkspace';
import { CortexAtlas } from './components/CortexAtlas';
import { ProfilerDashboard } from './components/ProfilerDashboard';
import { SystemOneWorkspace } from './components/SystemOneWorkspace';
import { ImageWorkspace } from './components/ImageWorkspace';
import { SettingsModal } from './components/SettingsModal';
import {
  EngineHealth,
  SupportedLanguage,
  SamplerSettings,
  ChatMessage,
  ChatSessionMeta
} from './types';
import { translations } from './utils/i18n';
import { apiFetch } from './utils/api';
import { allocateSessionCacheSlot } from './utils/chatSlots.js';
import { loadChatState, MESSAGES_STORAGE_KEY, SESSIONS_STORAGE_KEY } from './utils/chatPersistence.js';
import { getBrowserStorage, writeStoredJson } from './utils/safeStorage.js';

const DEFAULT_SAMPLER: SamplerSettings = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  repetition_penalty: 1.1,
  max_tokens: 2048,
  speculative: false,
  draft_tokens: 2
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'chat' | 'atlas' | 'profiler' | 'systemone' | 'images'>('chat');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [language, setLanguage] = useState<SupportedLanguage>('en');
  const [systemPrompt, setSystemPrompt] = useState(
    'You are an expert AI assistant specializing in high-performance computing and local MoE streaming architectures.'
  );
  const [samplerSettings, setSamplerSettings] = useState<SamplerSettings>(DEFAULT_SAMPLER);

  const [initialChatState] = useState(() => loadChatState(getBrowserStorage()));
  const [sessions, setSessions] = useState<ChatSessionMeta[]>(initialChatState.sessions);
  const [messagesBySlot, setMessagesBySlot] = useState<Record<number, ChatMessage[]>>(initialChatState.messages);
  const [storageWarning, setStorageWarning] = useState(
    !initialChatState.sessionsWritable || !initialChatState.messagesWritable
  );
  const [cacheWarning, setCacheWarning] = useState('');

  const [currentSlot, setCurrentSlot] = useState(() => sessions[0]?.slotId ?? 0);
  const [health, setHealth] = useState<EngineHealth | null>(null);

  useEffect(() => {
    const storage = getBrowserStorage();
    const sessionsResult = initialChatState.sessionsWritable
      ? writeStoredJson(storage, SESSIONS_STORAGE_KEY, sessions, 512 * 1024)
      : { ok: false };
    const messagesResult = initialChatState.messagesWritable
      ? writeStoredJson(storage, MESSAGES_STORAGE_KEY, messagesBySlot)
      : { ok: false };
    setStorageWarning(!sessionsResult.ok || !messagesResult.ok);
  }, [sessions, messagesBySlot]);

  const ensureSessionCacheSlot = async (
    sessionId: number,
    sourceSessions: ChatSessionMeta[] = sessions
  ): Promise<number | null> => {
    const now = Date.now();
    let allocation;
    try {
      allocation = allocateSessionCacheSlot(sourceSessions, sessionId, now);
    } catch {
      setCacheWarning('Could not allocate a model cache slot for this chat.');
      return null;
    }
    setSessions(allocation.sessions);

    if (allocation.needsReset) {
      try {
        const response = await apiFetch('/v1/slots/clear', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ slot_id: allocation.cacheSlot })
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        setSessions(previous => previous.map(session => session.slotId === sessionId
          ? { ...session, cacheNeedsReset: false }
          : session));
      } catch {
        setCacheWarning('Could not reset the model cache slot. Check the engine connection and API key, then select this chat again.');
        return null;
      }
    }
    setCacheWarning('');
    return allocation.cacheSlot;
  };

  const selectSession = async (sessionId: number, sourceSessions: ChatSessionMeta[] = sessions) => {
    const cacheSlot = await ensureSessionCacheSlot(sessionId, sourceSessions);
    if (cacheSlot === null) return;
    setCurrentSlot(sessionId);
  };

  const handleNewChat = async () => {
    const nextSlot = sessions.reduce((mx, s) => Math.max(mx, s.slotId), currentSlot) + 1;
    const created = { slotId: nextSlot, title: `Session #${nextSlot}`, updatedAt: Date.now() };
    const nextSessions = [created, ...sessions];
    setSessions(nextSessions);
    const cacheSlot = await ensureSessionCacheSlot(nextSlot, nextSessions);
    if (cacheSlot === null) return;
    setCurrentSlot(nextSlot);
    setActiveTab('chat');
  };

  const t = translations[language] || translations.en;

  const fetchHealth = async () => {
    try {
      const res = await apiFetch('/health');
      if (res.ok) {
        const data = await res.json();
        setHealth(data);
      }
    } catch {
      // Engine unreachable: leave health null so the UI shows the
      // disconnected state. Never invent telemetry — a fake "ok" health
      // object here used to present fabricated model/hardware numbers
      // as if the engine were running.
      setHealth(null);
    }
  };

  useEffect(() => {
    fetchHealth();
    apiFetch('/v1/config')
      .then(r => (r.ok ? r.json() : null))
      .then(cfg => {
        if (cfg) {
          setSamplerSettings(prev => ({
            ...prev,
            temperature: typeof cfg.temperature === 'number' ? cfg.temperature : prev.temperature,
            top_p: typeof cfg.top_p === 'number' ? cfg.top_p : prev.top_p,
            draft_tokens: typeof cfg.speculative_draft_tokens === 'number' ? cfg.speculative_draft_tokens : prev.draft_tokens
          }));
        }
      })
      .catch(() => {});
    const timer = setInterval(fetchHealth, 3000);
    return () => clearInterval(timer);
  }, []);

  // Global Keyboard Shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Ctrl/Cmd + K: Open conversation search dialog
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setIsSearchOpen(prev => !prev);
      }
      // Ctrl/Cmd + N: Create new chat (advances slot)
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') {
        e.preventDefault();
        handleNewChat();
      }
      // Ctrl/Cmd + Shift + L: Toggle Light / Dark theme
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'l') {
        e.preventDefault();
        setTheme(prev => (prev === 'dark' ? 'light' : 'dark'));
      }
      // Esc: Close open modal/dialogs
      if (e.key === 'Escape') {
        setIsSettingsOpen(false);
        setIsSearchOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const qLower = searchQuery.toLowerCase().trim();
  const matchedMessages = qLower
    ? sessions.flatMap(sess => {
        const msgs = messagesBySlot[sess.slotId] || [];
        const sessionMatches = sess.title.toLowerCase().includes(qLower);
        const matchingMsgs = msgs.filter(
          m => m.id !== 'welcome' && m.content.toLowerCase().includes(qLower)
        );
        if (matchingMsgs.length > 0) {
          return matchingMsgs.slice(0, 3).map(m => ({
            id: `msg-${sess.slotId}-${m.id}`,
            title: `${sess.title}: ${m.content.slice(0, 72).replace(/\n/g, ' ')}...`,
            tab: 'chat' as const,
            slotId: sess.slotId
          }));
        }
        if (sessionMatches) {
          return [{ id: `sess-${sess.slotId}`, title: sess.title, tab: 'chat' as const, slotId: sess.slotId }];
        }
        return [];
      })
    : [];

  const workspaceResults = [
    { id: 'w1', title: 'Chat Workspace', tab: 'chat' as const, slotId: undefined as number | undefined },
    { id: 'w2', title: 'Interactive 3D Cortex Atlas', tab: 'atlas' as const, slotId: undefined as number | undefined },
    { id: 'w3', title: 'Latency Profiler & Overlapped I/O', tab: 'profiler' as const, slotId: undefined as number | undefined },
    { id: 'w4', title: 'System One Decision Engine', tab: 'systemone' as const, slotId: undefined as number | undefined },
    { id: 'w5', title: 'Neural Latent Image Synthesis', tab: 'images' as const, slotId: undefined as number | undefined }
  ].filter(item => !qLower || item.title.toLowerCase().includes(qLower));

  const searchResults = [...matchedMessages, ...workspaceResults];

  return (
    <div
      className={`flex h-screen w-screen select-none overflow-hidden ${
        theme === 'dark' ? 'bg-[#070a12] text-slate-100' : 'theme-light bg-slate-100 text-slate-900'
      }`}
    >
      {(storageWarning || cacheWarning) && (
        <div role="status" className="fixed top-3 left-1/2 -translate-x-1/2 z-[100] max-w-[min(90vw,48rem)] rounded-lg border border-amber-500/40 bg-slate-950 px-4 py-2 text-xs text-amber-200 shadow-xl">
          {cacheWarning || 'Chat history storage is unavailable, invalid, or full. Export important conversations before closing this page.'}
        </div>
      )}
      {/* Primary Left Navigation Rail */}
      <div
        className={`w-16 h-full flex flex-col items-center justify-between py-5 border-r z-20 ${
          theme === 'dark'
            ? 'border-slate-800/80 bg-slate-950/60'
            : 'border-slate-300 bg-white shadow-sm'
        }`}
      >
        <div className="flex flex-col items-center space-y-6">
          {/* Logo */}
          <div className="w-10 h-10 rounded-2xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <Cpu className="w-5 h-5 text-white" />
          </div>

          {/* New Chat Button */}
          <button
            onClick={handleNewChat}
            className="w-10 h-10 rounded-xl bg-blue-600/20 hover:bg-blue-600/30 text-blue-400 flex items-center justify-center transition-all border border-blue-500/30"
            title={`${t.newChat} (Ctrl+N)`}
          >
            <Plus className="w-5 h-5" />
          </button>

          {/* Quick Search */}
          <button
            onClick={() => setIsSearchOpen(true)}
            className="w-10 h-10 rounded-xl bg-slate-800/40 hover:bg-slate-800 text-slate-400 hover:text-slate-200 flex items-center justify-center transition-all"
            title={`${t.searchDialogTitle} (Ctrl+K)`}
          >
            <Search className="w-4 h-4" />
          </button>

          {/* Workspaces */}
          <div className="flex flex-col items-center space-y-2">
            <button
              onClick={() => setActiveTab('chat')}
              className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all duration-200 ${
                activeTab === 'chat'
                  ? 'bg-blue-600 text-white shadow-lg shadow-blue-600/30'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
              title={t.chatTitle}
            >
              <MessageSquare className="w-5 h-5" />
            </button>

            <button
              onClick={() => setActiveTab('atlas')}
              className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all duration-200 ${
                activeTab === 'atlas'
                  ? 'bg-cyan-600 text-white shadow-lg shadow-cyan-600/30'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
              title={t.atlasTitle}
            >
              <Activity className="w-5 h-5" />
            </button>

            <button
              onClick={() => setActiveTab('profiler')}
              className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all duration-200 ${
                activeTab === 'profiler'
                  ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/30'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
              title={t.profilerTitle}
            >
              <Cpu className="w-5 h-5" />
            </button>

            <button
              onClick={() => setActiveTab('systemone')}
              className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all duration-200 ${
                activeTab === 'systemone'
                  ? 'bg-purple-600 text-white shadow-lg shadow-purple-600/30'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
              title={t.systemOneTitle}
            >
              <Target className="w-5 h-5" />
            </button>

            <button
              onClick={() => setActiveTab('images')}
              className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all duration-200 ${
                activeTab === 'images'
                  ? 'bg-pink-600 text-white shadow-lg shadow-pink-600/30'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
              }`}
              title={t.imageTitle}
            >
              <ImageIcon className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Bottom Actions: Theme Toggle & Settings */}
        <div className="flex flex-col items-center space-y-3">
          <button
            onClick={() => setTheme(prev => (prev === 'dark' ? 'light' : 'dark'))}
            className="w-10 h-10 rounded-xl text-slate-400 hover:bg-slate-800 hover:text-slate-200 flex items-center justify-center transition-colors"
            title={`${t.toggleTheme} (Ctrl+Shift+L)`}
          >
            {theme === 'dark' ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-indigo-500" />}
          </button>

          <button
            onClick={() => setIsSettingsOpen(true)}
            className="w-10 h-10 rounded-xl text-slate-400 hover:bg-slate-800 hover:text-slate-200 flex items-center justify-center transition-colors"
            title={t.settingsTitle}
          >
            <Settings className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Main Content Area */}
      <div className="flex-1 h-full overflow-hidden relative">
        {activeTab === 'chat' && (
          <ChatWorkspace
            health={health}
            t={t}
            currentSlot={currentSlot}
            onSelectSlot={selectSession}
            onNewChat={handleNewChat}
            sessions={sessions}
            setSessions={setSessions}
            ensureSessionCacheSlot={ensureSessionCacheSlot}
            messagesBySlot={messagesBySlot}
            setMessagesBySlot={setMessagesBySlot}
            systemPrompt={systemPrompt}
            samplerSettings={samplerSettings}
            onRefreshHealth={fetchHealth}
          />
        )}
        {activeTab === 'atlas' && <CortexAtlas t={t} />}
        {activeTab === 'profiler' && <ProfilerDashboard health={health} t={t} />}
        {activeTab === 'systemone' && <SystemOneWorkspace t={t} />}
        {activeTab === 'images' && <ImageWorkspace t={t} />}
      </div>

      {/* Settings Modal */}
      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        health={health}
        language={language}
        onSelectLanguage={setLanguage}
        t={t}
        systemPrompt={systemPrompt}
        onSaveSystemPrompt={setSystemPrompt}
        samplerSettings={samplerSettings}
        onSaveSamplerSettings={setSamplerSettings}
      />

      {/* Ctrl+K Conversation Search Dialog */}
      {isSearchOpen && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-start justify-center pt-24 p-6">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-lg p-5 shadow-2xl space-y-4">
            <div className="flex items-center space-x-3 border-b border-slate-800 pb-3">
              <Search className="w-5 h-5 text-blue-400" />
              <input
                type="text"
                autoFocus
                value={searchQuery}
                onChange={e => setSearchQuery(e.target.value)}
                placeholder={t.searchPlaceholder}
                className="w-full bg-transparent text-sm text-slate-100 placeholder-slate-500 focus:outline-none font-sans"
              />
              <span className="text-xs font-mono text-slate-500 px-1.5 py-0.5 rounded border border-slate-800">
                Esc
              </span>
            </div>

            <div className="space-y-1.5 max-h-64 overflow-y-auto">
              {searchResults.length > 0 ? (
                searchResults.map(item => (
                  <button
                    key={item.id}
                    onClick={() => {
                      if (item.slotId !== undefined) void selectSession(item.slotId);
                      setActiveTab(item.tab);
                      setIsSearchOpen(false);
                    }}
                    className="w-full px-3.5 py-2.5 rounded-xl text-left text-xs font-mono text-slate-300 hover:bg-slate-800 hover:text-white transition-colors flex items-center justify-between"
                  >
                    <span className="truncate pr-3">{item.title}</span>
                    <span className="text-[10px] uppercase text-slate-500 shrink-0">{item.tab}</span>
                  </button>
                ))
              ) : (
                <div className="text-center py-6 text-xs text-slate-500 font-mono">
                  No matching sessions or commands found.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
