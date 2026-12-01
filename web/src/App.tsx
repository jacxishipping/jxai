import React, { useState, useEffect, useRef } from 'react';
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
  Moon,
  Gauge,
  Command,
  X,
  ChevronRight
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
import { loadChatState, MESSAGES_STORAGE_KEY, SESSIONS_STORAGE_KEY, parseChatExport } from './utils/chatPersistence.js';
import { getBrowserStorage, readStoredJson, writeStoredJson } from './utils/safeStorage.js';

type AppTab = 'chat' | 'atlas' | 'profiler' | 'systemone' | 'images';

interface PaletteResult {
  id: string;
  title: string;
  detail: string;
  tab?: AppTab;
  slotId?: number;
  run?: () => void;
}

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
  const [activeTab, setActiveTab] = useState<AppTab>('chat');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [paletteIndex, setPaletteIndex] = useState(0);
  const paletteInputRef = useRef<HTMLInputElement>(null);
  const [theme, setTheme] = useState<'dark' | 'light'>(() =>
    readStoredJson(getBrowserStorage(), 'jxai_theme', 'light', value => value === 'light' || value === 'dark')
  );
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

  useEffect(() => {
    writeStoredJson(getBrowserStorage(), 'jxai_theme', theme, 32);
  }, [theme]);

  const ensureSessionCacheSlot = async (
    sessionId: number,
    sourceSessions: ChatSessionMeta[] = sessions
  ): Promise<number | null> => {
    const now = Date.now();
    let allocation;
    try {
      allocation = allocateSessionCacheSlot(sourceSessions, sessionId, now, health?.runtime_limits?.active_slots ?? 64);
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

  const handleImportChat = async (value: unknown) => {
    const imported = parseChatExport(value);
    if (!imported) {
      setCacheWarning('That file is not a valid JXAI conversation export (maximum 1,000 messages and 5 MB).');
      return;
    }
    const nextSlot = sessions.reduce((max, session) => Math.max(max, session.slotId), -1) + 1;
    const created = { slotId: nextSlot, title: imported.title, updatedAt: Date.now(), cacheNeedsReset: true };
    const nextSessions = [created, ...sessions];
    setSessions(nextSessions);
    setMessagesBySlot(previous => ({ ...previous, [nextSlot]: imported.messages }));
    setActiveTab('chat');
    await selectSession(nextSlot, nextSessions);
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
      // Ctrl/Cmd + K opens the searchable command palette.
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchQuery('');
        setPaletteIndex(0);
        setIsSearchOpen(prev => !prev);
      }
      // Ctrl/Cmd + N: Create new chat (advances slot)
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'n') {
        e.preventDefault();
        void handleNewChat();
      }
      if ((e.ctrlKey || e.metaKey) && e.key === ',') {
        e.preventDefault();
        setIsSettingsOpen(true);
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
  }, [handleNewChat]);

  const qLower = searchQuery.toLowerCase().trim();
  const matchedMessages = qLower
    ? sessions.flatMap(sess => {
        const msgs = messagesBySlot[sess.slotId] || [];
        const sessionMatches = sess.title.toLowerCase().includes(qLower);
        const matchingMsgs = msgs.filter(m => m.id !== 'welcome' &&
          (m.content.toLowerCase().includes(qLower) || (m.reasoning_content || '').toLowerCase().includes(qLower)));
        if (matchingMsgs.length > 0) {
          return matchingMsgs.slice(0, 3).map(m => ({
            id: `msg-${sess.slotId}-${m.id}`,
            title: `${sess.title}: ${m.content.slice(0, 72).replace(/\n/g, ' ')}...`,
            detail: 'Conversation',
            tab: 'chat' as const,
            slotId: sess.slotId
          }));
        }
        if (sessionMatches) {
          return [{ id: `sess-${sess.slotId}`, title: sess.title, detail: 'Conversation', tab: 'chat' as const, slotId: sess.slotId }];
        }
        return [];
      })
    : [];

  const workspaceItems = [
    { id: 'chat', title: t.chatTitle, short: 'Chat', icon: MessageSquare },
    { id: 'atlas', title: t.atlasTitle, short: 'Atlas', icon: Activity },
    { id: 'profiler', title: t.profilerTitle, short: 'Profiler', icon: Gauge },
    { id: 'systemone', title: t.systemOneTitle, short: 'Decide', icon: Target },
    { id: 'images', title: t.imageTitle, short: 'Images', icon: ImageIcon }
  ] as const;
  const workspaceResults: PaletteResult[] = workspaceItems
    .filter(item => !qLower || item.title.toLowerCase().includes(qLower) || item.short.toLowerCase().includes(qLower))
    .map(item => ({ id: `workspace-${item.id}`, title: item.title, detail: 'Workspace', tab: item.id }));
  const commandResults: PaletteResult[] = [
    { id: 'new-chat', title: 'New conversation', detail: 'Create a chat · Ctrl+N', run: () => { void handleNewChat(); } },
    { id: 'settings', title: 'Open settings', detail: 'Engine, sampler and appearance · Ctrl+,', run: () => setIsSettingsOpen(true) },
    { id: 'theme', title: `Switch to ${theme === 'dark' ? 'light' : 'dark'} appearance`, detail: 'Toggle appearance · Ctrl+Shift+L', run: () => setTheme(theme === 'dark' ? 'light' : 'dark') }
  ].filter(item => !qLower || `${item.title} ${item.detail}`.toLowerCase().includes(qLower));
  const searchResults: PaletteResult[] = [...matchedMessages, ...workspaceResults, ...commandResults];

  useEffect(() => {
    if (paletteIndex >= searchResults.length) setPaletteIndex(Math.max(0, searchResults.length - 1));
  }, [paletteIndex, searchResults.length]);

  useEffect(() => {
    if (isSearchOpen) {
      setPaletteIndex(0);
      requestAnimationFrame(() => paletteInputRef.current?.focus());
    }
  }, [isSearchOpen]);

  return (
    <div
      className={`jxai-app theme-${theme} ${theme === 'dark' ? 'jxai-dark' : 'jxai-light'}`}
    >
      {(storageWarning || cacheWarning) && (
        <div role="status" className="jxai-status-banner">
          {cacheWarning || 'Chat history storage is unavailable, invalid, or full. Export important conversations before closing this page.'}
        </div>
      )}
      <aside className="jxai-sidebar">
        <div className="jxai-sidebar-brand">
          <span className="jxai-brand-mark"><Cpu size={19} aria-hidden="true" /></span>
          <span className="jxai-brand-copy"><strong>JXAI</strong><small>LOCAL INFERENCE</small></span>
        </div>

        <button className="jxai-new-chat" onClick={() => void handleNewChat()}>
          <Plus size={16} aria-hidden="true" /><span>{t.newChat}</span><kbd>Ctrl N</kbd>
        </button>
        <button
          className="jxai-search-trigger"
          onClick={() => { setSearchQuery(''); setPaletteIndex(0); setIsSearchOpen(true); }}
          aria-label={`${t.searchDialogTitle}, Ctrl K`}
        >
          <Search size={16} aria-hidden="true" /><span>Search anything</span><kbd>Ctrl K</kbd>
        </button>

        <div className="jxai-sidebar-section-label">WORKSPACES</div>
        <nav className="jxai-workspace-nav" aria-label="Workspaces">
          {workspaceItems.map(({ id, title, short, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`jxai-nav-item ${activeTab === id ? 'is-active' : ''}`}
              onClick={() => setActiveTab(id)}
              aria-current={activeTab === id ? 'page' : undefined}
              title={title}
            >
              <Icon size={17} strokeWidth={1.8} aria-hidden="true" />
              <span>{title}</span>
              <span className="jxai-nav-short">{short}</span>
              {activeTab === id && <ChevronRight className="jxai-nav-current" size={14} aria-hidden="true" />}
            </button>
          ))}
        </nav>

        <div className="jxai-sidebar-footer">
          <div className="jxai-engine-status">
            <span className={`jxai-status-dot ${health?.status === 'ok' ? 'is-online' : ''}`} />
            <span>{health?.status === 'ok' ? 'Engine online' : 'Engine offline'}</span>
          </div>
          {health?.model_name && <div className="jxai-model-caption" title={health.model_name}>{health.model_name}</div>}
          <div className="jxai-sidebar-actions">
            <button className="jxai-icon-button" onClick={() => setTheme(prev => prev === 'dark' ? 'light' : 'dark')} title={`${t.toggleTheme} (Ctrl+Shift+L)`} aria-label={t.toggleTheme}>
              {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <button className="jxai-icon-button" onClick={() => setIsSettingsOpen(true)} title={`${t.settingsTitle} (Ctrl+,)`} aria-label={t.settingsTitle}>
              <Settings size={17} />
            </button>
            <span className="jxai-local-badge">LOCAL</span>
          </div>
        </div>
      </aside>

      <header className="jxai-mobile-header">
        <div className="jxai-mobile-title">
          <span className="jxai-brand-mark"><Cpu size={17} aria-hidden="true" /></span>
          <span><strong>{workspaceItems.find(item => item.id === activeTab)?.short}</strong><small>{health?.status === 'ok' ? 'Engine online' : 'Engine offline'}</small></span>
        </div>
        <div className="jxai-mobile-actions">
          <button className="jxai-icon-button" onClick={() => { setSearchQuery(''); setPaletteIndex(0); setIsSearchOpen(true); }} aria-label="Search and commands"><Search size={18} /></button>
          <button className="jxai-icon-button" onClick={() => setTheme(prev => prev === 'dark' ? 'light' : 'dark')} aria-label={t.toggleTheme}>{theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}</button>
          <button className="jxai-icon-button" onClick={() => setIsSettingsOpen(true)} aria-label={t.settingsTitle}><Settings size={18} /></button>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="jxai-app-main">
        {activeTab === 'chat' && (
          <ChatWorkspace
            health={health}
            t={t}
            currentSlot={currentSlot}
            onSelectSlot={selectSession}
            onNewChat={handleNewChat}
            onImportChat={handleImportChat}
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
      </main>

      <nav className="jxai-mobile-nav" aria-label="Primary navigation">
        {workspaceItems.map(({ id, short, icon: Icon }) => (
          <button
            key={id}
            type="button"
            className={`jxai-mobile-nav-item ${activeTab === id ? 'is-active' : ''}`}
            onClick={() => setActiveTab(id)}
            aria-current={activeTab === id ? 'page' : undefined}
            aria-label={workspaceItems.find(item => item.id === id)?.title}
          >
            <Icon size={19} strokeWidth={1.8} aria-hidden="true" />
            <span>{short}</span>
          </button>
        ))}
      </nav>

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

      {/* Search and command palette */}
      {isSearchOpen && (
        <div className="jxai-palette-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setIsSearchOpen(false); }}>
          <div className="jxai-palette" role="dialog" aria-modal="true" aria-label="Search and commands">
            <div className="jxai-palette-search">
              <Search size={19} aria-hidden="true" />
              <input
                ref={paletteInputRef}
                type="text"
                value={searchQuery}
                onChange={e => setSearchQuery(e.target.value)}
                onKeyDown={event => {
                  if (event.key === 'ArrowDown') {
                    event.preventDefault();
                    setPaletteIndex(index => Math.min(index + 1, searchResults.length - 1));
                  } else if (event.key === 'ArrowUp') {
                    event.preventDefault();
                    setPaletteIndex(index => Math.max(index - 1, 0));
                  } else if (event.key === 'Enter' && searchResults[paletteIndex]) {
                    event.preventDefault();
                    const item = searchResults[paletteIndex];
                    if (item.run) item.run();
                    else {
                      if (item.slotId !== undefined) void selectSession(item.slotId);
                      if (item.tab) setActiveTab(item.tab);
                    }
                    setIsSearchOpen(false);
                  }
                }}
                placeholder="Search conversations or run a command"
                aria-label="Search conversations, workspaces, and commands"
              />
              <button className="jxai-icon-button" onClick={() => setIsSearchOpen(false)} aria-label="Close search"><X size={17} /></button>
            </div>

            <div className="jxai-palette-list">
              {searchResults.length > 0 ? (
                searchResults.map((item, index) => (
                  <button
                    key={item.id}
                    id={`palette-result-${index}`}
                    type="button"
                    onMouseEnter={() => setPaletteIndex(index)}
                    onClick={() => {
                      if (item.slotId !== undefined) void selectSession(item.slotId);
                      if (item.run) item.run();
                      else if (item.tab) setActiveTab(item.tab);
                      setIsSearchOpen(false);
                    }}
                    className={`jxai-palette-result ${paletteIndex === index ? 'is-selected' : ''}`}
                    aria-selected={paletteIndex === index}
                  >
                    <span className="jxai-palette-result-icon">{item.tab ? <ChevronRight size={16} /> : <Command size={16} />}</span>
                    <span className="jxai-palette-result-copy"><strong>{item.title}</strong><small>{item.detail}</small></span>
                    {item.tab && <span className="jxai-palette-result-context">Workspace</span>}
                  </button>
                ))
              ) : (
                <p className="jxai-palette-empty">No matching conversations or commands.</p>
              )}
            </div>
            <footer className="jxai-palette-hints"><span><kbd>↑</kbd><kbd>↓</kbd> Navigate</span><span><kbd>Enter</kbd> Open</span><span><kbd>Esc</kbd> Close</span></footer>
          </div>
        </div>
      )}
    </div>
  );
};
