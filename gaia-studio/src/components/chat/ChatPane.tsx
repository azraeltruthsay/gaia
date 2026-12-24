import React, { useEffect, useMemo, useRef, useState } from 'react';
import DOMPurify from 'dompurify';
import { marked } from 'marked';
import {
  Cpu,
  MessageSquarePlus,
  Mic,
  PanelLeft,
  Paperclip,
  Send,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import { useChatStore, type ChatMessage } from '@/stores/chatStore';
import { useLayoutStore } from '@/stores/layoutStore';
import { useTelemetryStore } from '@/stores/telemetryStore';

function renderMarkdownSafe(text: string): string {
  const html = marked.parse(text, { async: false }) as string;
  return DOMPurify.sanitize(html);
}

function formatClock(iso?: string): string {
  if (!iso) return '';
  try {
    return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

function timeAgo(iso?: string): string {
  if (!iso) return '';
  const secs = Math.floor((Date.now() - new Date(iso).getTime()) / 1000);
  if (secs < 60) return 'now';
  if (secs < 3600) return `${Math.floor(secs / 60)}m`;
  if (secs < 86400) return `${Math.floor(secs / 3600)}h`;
  return `${Math.floor(secs / 86400)}d`;
}

export const ChatPane: React.FC = () => {
  const conversations = useChatStore((s) => s.conversations);
  const activeId = useChatStore((s) => s.activeId);
  const sending = useChatStore((s) => s.sending);
  const restingGear = useChatStore((s) => s.restingGear);
  const gearBusy = useChatStore((s) => s.gearBusy);
  const createConversation = useChatStore((s) => s.createConversation);
  const switchConversation = useChatStore((s) => s.switchConversation);
  const deleteConversation = useChatStore((s) => s.deleteConversation);
  const setContextMode = useChatStore((s) => s.setContextMode);
  const joinContext = useChatStore((s) => s.joinContext);
  const addToPool = useChatStore((s) => s.addToPool);
  const clearHistory = useChatStore((s) => s.clearHistory);
  const sendMessage = useChatStore((s) => s.sendMessage);
  const stopReply = useChatStore((s) => s.stopReply);
  const [stopping, setStopping] = useState(false);
  useEffect(() => {
    if (!sending) setStopping(false);
  }, [sending]);
  const loadRestingGear = useChatStore((s) => s.loadRestingGear);
  const setRestingGear = useChatStore((s) => s.setRestingGear);

  const convSidebarOpen = useLayoutStore((s) => s.convSidebarOpen);
  const setConvSidebarOpen = useLayoutStore((s) => s.setConvSidebarOpen);
  const rightRailOpen = useLayoutStore((s) => s.rightRailOpen);
  const setRightRailOpen = useLayoutStore((s) => s.setRightRailOpen);

  const expression = useTelemetryStore((s) => s.expression);
  const inThink = useTelemetryStore((s) => s.inThink);

  const [input, setInput] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const [attachedImages, setAttachedImages] = useState<Array<{ id: number; file: File; name: string; preview: string }>>([]);
  const [attachedAudio, setAttachedAudio] = useState<{ file: File; name: string; durationLabel: string } | null>(null);
  const [recording, setRecording] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recordStartRef = useRef(0);
  const nextAttachId = useRef(1);

  const activeConv = conversations[activeId];
  const sortedConvs = useMemo(
    () => Object.values(conversations).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)),
    [conversations],
  );

  useEffect(() => {
    void loadRestingGear();
  }, [loadRestingGear]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeConv?.messages.length, activeConv?.messages[activeConv.messages.length - 1]?.text]);

  const addImageFiles = (files: FileList | File[]) => {
    for (const file of Array.from(files)) {
      if (!file.type.startsWith('image/')) continue;
      if (file.size > 10 * 1024 * 1024) continue;
      const reader = new FileReader();
      reader.onload = (e) => {
        setAttachedImages((prev) => [
          ...prev,
          { id: nextAttachId.current++, file, name: file.name, preview: String(e.target?.result || '') },
        ]);
      };
      reader.readAsDataURL(file);
    }
  };

  const toggleRecord = async () => {
    if (recording) {
      if (mediaRecRef.current && mediaRecRef.current.state !== 'inactive') {
        mediaRecRef.current.stop();
      }
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/wav'];
      const mime = candidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      mediaRecRef.current = rec;
      audioChunksRef.current = [];
      recordStartRef.current = Date.now();
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const sec = (Date.now() - recordStartRef.current) / 1000;
        const durationLabel = sec >= 60 ? `${Math.floor(sec / 60)}m${Math.round(sec % 60)}s` : `${sec.toFixed(1)}s`;
        const blob = new Blob(audioChunksRef.current, { type: rec.mimeType || 'audio/webm' });
        const ext = blob.type.includes('ogg') ? 'ogg' : blob.type.includes('wav') ? 'wav' : 'webm';
        const file = new File([blob], `recording-${Date.now()}.${ext}`, { type: blob.type });
        setAttachedAudio({ file, name: file.name, durationLabel });
        setRecording(false);
      };
      rec.start();
      setRecording(true);
    } catch {
      setRecording(false);
    }
  };

  const handleSend = async () => {
    if ((!input.trim() && attachedImages.length === 0 && !attachedAudio) || sending) return;
    const text = input;
    const imgs = attachedImages;
    const aud = attachedAudio;
    setInput('');
    setAttachedImages([]);
    setAttachedAudio(null);
    if (textareaRef.current) textareaRef.current.style.height = 'auto';
    await sendMessage(text, { images: imgs, audio: aud });
  };

  return (
    <div className="flex flex-1 min-w-0 h-full overflow-hidden">
      {/* Collapsible Conversation Drawer */}
      {convSidebarOpen && (
        <aside
          className="w-60 shrink-0 h-full flex flex-col border-r"
          style={{ background: 'var(--bg-elevated)', borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-center justify-between px-3 py-2.5 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
            <span className="text-xs font-semibold tracking-wide uppercase" style={{ color: 'var(--text-secondary)' }}>
              Conversations
            </span>
            <button
              type="button"
              onClick={() => createConversation()}
              className="flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium cursor-pointer"
              style={{ background: 'var(--accent-core)', color: '#060911' }}
            >
              <MessageSquarePlus className="w-3 h-3" />
              New
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-2 space-y-1">
            {sortedConvs.map((c) => {
              const active = c.id === activeId;
              return (
                <div
                  key={c.id}
                  onClick={() => switchConversation(c.id)}
                  className="group flex items-center gap-2 px-2.5 py-2 rounded-lg cursor-pointer text-xs transition-colors"
                  style={{
                    background: active ? 'var(--bg-hover)' : 'transparent',
                    border: `1px solid ${active ? 'var(--border-strong)' : 'transparent'}`,
                  }}
                >
                  <span className="truncate flex-1" style={{ color: active ? 'var(--text-primary)' : 'var(--text-secondary)' }}>
                    {c.title}
                  </span>
                  <span className="text-[10px] shrink-0" style={{ color: 'var(--text-muted)' }}>
                    {timeAgo(c.updatedAt)}
                  </span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      deleteConversation(c.id);
                    }}
                    className="opacity-0 group-hover:opacity-100 p-0.5 rounded hover:bg-white/10 cursor-pointer"
                    style={{ color: 'var(--text-muted)' }}
                    title="Delete conversation"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              );
            })}
          </div>

          {/* Context Pool & Resting Gear Controls */}
          {activeConv && (
            <div className="p-2.5 border-t space-y-2.5 text-[11px]" style={{ borderColor: 'var(--border-subtle)' }}>
              <div>
                <div className="text-[10px] uppercase tracking-wider mb-1" style={{ color: 'var(--text-muted)' }}>
                  Context Mode
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {(['isolated', 'pooled'] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setContextMode(activeConv.id, mode)}
                      className="py-1 rounded-md text-[10px] capitalize cursor-pointer"
                      style={{
                        background: activeConv.contextMode === mode ? 'var(--accent-core)' : 'var(--bg-input)',
                        color: activeConv.contextMode === mode ? '#060911' : 'var(--text-secondary)',
                      }}
                    >
                      {mode}
                    </button>
                  ))}
                </div>
                <div className="flex gap-1 mt-1.5">
                  <button
                    type="button"
                    onClick={() => void addToPool(activeConv.id)}
                    className="flex-1 py-1 rounded-md text-[10px] cursor-pointer"
                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}
                  >
                    Add to Pool
                  </button>
                  <select
                    defaultValue=""
                    onChange={(e) => {
                      if (e.target.value) {
                        joinContext(activeConv.id, e.target.value);
                        e.target.value = '';
                      }
                    }}
                    className="flex-1 py-1 px-1.5 rounded-md text-[10px]"
                    style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}
                  >
                    <option value="">Join from…</option>
                    {sortedConvs
                      .filter((c) => c.id !== activeConv.id)
                      .map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.title}
                        </option>
                      ))}
                  </select>
                </div>
              </div>

              <div>
                <div className="flex items-center gap-1 text-[10px] uppercase tracking-wider mb-1" style={{ color: 'var(--text-muted)' }}>
                  <Cpu className="w-3 h-3" />
                  Resting Gear
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {(['1', '2'] as const).map((g) => (
                    <button
                      key={g}
                      type="button"
                      disabled={gearBusy}
                      onClick={() => void setRestingGear(g)}
                      title={g === '1' ? 'Core on GPU, Prime on CPU' : 'Prime on GPU, Core on CPU'}
                      className="py-1 rounded-md text-[10px] font-medium cursor-pointer disabled:opacity-50"
                      style={{
                        background: restingGear === g ? 'var(--accent-prime)' : 'var(--bg-input)',
                        color: restingGear === g ? '#060911' : 'var(--text-secondary)',
                      }}
                    >
                      Gear {g} ({g === '1' ? 'Core' : 'Prime'})
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </aside>
      )}

      {/* Main Chat Area */}
      <div
        className="flex-1 flex flex-col min-w-0 h-full"
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          if (e.dataTransfer.files?.length) addImageFiles(e.dataTransfer.files);
        }}
      >
        {/* Chat Sub-header */}
        <div
          className="flex items-center gap-2 px-4 py-2 border-b shrink-0"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <button
            type="button"
            onClick={() => setConvSidebarOpen(!convSidebarOpen)}
            className="p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"
            style={{ color: convSidebarOpen ? 'var(--accent-core)' : 'var(--text-secondary)' }}
            title="Toggle conversation sidebar"
          >
            <PanelLeft className="w-4 h-4" />
          </button>

          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold truncate m-0" style={{ color: 'var(--text-primary)' }}>
                {activeConv?.title || 'GAIA'}
              </h2>
              <span
                className="text-[10px] px-2 py-0.5 rounded-full hidden sm:inline-block"
                style={{ background: 'var(--bg-input)', color: 'var(--text-muted)' }}
              >
                {activeConv?.contextMode || 'pooled'}
              </span>
            </div>
          </div>

          {/* Inline presence indicator when Right Cognition Rail is hidden */}
          {!rightRailOpen && (
            <button
              type="button"
              onClick={() => setRightRailOpen(true)}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] cursor-pointer"
              style={{
                background: 'var(--bg-hover)',
                border: '1px solid var(--border-strong)',
                color: 'var(--text-primary)',
              }}
              title="Open Presence Orb & Neural Brain Rail"
            >
              <Sparkles className="w-3 h-3 animate-pulse" style={{ color: 'var(--accent-prime)' }} />
              <span>{inThink ? 'Thinking…' : expression.moodLabel}</span>
            </button>
          )}

          <button
            type="button"
            onClick={clearHistory}
            className="p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"
            style={{ color: 'var(--text-muted)' }}
            title="Clear active conversation messages"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Messages Feed */}
        <div className="flex-1 overflow-y-auto px-4 md:px-6 py-4 space-y-3">
          {(activeConv?.messages || []).map((msg: ChatMessage) => {
            const isUser = msg.type === 'user';
            const isSystem = msg.type === 'system';
            const isAuto = msg.type === 'gaia-auto';
            const isStreaming = msg.type === 'gaia-streaming';

            if (isSystem) {
              return (
                <div key={msg.id} className="flex justify-center">
                  <span
                    className="text-[11px] px-3 py-1 rounded-full"
                    style={{ background: 'var(--bg-input)', color: 'var(--text-muted)', border: '1px solid var(--border-subtle)' }}
                  >
                    {msg.text}
                  </span>
                </div>
              );
            }

            return (
              <div key={msg.id} className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}>
                <div className="flex items-center gap-2 mb-1 px-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  <span className="font-medium" style={{ color: isUser ? 'var(--accent-core)' : 'var(--accent-prime)' }}>
                    {isUser ? 'You' : isAuto ? 'GAIA · Autonomous' : 'GAIA'}
                  </span>
                  <span>
                    {formatClock(msg.ts)}
                    {msg.editedAt ? ' (edited)' : ''}
                  </span>
                </div>

                <div
                  className="max-w-[86%] md:max-w-[78%] rounded-2xl px-4 py-2.5"
                  style={{
                    background: isUser
                      ? 'linear-gradient(135deg, rgba(56,189,248,0.22), rgba(99,102,241,0.18))'
                      : isAuto
                        ? 'rgba(192,132,252,0.12)'
                        : 'var(--bg-surface)',
                    border: `1px solid ${
                      isUser
                        ? 'rgba(56,189,248,0.34)'
                        : isAuto
                          ? 'rgba(192,132,252,0.38)'
                          : 'var(--border-subtle)'
                    }`,
                  }}
                >
                  {msg.images && msg.images.length > 0 && (
                    <div className="flex flex-wrap gap-2 mb-2">
                      {msg.images.map((im, i) => (
                        <img
                          key={i}
                          src={im.preview}
                          alt={im.name}
                          className="max-h-40 rounded-lg border"
                          style={{ borderColor: 'var(--border-subtle)' }}
                        />
                      ))}
                    </div>
                  )}

                  {isUser ? (
                    <div className="text-[0.92rem] whitespace-pre-wrap break-words" style={{ color: 'var(--text-primary)' }}>
                      {msg.text}
                    </div>
                  ) : (
                    <div
                      className="gaia-prose"
                      dangerouslySetInnerHTML={{
                        __html: renderMarkdownSafe(msg.text || (isStreaming ? '_Thinking…_' : '')),
                      }}
                    />
                  )}
                </div>
              </div>
            );
          })}
          <div ref={messagesEndRef} />
        </div>

        {/* Composer */}
        <div className="px-4 pb-3 pt-2 shrink-0">
          {(attachedImages.length > 0 || attachedAudio) && (
            <div className="flex flex-wrap gap-2 mb-2">
              {attachedImages.map((im) => (
                <div
                  key={im.id}
                  className="relative flex items-center gap-2 pr-2 rounded-lg overflow-hidden text-[11px]"
                  style={{ background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}
                >
                  <img src={im.preview} alt={im.name} className="w-10 h-10 object-cover" />
                  <span className="max-w-[120px] truncate">{im.name}</span>
                  <button
                    type="button"
                    onClick={() => setAttachedImages((prev) => prev.filter((x) => x.id !== im.id))}
                    className="p-0.5 rounded hover:bg-white/10 cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              ))}
              {attachedAudio && (
                <div
                  className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-[11px]"
                  style={{ background: 'var(--bg-surface)', border: '1px solid var(--accent-core)' }}
                >
                  <Mic className="w-3.5 h-3.5" style={{ color: 'var(--accent-core)' }} />
                  <span>
                    {attachedAudio.name} ({attachedAudio.durationLabel})
                  </span>
                  <button
                    type="button"
                    onClick={() => setAttachedAudio(null)}
                    className="p-0.5 rounded hover:bg-white/10 cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              )}
            </div>
          )}

          <div
            className="flex items-end gap-2 px-3 py-2 rounded-2xl transition-colors"
            style={{
              background: 'var(--bg-input)',
              border: `1px solid ${dragOver ? 'var(--accent-core)' : 'var(--border-strong)'}`,
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/gif,image/webp,image/bmp"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) addImageFiles(e.target.files);
                e.target.value = '';
              }}
            />

            <button
              type="button"
              disabled={sending}
              onClick={() => fileInputRef.current?.click()}
              className="p-2 rounded-xl hover:bg-white/10 cursor-pointer disabled:opacity-40"
              style={{ color: 'var(--text-secondary)' }}
              title="Attach image"
            >
              <Paperclip className="w-4 h-4" />
            </button>

            <button
              type="button"
              disabled={sending}
              onClick={() => void toggleRecord()}
              className={`p-2 rounded-xl cursor-pointer disabled:opacity-40 ${recording ? 'animate-pulse' : 'hover:bg-white/10'}`}
              style={{
                color: recording ? '#ffffff' : 'var(--text-secondary)',
                background: recording ? 'var(--accent-danger)' : 'transparent',
              }}
              title={recording ? 'Stop voice recording' : 'Record audio clip'}
            >
              {recording ? <Square className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
            </button>

            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              disabled={sending}
              placeholder="Message GAIA… (try !gear1, !gear2, or drop an image)"
              onChange={(e) => {
                setInput(e.target.value);
                e.target.style.height = 'auto';
                e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              className="flex-1 bg-transparent border-0 outline-none resize-none text-sm py-1.5 max-h-40"
              style={{ color: 'var(--text-primary)' }}
            />

            {sending ? (
              <button
                type="button"
                disabled={stopping}
                onClick={() => {
                  setStopping(true);
                  void stopReply();
                }}
                className="p-2 rounded-xl font-medium transition-all cursor-pointer disabled:opacity-35"
                style={{ background: 'var(--accent-danger)', color: '#ffffff' }}
                title="Stop her reply"
                aria-label="Stop her reply"
              >
                <Square className="w-4 h-4" />
              </button>
            ) : (
              <button
                type="button"
                disabled={sending || (!input.trim() && attachedImages.length === 0 && !attachedAudio)}
                onClick={() => void handleSend()}
                className="p-2 rounded-xl font-medium transition-all cursor-pointer disabled:opacity-35"
                style={{
                  background: 'linear-gradient(135deg, var(--accent-core), var(--accent-prime))',
                  color: '#060811',
                }}
                title="Send message"
              >
                <Send className="w-4 h-4" />
              </button>
            )}
          </div>
          <div className="flex items-center justify-between px-2 pt-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
            <span>Enter to send · Shift+Enter newline · Drop image or click mic</span>
            <span>Ctrl+K Command Palette</span>
          </div>
        </div>
      </div>
    </div>
  );
};
