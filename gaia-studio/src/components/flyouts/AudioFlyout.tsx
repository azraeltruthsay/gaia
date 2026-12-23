import React, { useEffect, useState } from 'react';
import { Headphones, Mic, MicOff, PhoneOff, Radio, Send } from 'lucide-react';
import { api } from '@/lib/api';
import { useTelemetryStore } from '@/stores/telemetryStore';

const MiniSparkline: React.FC<{ values: number[]; color: string }> = ({ values, color }) => {
  if (values.length < 2) {
    return <span className="text-[10px] font-mono opacity-50">--</span>;
  }
  const w = 120;
  const h = 24;
  const max = Math.max(...values, 1);
  const pts = values
    .map((v, i) => `${(i / (values.length - 1)) * w},${h - (v / max) * (h - 4) - 2}`)
    .join(' ');
  const last = values[values.length - 1];
  return (
    <div className="flex items-center gap-1.5">
      <svg width={w} height={h} className="overflow-visible">
        <polyline fill="none" stroke={color} strokeWidth={1.6} points={pts} />
      </svg>
      <span className="text-[10px] font-mono" style={{ color }}>
        {Math.round(last)}ms
      </span>
    </div>
  );
};

export const AudioFlyout: React.FC = () => {
  const audio = useTelemetryStore((s) => s.audio);
  const audioEvents = useTelemetryStore((s) => s.audioEvents);
  const audioTranscripts = useTelemetryStore((s) => s.audioTranscripts);
  const sttLatencies = useTelemetryStore((s) => s.sttLatencies);
  const ttsLatencies = useTelemetryStore((s) => s.ttsLatencies);

  // Listener daemon state
  const [listenerStatus, setListenerStatus] = useState<Record<string, unknown>>({});
  const [mode, setMode] = useState<'passive' | 'active'>('passive');
  const [saveAudio, setSaveAudio] = useState(false);
  const [compress, setCompress] = useState(false);
  const [ingestSource, setIngestSource] = useState('Audio Listener');
  const [statusMsg, setStatusMsg] = useState('');

  // Discord voice auto-answer
  const [voiceStatus, setVoiceStatus] = useState<Record<string, unknown>>({});
  const [voiceUsers, setVoiceUsers] = useState<Array<{ user_id: string; name: string; whitelisted: boolean }>>([]);
  // gaia-web answers 503 "Voice manager not initialized" when the Discord voice bridge isn't running
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const refresh = async () => {
    let vErr: string | null = null;
    const [ls, vs, vu] = await Promise.all([
      api.getListenerStatus().catch(() => ({})),
      api.getVoiceStatus().catch((e: Error) => {
        vErr = e.message;
        return {};
      }),
      api.getVoiceUsers().catch(() => []),
    ]);
    setVoiceError(vErr);
    setListenerStatus(ls);
    setVoiceStatus(vs);
    setVoiceUsers(Array.isArray(vu) ? vu : []);
  };

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(timer);
  }, []);

  // The daemon writes its status file as it runs; one that hasn't changed in
  // minutes describes a daemon that has stopped, whatever its `running` says.
  const listenerUpdated = Number(listenerStatus.updated_at || 0) * 1000;
  const listenerStale = listenerUpdated > 0 && Date.now() - listenerUpdated > 5 * 60_000;
  const isCapturing = Boolean(listenerStatus.capturing) && !listenerStale;
  const listenerLabel = listenerStale
    ? `STALE since ${new Date(listenerUpdated).toLocaleDateString()}`
    : isCapturing
      ? 'CAPTURING'
      : listenerStatus.running
        ? 'IDLE'
        : 'STOPPED';
  const vramUsed = audio?.vram_used_mb ?? 0;
  const vramBudget = audio?.vram_budget_mb ?? 5600;
  const vramPct = Math.min(100, Math.round((vramUsed / Math.max(1, vramBudget)) * 100));

  return (
    <div className="h-full overflow-y-auto p-4 space-y-4 text-xs">
      {/* Live Audio Engine Card */}
      <div className="glass-panel p-3.5 space-y-3">
        <div className="flex items-center justify-between">
          <span className="font-semibold flex items-center gap-1.5">
            <Headphones className="w-4 h-4" style={{ color: 'var(--accent-core)' }} />
            Audio Processing Engine
          </span>
          <div className="flex items-center gap-2">
            <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase" style={{ background: 'var(--bg-input)', color: 'var(--accent-core)' }}>
              {audio?.state || 'offline'}
            </span>
            <button
              type="button"
              onClick={() => void api.toggleAudioMute(!audio?.muted).catch(() => {})}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] cursor-pointer"
              style={{
                background: audio?.muted ? 'rgba(244,63,94,0.2)' : 'var(--bg-input)',
                border: '1px solid var(--border-subtle)',
                color: audio?.muted ? 'var(--accent-danger)' : 'var(--text-primary)',
              }}
            >
              {audio?.muted ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
              {audio?.muted ? 'Unmute' : 'Mute'}
            </button>
          </div>
        </div>

        <div>
          <div className="flex justify-between text-[10px] mb-1" style={{ color: 'var(--text-muted)' }}>
            <span>GPU Mode: {audio?.gpu_mode || 'idle'}</span>
            <span className="font-mono">{Math.round(vramUsed)} / {vramBudget} MB</span>
          </div>
          <div className="h-2 rounded-full overflow-hidden" style={{ background: 'var(--bg-input)' }}>
            <div className="h-full rounded-full" style={{ width: `${vramPct}%`, background: 'var(--accent-core)' }} />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-6">
          <div className="flex items-center gap-2">
            <span style={{ color: 'var(--text-muted)' }}>STT</span>
            <MiniSparkline values={sttLatencies} color="#38bdf8" />
          </div>
          <div className="flex items-center gap-2">
            <span style={{ color: 'var(--text-muted)' }}>TTS</span>
            <MiniSparkline values={ttsLatencies} color="#fbbf24" />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
          <div className="p-2 rounded-lg max-h-36 overflow-y-auto space-y-1" style={{ background: 'var(--bg-input)' }}>
            <div className="text-[10px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>Live Transcript</div>
            {audioTranscripts.length === 0 ? (
              <div className="opacity-50 text-[11px]">No speech transcripts yet.</div>
            ) : (
              audioTranscripts.slice(-15).map((t) => (
                <div key={t.id} className="text-[11px]">
                  <span className="opacity-50 mr-1.5">{t.time}</span>
                  {t.text}
                </div>
              ))
            )}
          </div>
          <div className="p-2 rounded-lg max-h-36 overflow-y-auto space-y-1 font-mono" style={{ background: 'var(--bg-input)' }}>
            <div className="text-[10px] font-sans uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>Event Log</div>
            {audioEvents.length === 0 ? (
              <div className="opacity-50 text-[11px] font-sans">Listening for audio events…</div>
            ) : (
              audioEvents.slice(-15).map((e) => (
                <div key={e.id} className="text-[10px] opacity-85">{e.time} {e.text}</div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Host Audio Listener Daemon */}
      <div className="glass-panel p-3.5 space-y-3">
        <div className="flex items-center justify-between">
          <span className="font-semibold flex items-center gap-1.5">
            <Radio className="w-4 h-4" style={{ color: isCapturing ? 'var(--accent-ok)' : 'var(--text-muted)' }} />
            Host Audio Listener
          </span>
          <span className="text-[10px] px-2 py-0.5 rounded-full" style={{ background: 'var(--bg-input)', color: isCapturing ? 'var(--accent-ok)' : 'var(--text-muted)' }}>
            {listenerLabel}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="radio" checked={mode === 'passive'} onChange={() => setMode('passive')} /> Passive
          </label>
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="radio" checked={mode === 'active'} onChange={() => setMode('active')} /> Active
          </label>
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={saveAudio} onChange={(e) => setSaveAudio(e.target.checked)} /> Save Audio
          </label>
          <label className="flex items-center gap-1 cursor-pointer">
            <input type="checkbox" checked={compress} onChange={(e) => setCompress(e.target.checked)} /> Compress MP3
          </label>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={isCapturing}
            onClick={() =>
              void api
                .startListener({ mode, save_audio: saveAudio, compress })
                .then(() => { setStatusMsg('Start command sent'); void refresh(); })
                .catch((e) => setStatusMsg((e as Error).message))
            }
            className="px-3 py-1.5 rounded-lg font-medium cursor-pointer disabled:opacity-40"
            style={{ background: 'var(--accent-core)', color: '#060811' }}
          >
            Start Listener
          </button>
          <button
            type="button"
            disabled={!isCapturing}
            onClick={() =>
              void api
                .stopListener()
                .then(() => { setStatusMsg('Stop command sent'); void refresh(); })
                .catch((e) => setStatusMsg((e as Error).message))
            }
            className="px-3 py-1.5 rounded-lg cursor-pointer disabled:opacity-40"
            style={{ border: '1px solid var(--accent-danger)', color: 'var(--accent-danger)' }}
          >
            Stop
          </button>
          {statusMsg && <span className="text-[11px]" style={{ color: 'var(--accent-core)' }}>{statusMsg}</span>}
        </div>

        <div className="flex items-center gap-2 pt-1 border-t" style={{ borderColor: 'var(--border-subtle)' }}>
          <input
            type="text"
            value={ingestSource}
            onChange={(e) => setIngestSource(e.target.value)}
            placeholder="Source label"
            className="px-2 py-1 rounded text-xs w-40 outline-none"
            style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
          />
          <button
            type="button"
            onClick={() => {
              const transcript = audioTranscripts.map((t) => t.text).join('\n');
              if (!transcript.trim()) {
                setStatusMsg('No transcript captured yet');
                return;
              }
              void api
                .ingestListenerTranscript(transcript, ingestSource)
                .then(() => setStatusMsg('Sent transcript to GAIA'))
                .catch((e) => setStatusMsg((e as Error).message));
            }}
            className="inline-flex items-center gap-1 px-3 py-1 rounded-lg cursor-pointer"
            style={{ background: 'var(--bg-input)', border: '1px solid var(--border-strong)', color: 'var(--text-primary)' }}
          >
            <Send className="w-3 h-3" /> Send Transcript to GAIA
          </button>
        </div>
      </div>

      {/* Discord Voice Auto-Answer */}
      <div className="glass-panel p-3.5 space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="font-semibold">Discord Voice Auto-Answer</span>
          <div className="flex items-center gap-2">
            <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
              {String(voiceStatus.channel_name || voiceStatus.state || 'disconnected')}
            </span>
            {Boolean(voiceStatus.connected) && (
              <button
                type="button"
                onClick={() => void api.disconnectVoice().then(refresh)}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] cursor-pointer"
                style={{ border: '1px solid var(--accent-danger)', color: 'var(--accent-danger)' }}
              >
                <PhoneOff className="w-3 h-3" /> Disconnect
              </button>
            )}
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {voiceUsers.length === 0 ? (
            <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
              {voiceError ? `Voice bridge unavailable: ${voiceError}` : 'No Discord users seen yet.'}
            </span>
          ) : (
            voiceUsers.map((u) => (
              <button
                key={u.user_id}
                type="button"
                onClick={() =>
                  void (u.whitelisted ? api.removeVoiceWhitelist(u.user_id) : api.addVoiceWhitelist(u.user_id)).then(refresh)
                }
                className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full text-[11px] cursor-pointer"
                style={{
                  background: u.whitelisted ? 'rgba(52,211,153,0.16)' : 'var(--bg-input)',
                  border: `1px solid ${u.whitelisted ? 'var(--accent-ok)' : 'var(--border-subtle)'}`,
                  color: u.whitelisted ? 'var(--accent-ok)' : 'var(--text-secondary)',
                }}
              >
                <span>{u.name}</span>
                <span className="text-[9px] uppercase">{u.whitelisted ? 'auto' : 'off'}</span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
