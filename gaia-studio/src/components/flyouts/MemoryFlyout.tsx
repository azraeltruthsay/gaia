import React, { useEffect, useState } from 'react';
import DOMPurify from 'dompurify';
import { marked } from 'marked';
import {
  ArrowLeft,
  BookOpen,
  FileCode2,
  Folder,
  GitMerge,
  Landmark,
  Save,
  Search,
} from 'lucide-react';
import { api } from '@/lib/api';

type MemoryLens = 'palace' | 'knowledge' | 'files' | 'merges';
type PalaceSection = 'people' | 'lookups' | 'memories' | 'conversations' | 'works' | 'graph';

const PALACE_SECTIONS: Array<{ id: PalaceSection; label: string; countKey: string }> = [
  { id: 'people', label: 'People', countKey: 'people' },
  { id: 'lookups', label: 'Lookups', countKey: 'lookups' },
  { id: 'memories', label: 'Memories', countKey: 'memories' },
  { id: 'conversations', label: 'Conversations', countKey: 'conversations' },
  { id: 'works', label: 'Works', countKey: 'works' },
  { id: 'graph', label: 'Knowledge Graph', countKey: 'facts' },
];

export const MemoryFlyout: React.FC = () => {
  const [lens, setLens] = useState<MemoryLens>('palace');

  // ── Palace State ──────────────────────────────────────────────────────
  const [pSection, setPSection] = useState<PalaceSection>('people');
  const [pCounts, setPCounts] = useState<Record<string, number | null>>({});
  const [pQuery, setPQuery] = useState('');
  const [pItems, setPItems] = useState<Array<Record<string, unknown>>>([]);
  const [pTotal, setPTotal] = useState(0);
  const [pOffset, setPOffset] = useState(0);
  const [pWorld, setPWorld] = useState('');
  const [pWorlds, setPWorlds] = useState<Array<{ id: string; name: string }>>([]);
  const [pFactType, setPFactType] = useState('');
  const [pFactTypes, setPFactTypes] = useState<string[]>([]);
  const [pIncludeEnded, setPIncludeEnded] = useState(false);
  const [pTranscript, setPTranscript] = useState<{ session_id: string; exchanges: Array<{ ts?: string; user?: string; reply?: string }> } | null>(null);
  const [pLoading, setPLoading] = useState(false);

  // ── Files & Knowledge Shared Explorer ─────────────────────────────────
  const [roots, setRoots] = useState<Array<{ name: string; writable: boolean }>>([]);
  const [fileRoot, setFileRoot] = useState('project');
  const [filePath, setFilePath] = useState('');
  const [entries, setEntries] = useState<Array<{ name: string; type: 'dir' | 'file'; size?: number | null }>>([]);
  const [openFile, setOpenFile] = useState<{ name: string; path: string; content: string; writable: boolean } | null>(null);
  const [editing, setEditing] = useState(false);
  const [editDraft, setEditDraft] = useState('');
  const [fileMsg, setFileMsg] = useState('');

  // ── Curriculum Queue & World Merges ───────────────────────────────────
  const [curriculum, setCurriculum] = useState<Array<Record<string, unknown>>>([]);
  const [merges, setMerges] = useState<Array<Record<string, unknown>>>([]);

  const loadPalace = async (sec = pSection, q = pQuery, offset = 0) => {
    setPLoading(true);
    setPTranscript(null);
    try {
      const data = await api.getPalaceSection(sec, {
        q,
        limit: 50,
        offset,
        world: sec === 'graph' ? pWorld : undefined,
        fact_type: sec === 'graph' ? pFactType : undefined,
        include_ended: sec === 'graph' && pIncludeEnded ? true : undefined,
      });
      setPItems((data.items as Array<Record<string, unknown>>) || []);
      setPTotal(Number(data.total || 0));
      setPOffset(offset);
      if (Array.isArray(data.worlds)) setPWorlds(data.worlds as Array<{ id: string; name: string }>);
      if (Array.isArray(data.fact_types)) setPFactTypes(data.fact_types as string[]);
    } catch {
      setPItems([]);
    } finally {
      setPLoading(false);
    }
  };

  const browse = async (root: string, path = '') => {
    setOpenFile(null);
    setEditing(false);
    setFileMsg('');
    try {
      const res = await api.browseFiles(root, path);
      setFileRoot(root);
      setFilePath(path);
      setEntries(res.entries || []);
    } catch (e) {
      setEntries([]);
      setFileMsg((e as Error).message);
    }
  };

  const openEntry = async (root: string, name: string, type: 'dir' | 'file') => {
    const nextPath = filePath ? `${filePath}/${name}` : name;
    if (type === 'dir') {
      await browse(root, nextPath);
      return;
    }
    try {
      const f = await api.readFile(root, nextPath);
      const isWritable = roots.find((r) => r.name === root)?.writable ?? false;
      setOpenFile({ name: f.name, path: nextPath, content: f.content, writable: isWritable });
      setEditDraft(f.content);
    } catch (e) {
      setFileMsg((e as Error).message);
    }
  };

  const loadCurriculum = async () => {
    try {
      const res = await api.getCurriculumCandidates();
      const arr = Array.isArray(res)
        ? (res as Array<Record<string, unknown>>)
        : ((res.batches || res.candidates || []) as Array<Record<string, unknown>>);
      setCurriculum(arr);
    } catch {
      setCurriculum([]);
    }
  };

  const loadMerges = async () => {
    try {
      const res = await api.getPendingWorldMerges();
      const arr = Array.isArray(res) ? res : (((res as Record<string, unknown>)?.pending as Array<Record<string, unknown>>) || []);
      setMerges(arr);
    } catch {
      setMerges([]);
    }
  };

  useEffect(() => {
    void api.getPalaceOverview().then(setPCounts).catch(() => {});
    void loadPalace('people', '', 0);
    void api.getFileRoots().then((r) => {
      setRoots(r);
      if (r.length > 0) setFileRoot(r[0].name);
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (lens === 'knowledge') {
      void browse('knowledge', '');
      void loadCurriculum();
    } else if (lens === 'files') {
      void browse(fileRoot || 'project', '');
    } else if (lens === 'merges') {
      void loadMerges();
    }
  }, [lens]);

  return (
    <div className="h-full flex flex-col">
      {/* Unified Memory, Knowledge & Files Lens Switcher */}
      <div className="flex flex-wrap items-center gap-1.5 px-4 py-2.5 border-b" style={{ borderColor: 'var(--border-subtle)' }}>
        {([
          { id: 'palace', label: 'Memory Palace', icon: Landmark },
          { id: 'knowledge', label: 'Knowledge & Curriculum', icon: BookOpen },
          { id: 'files', label: 'Workspace Files', icon: FileCode2 },
          { id: 'merges', label: 'World Merges', icon: GitMerge },
        ] as const).map((item) => {
          const Icon = item.icon;
          const active = lens === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setLens(item.id)}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium cursor-pointer"
              style={{
                background: active ? 'var(--accent-prime)' : 'var(--bg-input)',
                color: active ? '#060811' : 'var(--text-secondary)',
              }}
            >
              <Icon className="w-3.5 h-3.5" />
              {item.label}
            </button>
          );
        })}
      </div>

      {/* ── PALACE LENS ──────────────────────────────────────────────── */}
      {lens === 'palace' && (
        <div className="flex-1 min-h-0 flex flex-col p-4 space-y-3">
          <div className="flex flex-wrap gap-1.5">
            {PALACE_SECTIONS.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => {
                  setPSection(s.id);
                  void loadPalace(s.id, pQuery, 0);
                }}
                className="px-2.5 py-1 rounded-lg text-xs cursor-pointer"
                style={{
                  background: pSection === s.id ? 'var(--bg-hover)' : 'var(--bg-input)',
                  border: `1px solid ${pSection === s.id ? 'var(--accent-core)' : 'var(--border-subtle)'}`,
                  color: pSection === s.id ? 'var(--text-primary)' : 'var(--text-secondary)',
                }}
              >
                {s.label}{' '}
                {pCounts[s.countKey] != null && (
                  <span className="ml-1 opacity-70 font-mono text-[10px]">{pCounts[s.countKey]}</span>
                )}
              </button>
            ))}
          </div>

          <form
            className="flex flex-wrap items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              void loadPalace(pSection, pQuery, 0);
            }}
          >
            <div className="flex items-center gap-1.5 flex-1 min-w-[200px] px-2.5 py-1.5 rounded-lg" style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)' }}>
              <Search className="w-3.5 h-3.5" style={{ color: 'var(--text-muted)' }} />
              <input
                type="search"
                value={pQuery}
                onChange={(e) => setPQuery(e.target.value)}
                placeholder={`Search ${pSection}…`}
                className="flex-1 bg-transparent border-0 outline-none text-xs"
                style={{ color: 'var(--text-primary)' }}
              />
            </div>

            {pSection === 'graph' && (
              <>
                <select
                  value={pWorld}
                  onChange={(e) => {
                    setPWorld(e.target.value);
                    void loadPalace('graph', pQuery, 0);
                  }}
                  className="px-2 py-1.5 rounded-lg text-xs"
                  style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
                >
                  <option value="">All worlds</option>
                  {pWorlds.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
                </select>
                <select
                  value={pFactType}
                  onChange={(e) => {
                    setPFactType(e.target.value);
                    void loadPalace('graph', pQuery, 0);
                  }}
                  className="px-2 py-1.5 rounded-lg text-xs"
                  style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
                >
                  <option value="">All fact types</option>
                  {pFactTypes.map((t) => <option key={t} value={t}>{t}</option>)}
                </select>
                <label className="text-[11px] flex items-center gap-1 cursor-pointer" style={{ color: 'var(--text-secondary)' }}>
                  <input type="checkbox" checked={pIncludeEnded} onChange={(e) => setPIncludeEnded(e.target.checked)} />
                  Ended
                </label>
              </>
            )}

            <button type="submit" className="px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer" style={{ background: 'var(--accent-core)', color: '#060811' }}>
              Search
            </button>
          </form>

          {/* Palace content */}
          <div className="flex-1 min-h-0 overflow-y-auto space-y-2">
            {pTranscript ? (
              <div className="space-y-2">
                <button
                  type="button"
                  onClick={() => setPTranscript(null)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs cursor-pointer"
                  style={{ background: 'var(--bg-input)', color: 'var(--accent-core)' }}
                >
                  <ArrowLeft className="w-3.5 h-3.5" /> Back to conversations
                </button>
                <div className="text-xs font-mono" style={{ color: 'var(--text-muted)' }}>{pTranscript.session_id}</div>
                {pTranscript.exchanges.map((ex, i) => (
                  <div key={i} className="glass-panel p-3 space-y-1 text-xs">
                    <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{(ex.ts || '').slice(0, 19)}</div>
                    <div><strong style={{ color: 'var(--accent-core)' }}>User:</strong> {ex.user}</div>
                    <div><strong style={{ color: 'var(--accent-prime)' }}>GAIA:</strong> {ex.reply}</div>
                  </div>
                ))}
              </div>
            ) : pLoading ? (
              <div className="text-xs text-center py-8" style={{ color: 'var(--text-muted)' }}>Loading palace records…</div>
            ) : pItems.length === 0 ? (
              <div className="text-xs text-center py-8" style={{ color: 'var(--text-muted)' }}>Nothing matches.</div>
            ) : pSection === 'graph' ? (
              <div className="overflow-x-auto glass-panel">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b text-left" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th className="p-2">Subject</th>
                      <th className="p-2">Predicate</th>
                      <th className="p-2">Object</th>
                      <th className="p-2">World</th>
                      <th className="p-2">Type</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pItems.map((t, i) => (
                      <tr key={String(t.id || i)} className="border-b last:border-b-0" style={{ borderColor: 'var(--border-subtle)' }}>
                        <td className="p-2 font-medium">{String(t.subject || '')}</td>
                        <td className="p-2 font-mono text-[11px]" style={{ color: 'var(--accent-core)' }}>{String(t.predicate || '')}</td>
                        <td className="p-2">{String(t.object || '')}</td>
                        <td className="p-2 opacity-75">{String(t.world || '')}</td>
                        <td className="p-2 opacity-75">{String(t.fact_type || '')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                {pItems.map((item, idx) => (
                  <div
                    key={String(item.id || item.session_id || idx)}
                    onClick={
                      pSection === 'conversations' && item.session_id
                        ? () => void api.getPalaceConversation(String(item.session_id)).then(setPTranscript)
                        : undefined
                    }
                    className={`glass-panel p-3 space-y-1 text-xs ${pSection === 'conversations' ? 'cursor-pointer hover:border-sky-400/50' : ''}`}
                  >
                    <div className="font-semibold">
                      {pSection === 'people'
                        ? Array.isArray(item.names) ? (item.names as string[]).join(', ') : String(item.id || '')
                        : pSection === 'memories'
                          ? `${item.wing || ''} / ${item.room || ''}`
                          : pSection === 'conversations'
                            ? String(item.person || item.session_id || 'Unknown')
                            : String(item.title || item.id || '')}
                    </div>
                    {Boolean(item.relationship || item.author) && (
                      <div className="text-[11px]" style={{ color: 'var(--accent-prime)' }}>
                        {String(item.relationship || item.author)}
                      </div>
                    )}
                    {Boolean(item.snippet || item.text) && (
                      <div className="text-[11px] whitespace-pre-wrap line-clamp-4" style={{ color: 'var(--text-secondary)' }}>
                        {String(item.snippet || item.text).slice(0, 320)}
                      </div>
                    )}
                    {pSection === 'conversations' && (
                      <div className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                        {String(item.session_id)} · {String(item.exchanges || 0)} exchanges
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {!pTranscript && pTotal > 50 && (
            <div className="flex items-center justify-between text-xs pt-1 border-t" style={{ borderColor: 'var(--border-subtle)' }}>
              <button
                type="button"
                disabled={pOffset === 0}
                onClick={() => void loadPalace(pSection, pQuery, Math.max(0, pOffset - 50))}
                className="px-2.5 py-1 rounded disabled:opacity-40 cursor-pointer"
                style={{ background: 'var(--bg-input)' }}
              >
                Previous
              </button>
              <span style={{ color: 'var(--text-muted)' }}>
                {pOffset + 1}–{Math.min(pOffset + 50, pTotal)} of {pTotal}
              </span>
              <button
                type="button"
                disabled={pOffset + 50 >= pTotal}
                onClick={() => void loadPalace(pSection, pQuery, pOffset + 50)}
                className="px-2.5 py-1 rounded disabled:opacity-40 cursor-pointer"
                style={{ background: 'var(--bg-input)' }}
              >
                Next
              </button>
            </div>
          )}
        </div>
      )}

      {/* ── KNOWLEDGE & FILES LENSES ─────────────────────────────────── */}
      {(lens === 'knowledge' || lens === 'files') && (
        <div className="flex-1 min-h-0 flex flex-col p-4 space-y-3 overflow-y-auto">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {lens === 'files' && (
              <select
                value={fileRoot}
                onChange={(e) => void browse(e.target.value, '')}
                className="px-2 py-1 rounded-lg text-xs"
                style={{ background: 'var(--bg-input)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}
              >
                {roots.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name} {r.writable ? '(rw)' : '(ro)'}
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              onClick={() => void browse(lens === 'knowledge' ? 'knowledge' : fileRoot, '')}
              className="px-2 py-1 rounded text-xs font-mono cursor-pointer"
              style={{ background: 'var(--bg-input)', color: 'var(--accent-core)' }}
            >
              /{lens === 'knowledge' ? 'knowledge' : fileRoot}
            </button>
            {filePath &&
              filePath.split('/').map((seg, i, arr) => {
                const sub = arr.slice(0, i + 1).join('/');
                return (
                  <button
                    key={sub}
                    type="button"
                    onClick={() => void browse(lens === 'knowledge' ? 'knowledge' : fileRoot, sub)}
                    className="px-2 py-1 rounded text-xs font-mono cursor-pointer"
                    style={{ background: 'var(--bg-input)', color: 'var(--text-secondary)' }}
                  >
                    {seg}
                  </button>
                );
              })}
            {fileMsg && <span className="text-[11px]" style={{ color: 'var(--accent-warn)' }}>{fileMsg}</span>}
          </div>

          {openFile ? (
            <div className="glass-panel flex-1 min-h-[260px] flex flex-col overflow-hidden">
              <div className="flex items-center justify-between px-3 py-2 border-b text-xs" style={{ borderColor: 'var(--border-subtle)' }}>
                <button
                  type="button"
                  onClick={() => setOpenFile(null)}
                  className="inline-flex items-center gap-1 cursor-pointer"
                  style={{ color: 'var(--accent-core)' }}
                >
                  <ArrowLeft className="w-3.5 h-3.5" /> {openFile.name}
                </button>
                {openFile.writable && (
                  <div className="flex items-center gap-1.5">
                    {!editing ? (
                      <button
                        type="button"
                        onClick={() => setEditing(true)}
                        className="px-2.5 py-1 rounded text-[11px] cursor-pointer"
                        style={{ background: 'var(--bg-input)', color: 'var(--text-primary)' }}
                      >
                        Edit
                      </button>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              await api.writeFile(fileRoot, openFile.path, editDraft);
                              setOpenFile({ ...openFile, content: editDraft });
                              setEditing(false);
                              setFileMsg('Saved');
                            } catch (e) {
                              setFileMsg((e as Error).message);
                            }
                          }}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer"
                          style={{ background: 'var(--accent-ok)', color: '#060811' }}
                        >
                          <Save className="w-3 h-3" /> Save
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setEditDraft(openFile.content);
                            setEditing(false);
                          }}
                          className="px-2 py-1 rounded text-[11px] cursor-pointer"
                          style={{ background: 'var(--bg-input)' }}
                        >
                          Cancel
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>

              {editing ? (
                <textarea
                  value={editDraft}
                  onChange={(e) => setEditDraft(e.target.value)}
                  className="flex-1 p-3 font-mono text-xs bg-transparent outline-none resize-none"
                  style={{ color: 'var(--text-primary)' }}
                />
              ) : openFile.name.endsWith('.md') ? (
                <div
                  className="flex-1 p-4 overflow-y-auto gaia-prose"
                  dangerouslySetInnerHTML={{
                    __html: DOMPurify.sanitize(marked.parse(openFile.content, { async: false }) as string),
                  }}
                />
              ) : (
                <pre className="flex-1 p-3 overflow-auto font-mono text-xs m-0">{openFile.content}</pre>
              )}
            </div>
          ) : (
            <div className="glass-panel divide-y overflow-y-auto max-h-[340px]" style={{ borderColor: 'var(--border-subtle)' }}>
              {filePath && (
                <button
                  type="button"
                  onClick={() => {
                    const up = filePath.split('/').slice(0, -1).join('/');
                    void browse(lens === 'knowledge' ? 'knowledge' : fileRoot, up);
                  }}
                  className="w-full flex items-center gap-2 px-3 py-2 text-xs hover:bg-white/5 cursor-pointer"
                  style={{ color: 'var(--text-muted)' }}
                >
                  .. (parent directory)
                </button>
              )}
              {entries.map((e) => (
                <button
                  key={e.name}
                  type="button"
                  onClick={() => void openEntry(lens === 'knowledge' ? 'knowledge' : fileRoot, e.name, e.type)}
                  className="w-full flex items-center gap-2.5 px-3 py-2 text-xs hover:bg-white/5 cursor-pointer text-left"
                >
                  {e.type === 'dir' ? (
                    <Folder className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent-study)' }} />
                  ) : (
                    <FileCode2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent-core)' }} />
                  )}
                  <span className="flex-1 truncate">{e.name}</span>
                  {e.size != null && (
                    <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                      {e.size > 1024 ? `${(e.size / 1024).toFixed(1)} KB` : `${e.size} B`}
                    </span>
                  )}
                </button>
              ))}
            </div>
          )}

          {/* Curriculum Review Queue (shown in Knowledge lens) */}
          {lens === 'knowledge' && (
            <div className="glass-panel p-3.5 space-y-2 text-xs">
              <div className="font-semibold">Curriculum Review Queue ({curriculum.length})</div>
              {curriculum.length === 0 ? (
                <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  No pending curriculum batches. Knowledge ingestion populates this during sleep cycles.
                </div>
              ) : (
                curriculum.map((b, i) => {
                  const fn = String(b.filename || i);
                  return (
                    <div key={fn} className="flex items-center justify-between gap-2 p-2 rounded-lg" style={{ background: 'var(--bg-input)' }}>
                      <div>
                        <div className="font-medium">{String(b.course || fn)}</div>
                        <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{String(b.pair_count || 0)} pairs</div>
                      </div>
                      <div className="flex gap-1.5">
                        <button
                          type="button"
                          onClick={() => void api.approveCurriculum(fn).then(loadCurriculum)}
                          className="px-2.5 py-1 rounded text-[11px] font-medium cursor-pointer"
                          style={{ background: 'var(--accent-ok)', color: '#060811' }}
                        >
                          Approve
                        </button>
                        <button
                          type="button"
                          onClick={() => void api.rejectCurriculum(fn).then(loadCurriculum)}
                          className="px-2.5 py-1 rounded text-[11px] cursor-pointer"
                          style={{ border: '1px solid var(--accent-danger)', color: 'var(--accent-danger)' }}
                        >
                          Reject
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          )}
        </div>
      )}

      {/* ── WORLD MERGES LENS ────────────────────────────────────────── */}
      {lens === 'merges' && (
        <div className="flex-1 overflow-y-auto p-4 space-y-2.5 text-xs">
          {merges.length === 0 ? (
            <div className="text-center py-10" style={{ color: 'var(--text-muted)' }}>No pending world-model merges.</div>
          ) : (
            merges.map((m, i) => {
              const id = String(m.id || m.merge_id || i);
              return (
                <div key={id} className="glass-panel p-3.5 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold">{String(m.title || id)}</span>
                    <span className="text-[10px] font-mono" style={{ color: 'var(--accent-warn)' }}>{String(m.status || 'pending')}</span>
                  </div>
                  <pre className="text-[11px] whitespace-pre-wrap p-2 rounded m-0" style={{ background: 'var(--bg-input)' }}>
                    {JSON.stringify(m, null, 2).slice(0, 600)}
                  </pre>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => void api.approveWorldMerge(id).then(loadMerges)}
                      className="px-3 py-1 rounded font-medium cursor-pointer"
                      style={{ background: 'var(--accent-ok)', color: '#060811' }}
                    >
                      Approve Merge
                    </button>
                    <button
                      type="button"
                      onClick={() => void api.rejectWorldMerge(id).then(loadMerges)}
                      className="px-3 py-1 rounded cursor-pointer"
                      style={{ border: '1px solid var(--accent-danger)', color: 'var(--accent-danger)' }}
                    >
                      Reject
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </div>
  );
};
