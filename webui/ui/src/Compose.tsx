import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, clipKey, doneIn, type EditEntry, type EditPlan, type EditSpec, type Fit, type Job, type PlanEntry, type Project, stepsLine, usd } from "./api";
import { hoverPlay } from "./Board";
import EditTimeline, { entryUrl } from "./EditTimeline";
import Lightbox from "./Lightbox";
import { useCosts, useEdit, useEditPlan, useJobs, useProject, useRun } from "./hooks";
import { MixPreview } from "./MixPreview";
import { beatLabel, StartSlider, TRANSITIONS, useAudio, useBeatFit, useDefaultBeats, useSaveEdit } from "./Music";

type EditFile = { name: string; mtime: number; size: number; folder?: string | null };
const SAVE_DELAY = 400;  // ms after the last change before the spec is saved
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
const baseName = (path: string) => path.split("/").pop()!;
const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
const isActive = (j: Job) => ["running", "queued"].includes(j.status);
const FRAMES = ["auto", "9:16", "4:5", "1:1", "16:9"];  // make_edit.FRAMES (+ auto: the first shot's shape)
const FITS: Record<Fit, string> = {
  fill: "crop to fill the frame around the focus",
  pan: "the crop drifts slowly left to right across the shot, centred on the focus",
  float: "the whole shot as a card over its own blur",
  breakout: "floats, then snaps to fill on its next beat (unsynced: halfway) and pans across",
};
const DEF_FOCUS = { x: 0.5, y: 0.45 };  // make_edit.FOCUS
const orient = ([w, h]: [number, number]) => (w > h * 1.1 ? "landscape" : h > w * 1.1 ? "portrait" : "square");
function loadJson<T>(key: string, fallback: T): T {
  try { return JSON.parse(localStorage.getItem(key) ?? "null") ?? fallback; } catch { return fallback; }
}
const store = (key: string, v: unknown) => { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* storage unavailable */ } };

/** The folders that hold clips (cut/ is per-stage, never picked) and stills. */
const clipFolders = (p: Project) => Object.keys(p.folders).filter((f) => f !== "cut" && Object.keys(p.folders[f].clips ?? {}).length > 0);
const stillFolders = (p: Project) => Object.keys(p.folders).filter((f) => Object.keys(p.folders[f].stills ?? {}).length > 0);
const hasClip = (p: Project, spec: EditSpec, id: number) => !!(p.folders.cut?.clips?.[id] || p.folders[spec.source.clips]?.clips?.[id]);
const hasStill = (p: Project, spec: EditSpec, id: number) => !!p.folders[spec.source.stills]?.stills?.[id];

/** The ✓ an entry needs on the Board: its clip in the folder it plays from (cut/ for a trimmed stage), or its still. */
function approvalKey(e: PlanEntry): string {
  const folder = e.file.split("/")[0];
  return e.as === "clip" ? clipKey(folder) : folder;
}

/** The folder a stage's clip plays from: its cut (the Board's Cut phase) when it was trimmed, else the source folder. */
/** Where a stage's clip plays from: its cut, unless that trim is of an older animate (stale), else the source folder. */
const clipFolderOf = (p: Project, spec: EditSpec, id: number) =>
  (p.folders.cut?.clips?.[id] && !p.folders.cut.stale_clips?.map(Number).includes(id) ? "cut" : spec.source.clips);

/** Every stage, in project order, whose clip is ✓'d on the Board where it plays from (its cut, else the source folder). */
function approvedClips(p: Project, spec: EditSpec): EditEntry[] {
  return p.config.stages.filter((s) => hasClip(p, spec, s.id) && doneIn(s, clipKey(clipFolderOf(p, spec, s.id))))
    .map((s) => ({ stage: s.id, as: "clip" as const, ...(spec.timeline.find((e) => e.stage === s.id && e.mute) ? { mute: true } : {}) }));
}

/** Every stage in project order as its clip, else its still. */
function everything(p: Project, spec: EditSpec): EditEntry[] {
  return p.config.stages.flatMap((s): EditEntry[] => (hasClip(p, spec, s.id) ? [{ stage: s.id, as: "clip" }] : hasStill(p, spec, s.id) ? [{ stage: s.id, as: "still" }] : []));
}

/** The music block a project gets when music is switched on: the house track from its start, coming in with the first shot. */
const newMusic = (beats: string) => ({ beats, track: null, start: null, in_at: 0, volume: 1, duck: 0, ambient: false });

/** One-time move of the old browser-stored Compose settings (music on/off, beat sync, mutes) into a project's first saved spec. */
function migrateBrowserPrefs(name: string, spec: EditSpec, beats: string): EditSpec | null {
  const audio = loadJson<Record<string, unknown> | null>(`composeAudio:${name}`, null);
  const muted = loadJson<number[]>(`composeMute:${name}`, []);
  if (!audio && !muted.length) return null;
  for (const k of ["composeAudio", "composeMute", "composeKind", "composeView", "composePolaroid"]) {
    try { localStorage.removeItem(`${k}:${name}`); } catch { /* storage unavailable */ }
  }
  const music = audio?.music_on ? spec.music ?? newMusic(beats) : null;
  return { ...spec, music, sync: audio?.beat_sync !== false, timeline: spec.timeline.map((e) => (muted.includes(e.stage) ? { ...e, mute: true } : e)) };
}

/** Confirm and delete a project's old versions; returns the message to show ("" = you declined). */
async function cleanupProject(name: string, onCleaned: () => void): Promise<string> {
  try {
    const c = await api<{ files: number; bytes: number }>(`/projects/${name}/cleanup`);
    if (!c.files) return "nothing to clean up: no previous versions, extra takes or build folders";
    if (!confirm(`Permanently delete ${c.files} files (${(c.bytes / 1e6).toFixed(0)} MB)?\n\nEvery previous version, every preview take except the current one, and the edits' build folders. `
      + "The current stills and clips, approvals (✓) and finished edits stay. This can't be undone.")) return "";
    const r = await api<{ files: number; bytes: number }>(`/projects/${name}/cleanup`, "POST");
    onCleaned();
    return `cleaned up: ${r.files} files, ${(r.bytes / 1e6).toFixed(0)} MB freed`;
  } catch (e) { return `error: ${(e as Error).message}`; }
}

/** An edit's kind from its file name (jobs.py _name_flag: _nomusic_ / _music_ (laid over) / _edit_ (synced)). */
function editTag(file: string): string {
  if (/_nomusic_/.test(file)) return "no music";
  return /_music_/.test(file) ? "music" : "beat";
}

/** One finished edit: hover plays it, a click opens the viewer. */
function EditTile({ project, e, isNew, onOpen, onDelete }: { readonly project: string; readonly e: EditFile; readonly isNew: boolean; readonly onOpen: () => void; readonly onDelete: () => void }) {
  const tag = editTag(e.name);
  return (
    <figure className={isNew ? "newitem" : ""}>
      <button type="button" className="mediabtn" onClick={onOpen} aria-label={`play ${baseName(e.name)}`} {...hoverPlay}>
        <video muted preload="metadata" src={`/api/projects/${project}/files/${e.name}?v=${e.mtime}`} />
      </button>
      <figcaption><span className={`kindtag${tag === "no music" ? " nm" : ""}`}>{tag}</span> {baseName(e.name).replace(`${project}_`, "")} ▶{isNew && <b className="newtag"> · new</b>}<br />{(e.size / 1e6).toFixed(1)} MB · {new Date(e.mtime * 1000).toLocaleString()}</figcaption>
      <button className="btn sm reveal" title="open in folder" onClick={(ev) => { ev.stopPropagation(); void api(`/projects/${project}/reveal`, "POST", { path: e.name }); }}>📂</button>
      <button className="btn sm danger del" onClick={(ev) => { ev.stopPropagation(); onDelete(); }}>✕</button>
    </figure>
  );
}

/** A number field that edits one spec value (blank = its default). */
function Num({ label, value, def, step = 0.1, min = 0, max, onChange, title }: {
  readonly label: string; readonly value: number | null | undefined; readonly def: number; readonly step?: number; readonly min?: number; readonly max?: number;
  readonly onChange: (v: number) => void; readonly title?: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => { if (draft !== null) { onChange(draft === "" ? def : Number(draft)); setDraft(null); } };
  return (
    <label className="field" title={title}><span>{label}</span>
      <input type="number" step={step} min={min} max={max} placeholder={String(def)} value={draft ?? (value ?? "")}
        onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
    </label>
  );
}

/** Where the shots come from, and the music over them: the track, where in the song it starts, its level, and beat sync. */
function MusicCard({ name, p, spec, plan, onChange }: { readonly name: string; readonly p: Project; readonly spec: EditSpec; readonly plan?: EditPlan; readonly onChange: (s: EditSpec) => void }) {
  const audio = useAudio();
  const def = useDefaultBeats();
  const m = spec.music;
  const fit = useBeatFit(m?.beats ?? def);
  const setM = (patch: Partial<NonNullable<EditSpec["music"]>>) => m && onChange({ ...spec, music: { ...m, ...patch } });
  const trackUrl = m ? `/api/audio/track?beat_times_file=${encodeURIComponent(m.beats)}&audio=${encodeURIComponent(m.track ?? "")}` : "";
  const voiced = plan?.entries.find((e) => e.as === "clip" && !e.mute && e.music);
  return (
    <section className="card cmp-card">
      <div className="cmp-head"><h3>Source &amp; music</h3>
        <span className="dim">{m ? (spec.sync ? "the cuts land on the song's beats from the music-in marker on" : "the song lies over the shots; they join with the transition") : "no music: the clips' own sound, shots joined by the transition"}</span></div>
      <div className="row wrap">
        <label className="field" title="the folder the clips come from (a stage trimmed in the Board's Cut phase plays its cut)"><span>clips from</span>
          <select value={spec.source.clips} onChange={(e) => onChange({ ...spec, source: { ...spec.source, clips: e.target.value } })}>
            {clipFolders(p).map((f) => <option key={f} value={f}>{f}</option>)}
          </select></label>
        <label className="field"><span>stills from</span>
          <select value={spec.source.stills} onChange={(e) => onChange({ ...spec, source: { ...spec.source, stills: e.target.value } })}>
            {stillFolders(p).map((f) => <option key={f} value={f}>{f}</option>)}
          </select></label>
        <label className="chk inline"><input type="checkbox" checked={!!m} onChange={(e) => onChange({ ...spec, music: e.target.checked ? newMusic(def) : null })} /> ♪ music</label>
        {m && <label className="chk inline" title="every cut from the music-in marker on lands on a beat: each clip is retimed a little (at most 10%) or cut on a beat"><input type="checkbox" checked={spec.sync} onChange={(e) => onChange({ ...spec, sync: e.target.checked })} /> cuts on the beat</label>}
      </div>
      {m && <>
        <div className="row wrap">
          <label className="field"><span>beats</span>
            <select value={m.beats} onChange={(e) => setM({ beats: e.target.value, start: null })}>
              {[...new Set([...(audio?.beat_files ?? []), m.beats])].map((f) => <option key={f} value={f}>{beatLabel(f)}</option>)}
            </select></label>
          <label className="field"><span>track</span>
            <select value={m.track ?? ""} onChange={(e) => setM({ track: e.target.value || null })}>
              <option value="">the beat file's own</option>
              {audio?.tracks.map((t) => <option key={t} value={t}>{baseName(t)}</option>)}
            </select></label>
          <StartSlider label="comes in from (s into the song)" file={m.beats} audio={m.track ?? undefined} value={m.start ?? fit?.start_time}
            onCommit={(s) => setM({ start: s })} />
          {m.start != null && <button className="btn sm" title="back to the beat file's start time" onClick={() => setM({ start: null })}>reset</button>}
          {fit && <span className="dim">{fit.bpm} BPM</span>}
        </div>
        <div className="row wrap">
          <Num label="music ×" value={m.volume} def={1} onChange={(v) => setM({ volume: v })} max={4} />
          <Num label="duck (0–1)" value={m.duck} def={0} onChange={(v) => setM({ duck: v })} max={1} title="how hard the music dips under the clips' own sound" />
          <label className="chk inline" title="the music sounds like it plays from a speaker in the room: thinner, narrower, a little echo, well under the clips' sound">
            <input type="checkbox" checked={m.ambient} onChange={(e) => setM({ ambient: e.target.checked })} /> ambient</label>
          <MixPreview trackUrl={trackUrl} start={m.start ?? fit?.start_time ?? 0} clipUrl={voiced ? entryUrl(name, p, voiced) : undefined} clipTrim={0}
            musicVolume={m.volume} clipVolume={spec.clip_volume} ambient={m.ambient} />
        </div>
      </>}
    </section>
  );
}

/** The selected shot: clip or still, its sound, a still's hold, its place, and how the plan fits it. */
function Inspector({ name, p, spec, plan, i, onChange, onSelect }: {
  readonly name: string; readonly p: Project; readonly spec: EditSpec; readonly plan?: EditPlan; readonly i: number;
  readonly onChange: (s: EditSpec) => void; readonly onSelect: (i: number | null) => void;
}) {
  const costs = useCosts(name).data;
  const [picking, setPicking] = useState(false);
  const e = spec.timeline[i];
  const pe = plan?.entries[i];
  if (!e) return null;
  const setE = (patch: Partial<EditEntry>) => onChange({ ...spec, timeline: spec.timeline.map((x, k) => (k === i ? { ...x, ...patch } : x)) });
  const move = (to: number) => {
    const tl = [...spec.timeline]; const [m] = tl.splice(i, 1); tl.splice(to, 0, m);
    onChange({ ...spec, timeline: tl }); onSelect(to);
  };
  const remove = () => {
    const tl = spec.timeline.filter((_, k) => k !== i);
    const music = spec.music && { ...spec.music, in_at: Math.max(0, Math.min(spec.music.in_at - (i < spec.music.in_at ? 1 : 0), tl.length - 1)) };
    onChange({ ...spec, timeline: tl, music }); onSelect(null);
  };
  const st = p.config.stages.find((s) => s.id === e.stage);
  const approved = !!st && !!pe && doneIn(st, approvalKey(pe));
  const cost = costs?.stages[String(e.stage)];
  const both = hasClip(p, spec, e.stage) && hasStill(p, spec, e.stage);
  return (
    <section className="card cmp-card inspector">
      <div className="cmp-head"><h3>Shot {i + 1} · #{e.stage}</h3>
        {pe && <span className="dim">at {pe.at.toFixed(2)}s · plays {pe.length.toFixed(2)}s{pe.as === "clip" ? ` of ${pe.src_len.toFixed(2)}s` : ""}
          {pe.snap === "beat" && pe.as === "clip" ? ` · retimed ×${pe.stretch.toFixed(3)} onto a beat` : ""}
          {pe.snap === "cut" ? " · cut on the last beat it reaches" : ""}{pe.snap === "slow" ? " · slowed to fill a beat" : ""}
          {plan?.music && i < plan.music.in_at ? " · before the music: its own speed and sound" : ""}</span>}
        <span className="spacer" />
        {cost && cost.jobs > 0 && <span className="chip-cost" title={stepsLine(cost.steps)}>{usd(cost.usd)}</span>}
        <button className="btn sm" title="close" onClick={() => onSelect(null)}>✕</button>
      </div>
      <div className="insp-body">
        {pe && <div className="focus-wrap">
          {pe.as === "clip" ? <video className="insp-media" controls muted={false} preload="metadata" src={entryUrl(name, p, pe)} />
            : <img className="insp-media" alt={`stage ${e.stage}`} src={entryUrl(name, p, pe)} />}
          <FocusDot focus={e.focus ?? DEF_FOCUS} picking={picking} onPick={(focus) => { setE({ focus }); setPicking(false); }} />
        </div>}
        <div className="insp-ctl">
          <div className="row wrap">
            {both && <div className="seg">{(["clip", "still"] as const).map((k) => <button key={k} className={e.as === k ? "on" : ""} onClick={() => setE({ as: k })}>{k === "clip" ? "🎞 clip" : "🖼 still"}</button>)}</div>}
            {e.as === "clip" && <label className="chk inline"><input type="checkbox" checked={!e.mute} onChange={(ev) => setE({ mute: !ev.target.checked })} /> 🔊 its own sound</label>}
            {e.as === "still" && spec.music && spec.sync && <Num label="holds (beats)" value={e.beats} def={4} step={1} min={1} max={64} onChange={(v) => setE({ beats: v })} />}
          </div>
          <div className="row wrap">
            <button className="btn sm" disabled={i === 0} onClick={() => move(i - 1)}>◀ earlier</button>
            <button className="btn sm" disabled={i === spec.timeline.length - 1} onClick={() => move(i + 1)}>later ▶</button>
            <button className="btn sm" title="play it again later (a repeat)" onClick={() => onChange({ ...spec, timeline: [...spec.timeline.slice(0, i + 1), { ...e }, ...spec.timeline.slice(i + 1)] })}>duplicate</button>
            <button className="btn sm danger" onClick={remove}>drop</button>
          </div>
          {pe && plan && <div className="row wrap">
            <div className="seg">{(Object.keys(FITS) as Fit[]).map((f) => <button key={f} className={pe.fit === f ? "on" : ""} title={FITS[f]} onClick={() => setE({ fit: f })}>{f}</button>)}</div>
            {e.fit && <button className="btn sm" title="the default for its shape" onClick={() => setE({ fit: undefined })}>auto</button>}
            <button className={`btn sm${picking ? " on" : ""}`} title="click the picture where the subject is: crops, pans and punches aim there" onClick={() => setPicking(!picking)}>🎯 focus</button>
            {e.focus && <button className="btn sm" onClick={() => setE({ focus: undefined })}>reset</button>}
            {orient(pe.shape) !== orient(plan.frame) && <span className="dim">{orient(pe.shape)} shot in a {orient(plan.frame)} frame</span>}
            {pe.punches.length > 0 && <span className="dim">punches at {pe.punches.map((t) => `${t.toFixed(2)}s`).join(", ")}</span>}
          </div>}
          {e.as === "clip" && <div className="dim">trim it in the Board's Cut phase: the edit plays the cut whole</div>}
          {!approved && <div className="afnote warn">not ✓'d on the Board for {pe ? approvalKey(pe) : "this folder"}</div>}
        </div>
      </div>
    </section>
  );
}

/** The shot's focus as a dot over its preview; while picking, a click on the picture sets it. */
function FocusDot({ focus, picking, onPick }: {
  readonly focus: { x: number; y: number }; readonly picking: boolean; readonly onPick: (f: { x: number; y: number }) => void;
}) {
  const pick = (ev: React.MouseEvent<HTMLDivElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const at = (v: number) => Math.round(Math.min(Math.max(v, 0), 1) * 1000) / 1000;
    onPick({ x: at((ev.clientX - r.left) / r.width), y: at((ev.clientY - r.top) / r.height) });
  };
  return (
    <div className={`focus-pad${picking ? " picking" : ""}`} onClick={picking ? pick : undefined}>
      <span className="focus-dot" style={{ left: `${focus.x * 100}%`, top: `${focus.y * 100}%` }} />
    </div>
  );
}

/** How the edit looks between the shots and at its ends: transitions (unsynced), fades, the clips' level, stills, polaroids. */
function StyleCard({ p, spec, onChange }: { readonly p: Project; readonly spec: EditSpec; readonly onChange: (s: EditSpec) => void }) {
  const synced = !!spec.music && spec.sync;
  const pol = spec.polaroid;
  const setPunch = (patch: Partial<EditSpec["punch"]>) => onChange({ ...spec, punch: { ...spec.punch, ...patch } });
  const setHand = (patch: Partial<EditSpec["handheld"]>) => onChange({ ...spec, handheld: { ...spec.handheld, ...patch } });
  const setPol = (patch: Partial<EditSpec["polaroid"]>) => onChange({ ...spec, polaroid: { ...pol, ...patch } });
  const stills = Object.keys(p.folders[spec.source.stills]?.stills ?? {}).map(Number).sort((a, b) => a - b);
  const toggle = (id: number) => setPol({ collage: pol.collage.includes(id) ? pol.collage.filter((x) => x !== id) : [...pol.collage, id] });
  return (
    <section className="card cmp-card">
      <div className="cmp-head"><h3>Style</h3><span className="dim">{synced ? "hard cuts with a flare on every beat" : `${spec.transition.type} between shots`}</span></div>
      <div className="row wrap">
        {!synced && <>
          <label className="field"><span>transition</span>
            <select value={spec.transition.type} onChange={(e) => onChange({ ...spec, transition: { ...spec.transition, type: e.target.value } })}>
              {TRANSITIONS.map((t) => <option key={t} value={t}>{t === "cut" ? "cut (none)" : t}</option>)}
            </select></label>
          {spec.transition.type !== "cut" && <Num label="transition (s)" value={spec.transition.seconds} def={0.6} max={5} onChange={(v) => onChange({ ...spec, transition: { ...spec.transition, seconds: v } })} />}
          <Num label="still holds (s)" value={spec.still_seconds} def={3} min={0.5} max={30} onChange={(v) => onChange({ ...spec, still_seconds: v })} />
          <Num label="fade in (s)" value={spec.fade_in} def={0} max={30} onChange={(v) => onChange({ ...spec, fade_in: v })} />
        </>}
        <Num label="fade out (s)" value={spec.fade_out} def={0.5} max={30} onChange={(v) => onChange({ ...spec, fade_out: v })} />
        <Num label="clip sound ×" value={spec.clip_volume} def={1} max={4} onChange={(v) => onChange({ ...spec, clip_volume: v })} />
        <label className="field" title="the edit's shape; a shot of another shape gets a fit (per shot: fill, pan, float, breakout)"><span>frame</span>
          <select value={spec.frame} onChange={(e) => onChange({ ...spec, frame: e.target.value })}>
            {FRAMES.map((f) => <option key={f} value={f}>{f === "auto" ? "auto (first shot)" : f}</option>)}
          </select></label>
        <label className="chk inline" title="a natural handheld camera on every shot: slow sway, a little wobble and roll"><input type="checkbox" checked={spec.handheld.on} onChange={(e) => setHand({ on: e.target.checked })} /> handheld</label>
        {spec.handheld.on && <label className="field slider shake" title="1 = subtle"><span>shake ×{spec.handheld.amount.toFixed(1)}</span>
          <input type="range" min={0.2} max={3} step={0.1} value={spec.handheld.amount} onChange={(e) => setHand({ amount: Number(e.target.value) })} /></label>}
        {synced && <label className="chk inline" title="every nth beat inside a shot snaps the zoom in (then out) on the shot's focus"><input type="checkbox" checked={spec.punch.on} onChange={(e) => setPunch({ on: e.target.checked })} /> beat punch</label>}
        {synced && spec.punch.on && <>
          <Num label="every (beats)" value={spec.punch.every} def={2} step={1} min={1} max={16} onChange={(v) => setPunch({ every: v })} />
          <Num label="punch ×" value={spec.punch.zoom} def={1.3} min={1} max={2.5} onChange={(v) => setPunch({ zoom: v })} />
        </>}
      </div>
      <details className="advanced" open={pol.on || pol.collage.length > 0}>
        <summary>Polaroid <span className="dim">{pol.on ? "stills as cards" : "off"}{pol.collage.length ? ` · collage outro of ${plural(pol.collage.length, "card")}` : ""}</span></summary>
        <div className="row wrap">
          <label className="chk inline"><input type="checkbox" checked={pol.on} onChange={(e) => setPol({ on: e.target.checked })} /> stills as polaroids</label>
          <label className="field slider cardsize"><span>card size {pol.size ? `${pol.size}px` : "auto"}</span>
            <input type="range" min={400} max={1060} step={20} value={pol.size || 760} onChange={(e) => setPol({ size: Number(e.target.value) })} /></label>
          {pol.size && <button className="btn sm" onClick={() => setPol({ size: null })}>auto</button>}
          <label className="chk inline"><input type="checkbox" checked={pol.sounds} onChange={(e) => setPol({ sounds: e.target.checked })} /> card sounds</label>
          {pol.sounds && <Num label="sound ×" value={pol.sound_volume} def={0.8} max={4} onChange={(v) => setPol({ sound_volume: v })} />}
          {synced && pol.collage.length > 0 && <Num label="beats / card" value={pol.beats} def={2} step={1} min={1} max={16} onChange={(v) => setPol({ beats: v })} />}
        </div>
        <div className="pool"><span className="dim">collage outro (from {spec.source.stills})</span>
          {stills.map((id) => { const k = pol.collage.indexOf(id); return <button key={id} className={`btn sm${k >= 0 ? " on" : ""}`} onClick={() => toggle(id)}>{k >= 0 ? `${k + 1}· ` : ""}#{id}</button>; })}
          {pol.collage.length > 0 && <button className="btn sm" onClick={() => setPol({ collage: [] })}>clear</button>}
        </div>
      </details>
    </section>
  );
}

/** The project's running edit, the last render's timing and the running one's elapsed seconds. */
function useEditJob(jobs: Job[], name: string, synced: boolean) {
  const kind = synced ? "beat" : "nomusic";
  const editJob = jobs.find((j) => j.project === name && j.action === "edit" && isActive(j));
  const last = useQuery({ queryKey: ["edit-timing", kind, !!editJob], queryFn: () => api<{ seconds?: number }>(`/edit-timing?kind=${kind}`) }).data;
  const [tick, setTick] = useState(Date.now());
  useEffect(() => {
    if (!editJob) return;
    const t = setInterval(() => setTick(Date.now()), 1000);
    return () => clearInterval(t);
  }, [editJob]);
  const elapsed = editJob ? Math.max(0, Math.floor(tick / 1000 - editJob.created)) : 0;
  return { editJob, last, elapsed };
}

/** The spec being edited: the saved one, changed locally at once and saved shortly after the last change. */
function useDraftSpec(name: string, setMsg: (m: string) => void) {
  const saved = useEdit(name).data;
  const p = useProject(name).data;
  const def = useDefaultBeats();
  const save = useSaveEdit(name);
  const [draft, setDraft] = useState<EditSpec | undefined>();
  const timer = useRef<number | undefined>(undefined);
  const pending = useRef<EditSpec | null>(null);
  const flush = async () => {
    clearTimeout(timer.current);
    const s = pending.current;
    pending.current = null;
    if (s) await save(s).catch((e: Error) => setMsg(`error: ${e.message}`));
  };
  const change = (s: EditSpec) => {
    setDraft(s);
    pending.current = s;
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void flush(), SAVE_DELAY);
  };
  useEffect(() => {
    if (!saved || !p || draft) return;
    const moved = !p.config.edit && def ? migrateBrowserPrefs(name, saved, def) : null;
    if (moved) change(moved); else setDraft(saved);
  }, [saved, p, def]);  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { void flush(); }, [name]);  // eslint-disable-line react-hooks/exhaustive-deps
  return { draft, change, flush };
}

export default function Compose({ name }: { readonly name: string }) {
  const qc = useQueryClient();
  const proj = useProject(name);
  const run = useRun(name);
  const jobs = useJobs().data ?? [];
  const [msg, setMsg] = useState("");
  const { draft: spec, change, flush } = useDraftSpec(name, setMsg);
  const p = proj.data;
  const filesKey = p && spec ? JSON.stringify([p.folders.cut, p.folders[spec.source.clips], p.folders[spec.source.stills]]) : "";
  const planQ = useEditPlan(name, spec, filesKey);
  const plan = planQ.data;
  const [sel, setSel] = useState<number | null>(null);
  const [outName, setOutName] = useState("");
  const [play, setPlay] = useState<string | null>(null);
  const seenKey = `seenedits:${name}`;
  const [seen, setSeen] = useState(() => loadJson<{ baseline: number; files: Record<string, number> }>(seenKey, { baseline: Math.floor(Date.now() / 1000), files: {} }));
  useEffect(() => store(seenKey, seen), [seenKey, seen]);
  const synced = !!spec?.music && !!spec.sync;
  const { editJob, last, elapsed } = useEditJob(jobs, name, synced);
  if (!p || !spec) return <div className="page">loading…</div>;
  const edits: EditFile[] = p.edits ?? [];
  const setTimeline = (tl: EditEntry[]) => {
    if (!tl.length) return setMsg("nothing to fill with: no stage has an approved clip in this folder (✓ them in the Board's Animate phase)");
    change({ ...spec, timeline: tl, music: spec.music && { ...spec.music, in_at: Math.min(spec.music.in_at, tl.length - 1) } });
    setSel(null);
  };
  const add = (id: number, as: "clip" | "still") => change({ ...spec, timeline: [...spec.timeline, { stage: id, as }] });
  const render = async () => {
    await flush();
    run.mutate({ action: "edit", ...(outName ? { out_name: outName } : {}) }, { onError: (e) => setMsg(`error: ${e.message}`) });
  };
  const unapproved = plan ? plan.entries.filter((e) => { const st = p.config.stages.find((s) => s.id === e.stage); return !st || !doneIn(st, approvalKey(e)); }) : [];
  const planErr = planQ.error ? (planQ.error as Error).message : "";
  const projBusy = jobs.some((j) => j.project === name && isActive(j));
  const playIndex = play ? edits.findIndex((x) => x.name === play) : -1;
  return (
    <div className="page compose">
      <MusicCard name={name} p={p} spec={spec} plan={plan} onChange={change} />

      <section className="card cmp-card">
        <div className="cmp-head"><h3>Timeline</h3><span className="dim">every shot as long as it plays · drag to reorder · drag ♪ in to where the song starts</span>
          <span className="spacer" />
          <span className="dim">fill with</span>
          <button className="btn sm" title="every stage whose clip is ✓'d on the Board (Animate phase), in project order; no stills" onClick={() => setTimeline(approvedClips(p, spec))}>approved clips</button>
          <button className="btn sm" title="every stage in project order: its clip, else its still" onClick={() => setTimeline(everything(p, spec))}>everything</button>
        </div>
        {planErr && <div className="afnote warn">{planErr}</div>}
        {plan && spec.timeline.length > 0 && <EditTimeline name={name} p={p} spec={spec} plan={plan} selected={sel} onSelect={setSel} onChange={change} />}
        {spec.timeline.length === 0 && <div className="dim cmp-empty">the timeline is empty: add stages below</div>}
        <div className="pool"><span className="dim">add</span>
          {p.config.stages.map((s) => <span key={s.id} className="addpair">
            {hasClip(p, spec, s.id) && <button className="btn sm" title={`append #${s.id}'s clip`} onClick={() => add(s.id, "clip")}>+ #{s.id} 🎞</button>}
            {hasStill(p, spec, s.id) && <button className="btn sm" title={`append #${s.id}'s still`} onClick={() => add(s.id, "still")}>+ #{s.id} 🖼</button>}
          </span>)}
        </div>
      </section>

      {sel !== null && <Inspector name={name} p={p} spec={spec} plan={plan} i={sel} onChange={change} onSelect={setSel} />}

      <StyleCard p={p} spec={spec} onChange={change} />

      <section className="card cmp-card cmp-render">
        <div className="row wrap">
          <label className="field cmp-name"><span>output name</span><input placeholder="auto (timestamped)" value={outName} onChange={(e) => setOutName(e.target.value)} /></label>
          <button className={`btn primary cmp-go${editJob ? " rendering" : ""}`} disabled={!!editJob || !plan || !!planErr} onClick={() => void render()}>
            {editJob ? <><span className="spin" />{editJob.status === "queued" ? "Queued" : "Rendering"} {clock(elapsed)}</> : <>Render {plan ? `${plan.total.toFixed(1)}s` : ""}</>}
          </button>
          <span className="dim">{editJob?.progress ? `~${clock(editJob.progress.left)} left` : last?.seconds ? `last render took ${clock(last.seconds)}` : ""}</span>
        </div>
        {editJob?.progress && <div className="jbar"><i style={{ width: `${editJob.progress.fraction * 100}%` }} /></div>}
        {unapproved.length > 0 && <div className="afnote warn">not ✓'d on the Board: {[...new Set(unapproved.map((e) => `#${e.stage}${e.as === "still" ? " (still)" : ""}`))].join(", ")}</div>}
        {msg && <button type="button" className="msg" onClick={() => setMsg("")}>{msg}</button>}
      </section>

      <section className="card cmp-card">
        <div className="cmp-head"><h3>Edits</h3><span className="dim">{edits.length ? `${edits.length} rendered` : "none yet"}</span></div>
        {edits.length > 0 && <div className="editgrid">{edits.map((e) => (
          <EditTile key={e.name} project={name} e={e} isNew={e.mtime > (seen.files[e.name] ?? seen.baseline)}
            onOpen={() => { setSeen((s) => ({ ...s, files: { ...s.files, [e.name]: e.mtime } })); setPlay(e.name); }}
            onDelete={() => { if (confirm(`Delete ${baseName(e.name)}?`)) void api(`/projects/${name}/files/${e.name}`, "DELETE").then(() => proj.refetch()); }} />
        ))}</div>}
        <div className="row cleanup">
          <button className="btn sm danger" disabled={projBusy} title={projBusy ? "a job is running on this project" : "delete every previous version and every preview take but the current one"}
            onClick={() => void cleanupProject(name, () => void qc.invalidateQueries({ queryKey: ["project", name] })).then((m) => { if (m) setMsg(m); })}>Clean up project…</button>
          <span className="dim">once you're happy with the edit: frees the disk space of every earlier version and extra take</span>
        </div>
      </section>
      {playIndex >= 0 && <Lightbox items={edits.map((e) => ({ id: 0, label: baseName(e.name), kind: "clip" as const, src: `/api/projects/${name}/files/${e.name}?v=${e.mtime}` }))} index={playIndex} onIndex={(n) => setPlay(edits[n].name)} onClose={() => setPlay(null)} />}
    </div>
  );
}
