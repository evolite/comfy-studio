import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, type EditSpec } from "./api";
import { useEdit, useProject, useRegistry } from "./hooks";

export type FitOption = { request: number; frames: number; seconds: number; beats: number; coverage: number; recommended: boolean };
export type Fit = { beat_times_file: string; bpm: number; beat: number; start_time: number | null; options: FitOption[] };
export type Audio = { tracks: string[]; beat_files: string[] };

/** The house track's beat file (config.DEFAULT_BEATS, served by /api/registry). */
export const useDefaultBeats = () => useRegistry().data?.default_beats ?? "";
export const beatLabel = (f: string) => f.split("/").pop()!.replace(/^beat_times_/, "").replace(/\.json$/, "");
export const useAudio = () => useQuery({ queryKey: ["audio"], queryFn: () => api<Audio>("/audio") }).data;

/** A beat file's tempo and the clip lengths that land on whole beats of it, on an i2v engine's frame grid. */
export function useBeatFit(file: string, engine = "minimax") {
  return useQuery({ queryKey: ["durations", file, engine], queryFn: () => api<Fit>(`/durations?beat_times_file=${encodeURIComponent(file)}&engine=${engine}`), enabled: !!file }).data;
}

/** Clip lengths that fit this project's edit music (its beat file, else the house track's) on an i2v engine's frame grid
 *  (default: the project's video_engine). */
export function useFit(project: string, engine?: string) {
  const cfg = useProject(project).data?.config;
  const music = useEdit(project).data?.music;
  const def = useDefaultBeats();
  const file = music?.beats ?? def;
  const eng = engine ?? cfg?.video_engine ?? "minimax";
  return { music, file, fit: useBeatFit(file, eng) };
}

export const fitLabel = (o: FitOption) => `${o.seconds}s · ${o.beats} beats${o.coverage !== 1 ? ` (×${o.coverage.toFixed(2)})` : ""}${o.recommended ? " ★" : ""}`;

/** Plays the server-cut preview clip (a few seconds from the beat file's start time) of the track an edit would use.
 *  Web Audio rather than an <audio> element: decoded in memory, nothing to abort mid-load. */
export function PreviewButton({ file, audio, start }: { readonly file: string; readonly audio?: string; readonly start: number | null | undefined }) {
  const ctx = useRef<AudioContext | null>(null);
  const src = useRef<AudioBufferSourceNode | null>(null);
  const token = useRef(0);  // bumped by every stop, so a clip still downloading when stopped never starts
  const [playing, setPlaying] = useState(false);
  const [err, setErr] = useState("");
  const stop = () => {
    token.current++;
    const s = src.current;
    src.current = null;
    if (s) { s.onended = null; try { s.stop(); } catch { /* already stopped */ } }
    setPlaying(false);
  };
  const sel = `${file}|${audio}|${start}`;
  const prev = useRef(sel);
  useEffect(() => { if (prev.current !== sel) { prev.current = sel; stop(); } }, [sel]);
  useEffect(() => () => { token.current++; src.current?.stop(); }, []);
  const toggle = async () => {
    if (playing) return stop();
    setErr("");
    setPlaying(true);
    const mine = ++token.current;
    try {
      const c = (ctx.current ??= new AudioContext());
      const resumed = c.resume();  // called inside the click, so autoplay rules allow it
      const res = await fetch(`/api/audio/clip?beat_times_file=${encodeURIComponent(file)}&audio=${encodeURIComponent(audio ?? "")}&start=${start ?? ""}`);
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.error ?? `HTTP ${res.status}`);
      const buf = await c.decodeAudioData(await res.arrayBuffer());
      await resumed;
      if (token.current !== mine) return;
      const s = c.createBufferSource();
      s.buffer = buf;
      const g = c.createGain(); g.gain.value = 0.05;  // preview at 5% volume
      s.connect(g).connect(c.destination);
      s.onended = () => { src.current = null; setPlaying(false); };
      src.current = s;
      s.start();
    } catch (e) {
      if (token.current === mine) { setErr(e instanceof Error ? `${e.name}: ${e.message}` : String(e)); stop(); }
    }
  };
  return <>
    <button type="button" className="previewbtn" onClick={toggle} title={playing ? "stop" : "play 5s from the start time"}>{playing ? "■" : "▶"}</button>
    {err && <span className="dim musicinfo">{err}</span>}
  </>;
}

const PREVIEW_VOLUME = 0.05;  // previews play at 5% volume
const SCRUB_SECONDS = 5;  // how long a spot plays after you let go of the slider
const mmss = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

/** Where in the song the video starts: drag to hear that spot, let go to set it (onCommit). */
export function StartSlider({ file, audio, value, onCommit, label = "start time" }: { readonly file: string; readonly audio?: string; readonly value: number | null | undefined; readonly onCommit: (s: number) => void; readonly label?: string }) {
  const el = useRef<HTMLAudioElement>(null);
  const timer = useRef<number | undefined>(undefined);
  const [dur, setDur] = useState(0);
  const [pos, setPos] = useState(value ?? 0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => setPos(value ?? 0), [value]);
  const stop = () => { clearTimeout(timer.current); el.current?.pause(); };
  useEffect(() => stop, []);
  const playAt = (s: number) => {
    const a = el.current;
    if (!a) return;
    clearTimeout(timer.current);
    a.volume = PREVIEW_VOLUME;
    a.currentTime = s;
    a.play().catch(() => { /* autoplay blocked until the first click */ });
    timer.current = window.setTimeout(() => a.pause(), SCRUB_SECONDS * 1000);
  };
  const commit = () => { if (pos !== value) onCommit(pos); };
  return (
    <label className="field startslider"><span>{label} <b>{mmss(pos)}</b>{dur > 0 && <span className="dim"> / {mmss(dur)}</span>}</span>
      <span className="row">
        <button type="button" className="previewbtn" title={playing ? "stop" : `play ${SCRUB_SECONDS}s from here`} onClick={() => (playing ? stop() : playAt(pos))}>{playing ? "■" : "▶"}</button>
        <input type="range" min={0} max={dur || Math.max(pos, 1)} step={0.05} value={pos}
          onChange={(e) => { const s = Number(e.target.value); setPos(s); playAt(s); }}
          onPointerUp={commit} onKeyUp={commit} />
      </span>
      <audio /* NOSONAR(S4084): the user's own songs, no captions exist */ ref={el} preload="metadata" src={`/api/audio/track?beat_times_file=${encodeURIComponent(file)}&audio=${encodeURIComponent(audio ?? "")}`}
        onLoadedMetadata={(e) => setDur(e.currentTarget.duration)} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}></audio>
    </label>
  );
}

// xfade transitions for an unsynced edit (make_edit.TRANSITIONS); "cut" = hard cuts
export const TRANSITIONS = ["fade", "fadeblack", "fadewhite", "dissolve", "fadeslow", "smoothleft", "smoothup", "slideleft", "wipeleft",
  "circleopen", "radial", "zoomin", "hblur", "pixelize", "cut"];

/** Save the project's edit spec with a patch (the Compose page and the stage editor share it). */
export function useSaveEdit(name: string) {
  const qc = useQueryClient();
  return async (spec: EditSpec) => {
    const saved = await api<EditSpec>(`/projects/${name}/edit`, "PUT", spec);
    qc.setQueryData(["edit", name], saved);
    return saved;
  };
}

/** The stage editor's music line: the track the edit is cut to (its duration list lands clips on whole beats of it). */
export default function MusicPicker({ name }: { readonly name: string }) {
  const spec = useEdit(name).data;
  const { file, fit } = useFit(name);
  const audio = useAudio();
  const save = useSaveEdit(name);
  if (!spec) return null;
  const m = spec.music;
  const pick = (beats: string) => void save({ ...spec, music: { ...(m ?? { track: null, in_at: 0, volume: 1, duck: 0, ambient: false }), beats } });
  return (
    <div className="musicpicker">
      {m && <PreviewButton file={file} audio={m.track ?? undefined} start={m.start ?? fit?.start_time} />}
      <label className="field"><span>♪ edit music (beats)</span>
        <select value={m ? file : ""} onChange={(e) => (e.target.value ? pick(e.target.value) : void save({ ...spec, music: null }))}>
          <option value="">no music</option>
          {(audio?.beat_files ?? [file]).map((f) => <option key={f} value={f}>{beatLabel(f)}</option>)}
        </select>
      </label>
      {m && fit && <span className="dim musicinfo">{fit.bpm} BPM · a bar = {(fit.beat * 4).toFixed(2)}s</span>}
    </div>
  );
}
