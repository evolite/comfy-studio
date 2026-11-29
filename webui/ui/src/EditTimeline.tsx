import { useRef, useState } from "react";
import type { EditPlan, EditSpec, PlanEntry, Project } from "./api";

/** A planned entry's file as a URL (the version in the query string, so a re-animate shows). */
export function entryUrl(name: string, p: Project, e: PlanEntry): string {
  const folder = e.file.split("/")[0];
  const v = (e.as === "clip" ? p.folders[folder]?.clips : p.folders[folder]?.stills)?.[e.stage] ?? 0;
  return `/api/projects/${name}/files/${e.file}?v=${v}`;
}

/** How a synced clip met its beat, as a chip badge + its tooltip. */
function snapBadge(e: PlanEntry): [string, string, string] | null {
  if (!e.snap) return null;
  if (e.as === "still") return ["", "", `holds ${e.length.toFixed(2)}s, to a beat`];
  const pct = (e.stretch - 1) * 100;
  if (e.snap === "cut") return [`cut ${(e.src_len - e.length).toFixed(1)}s`, "warn", `its end is cut on the last beat it reaches: ${e.length.toFixed(2)}s of its ${e.src_len.toFixed(2)}s play`];
  if (e.snap === "slow") return [`×${e.stretch.toFixed(2)}`, "warn", "shorter than a beat: slowed to fill one"];
  const label = Math.abs(pct) < 0.5 ? "on beat" : `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;
  return [label, "ok", `retimed ×${e.stretch.toFixed(3)} so its end lands on a beat (${e.src_len.toFixed(2)}s → ${e.length.toFixed(2)}s)`];
}

const PPS = [10, 16, 24, 36, 56];  // px per second, the zoom steps

/** The edit's timeline, drawn from its plan: every chip as long as it plays, the beat grid under it, and the music-in marker
 * that drags onto any boundary. Chips drag to reorder; a click selects one for the inspector. */
export default function EditTimeline({ name, p, spec, plan, selected, onSelect, onChange }: {
  readonly name: string; readonly p: Project; readonly spec: EditSpec; readonly plan: EditPlan; readonly selected: number | null;
  readonly onSelect: (i: number) => void; readonly onChange: (s: EditSpec) => void;
}) {
  const [zoom, setZoom] = useState(2);
  const pps = PPS[zoom];
  const [drag, setDrag] = useState<number | null>(null);
  const [markerAt, setMarkerAt] = useState<number | null>(null);  // the boundary index while the marker is dragged
  const lane = useRef<HTMLDivElement>(null);
  const width = Math.max(plan.total * pps, 200);
  const starts = plan.entries.map((e) => e.at);
  const nearestBoundary = (clientX: number) => {
    const r = lane.current!.getBoundingClientRect();
    const t = (clientX - r.left) / pps;
    return starts.reduce((best, s, i) => (Math.abs(s - t) < Math.abs(starts[best] - t) ? i : best), 0);
  };
  const reorder = (to: number) => {
    if (drag === null || drag === to) return setDrag(null);
    const tl = [...spec.timeline];
    const [m] = tl.splice(drag, 1);
    tl.splice(to, 0, m);
    const inAt = spec.music ? spec.music.in_at : 0;
    onChange({ ...spec, timeline: tl, music: spec.music && { ...spec.music, in_at: Math.min(inAt, tl.length - 1) } });
    onSelect(to);
    setDrag(null);
  };
  const ticks = [];
  for (let s = 0; s <= plan.total; s += 5) ticks.push(s);
  const musicAt = markerAt !== null ? starts[markerAt] : plan.music?.at;
  return (
    <div className="etl">
      <div className="etl-tools">
        <span className="dim">{plan.entries.length} shots · {plan.total.toFixed(1)}s{plan.sync ? " · cuts on the beat" : plan.overlap ? ` · ${plan.overlap.toFixed(2)}s transitions` : ""}</span>
        <span className="spacer" />
        <span className="dim">zoom</span>
        <button className="btn sm" disabled={zoom === 0} onClick={() => setZoom(zoom - 1)}>−</button>
        <button className="btn sm" disabled={zoom === PPS.length - 1} onClick={() => setZoom(zoom + 1)}>+</button>
      </div>
      <div className="etl-scroll">
        <div className="etl-inner" style={{ width }} ref={lane}>
          <div className="etl-ruler">{ticks.map((s) => <span key={s} style={{ left: s * pps }}>{Math.floor(s / 60)}:{String(s % 60).padStart(2, "0")}</span>)}</div>
          <div className="etl-music">
            {plan.music && musicAt !== undefined && <>
              <div className="etl-song" style={{ left: musicAt * pps, width: (plan.total - musicAt) * pps }}>♪ {plan.music.track.replace(/\.[a-z0-9]+$/, "")} from {plan.music.song_start.toFixed(1)}s</div>
              <button type="button" className="etl-marker" style={{ left: musicAt * pps }} title="music in: drag onto the boundary the song comes in at"
                onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); setMarkerAt(nearestBoundary(e.clientX)); }}
                onPointerMove={(e) => { if (markerAt !== null) setMarkerAt(nearestBoundary(e.clientX)); }}
                onPointerUp={() => {
                  if (markerAt !== null && spec.music && markerAt !== spec.music.in_at) onChange({ ...spec, music: { ...spec.music, in_at: markerAt } });
                  setMarkerAt(null);
                }}>♪ in</button>
            </>}
          </div>
          <div className="etl-chips">
            {plan.entries.map((e, i) => {
              const badge = snapBadge(e);
              const before = plan.music && i < plan.music.in_at;
              return (
                <button type="button" key={`${i}-${e.stage}`} draggable className={`etl-chip${selected === i ? " sel" : ""}${drag === i ? " dragging" : ""}${before ? " pre" : ""}`}
                  style={{ left: e.at * pps, width: Math.max(e.length * pps - 2, 6) }} onClick={() => onSelect(i)}
                  onDragStart={() => setDrag(i)} onDragOver={(ev) => ev.preventDefault()} onDrop={() => reorder(i)}
                  title={`#${e.stage} ${e.as} · at ${e.at.toFixed(2)}s · plays ${e.length.toFixed(2)}s${badge ? `\n${badge[2]}` : ""}${e.mute ? "\nits sound is muted" : ""}`}>
                  {e.as === "clip" ? <video muted preload="metadata" src={entryUrl(name, p, e)} /> : <img alt="" src={entryUrl(name, p, e)} />}
                  <span className="etl-label"><b>#{e.stage}</b>{e.as === "still" ? " 🖼" : ""}{e.mute ? " 🔇" : ""} {e.length.toFixed(1)}s</span>
                  {badge && badge[0] && <span className={`etl-badge ${badge[1]}`}>{badge[0]}</span>}
                </button>
              );
            })}
          </div>
          <div className="etl-beats">{plan.beats.map((b, k) => <i key={k} className={k % 4 === 0 ? "bar" : ""} style={{ left: b * pps }} />)}</div>
        </div>
      </div>
    </div>
  );
}
