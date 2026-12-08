#!/usr/bin/env python3
"""
The edit of a project, driven by its edit spec (project.json "edit"; the web UI's Compose page writes it): a timeline of
whole clips and stills, the music over them, and how they join.

    python3 video/make_edit.py data/pipelines/<run> [--spec FILE] [--out-name NAME] [--plan]

--plan prints the timing plan as JSON and renders nothing (the Compose page draws its timeline from the same plan_edit()).

The spec (every key optional; DEFAULTS fills the rest):
    timeline    [{"stage": N, "as": "clip"|"still", "mute": bool, "beats": n (a still, synced), "fit", "focus": {"x", "y"},
                "in", "out" (a clip's in/out points, source s), "j", "l", "dip" (s)}, ...]: play order, repeats ok (a stage
                can play twice with different trims). Hard cuts only: j = the shot's sound starts this much before its
                picture (a J cut), l = it runs on this much under the next shot (an L cut). dip = a dip to black into
                this shot (the one before fades out over half of it, this one fades up over the other half). fit = how the shot sits in the frame (FITS): "fill" crops it to fill around its focus,
                "pan" drifts the crop slowly left to right across it (top to bottom for a tall shot), centred on the
                focus, "float" shows it whole as a card over its own blur, "breakout" floats it, then snaps to fill on its
                next beat (unsynced: halfway) and pans from there. Default: fill, or a pan for a shot whose shape is far
                from the frame's (16:9 in 9:16). focus 0-1, default the middle, a bit above centre.
                A clip is <project>/cut/videos/stage_N.mp4 when the stage was trimmed in the board's Cut phase, else
                <source.clips>/videos/stage_N.mp4; a still is <source.stills>/stage_N.png.
    source      {"clips": "interp", "stills": "hires"}: the folders those come from.
    music       null = no music; else {"beats": "audio/<song>.json", "track": audio file (default: the .mp3 beside the
                beats), "start": s into the song (default: the beat file's start_time), "in_at": timeline index the song
                comes in at, "volume", "duck" (0-1), "ambient" (sounds like a speaker in the room)}.
    sync        true: from the music in on, every cut lands on a beat (see below); false: the music only lies over.
    transition  {"type": one of TRANSITIONS ("cut" = hard cuts), "seconds"}: how entries join when the edit isn't synced.
    clip_volume, fade_in, fade_out, still_seconds (an unsynced still's hold),
    frame       "auto" (the first shot's proportions, 1080 wide) or one of FRAMES ("9:16", "4:5", "1:1", "16:9").
    ambience    hard cuts only: [{"track": audio file in data/, "from": entry, "to": entry, "volume"}, ...]: a bed looped
                under entries from..to (default: all), faded in and out, so the sound runs on across the cuts.
    handheld    {"on", "amount"}: a natural handheld camera on every shot (slow sway, a little wobble and roll, different
                per shot); amount scales it (1 = subtle; toward 3 a hand tremor comes in on top of the sway).
    punch       {"on", "every": n, "zoom"}: synced, every nth beat inside a shot (not a pan or a float: those show the whole
                picture) snaps the zoom in to `zoom` (with a flare),
                the next one back out, and so on: a punch only reads inside a shot that keeps playing, never at its cut.
    polaroid    {"on": stills as Instax cards, "collage": [stage ids] = the outro pile, "size": card px, "beats": beats between
                landings, "sounds": camera sounds at impacts, "sound_volume"}.

Timing (plan_edit): every clip plays from its in to its out point (default: whole; the board's Cut phase trim is a cut/ file). The entries before music.in_at play at their own
speed with only their own sound; the song comes in on the first frame of entry in_at, from music.start. Synced, each later
boundary moves to the nearest beat: the clip is retimed to fill its slot when that takes at most RETIME (10 %), else it is cut
on the last beat it reaches (never frozen); a clip shorter than a beat is slowed to one. A still holds `beats` beats.
Unsynced, the entries join with the transition and the music only lies over them; with hard cuts ("cut") each shot's sound
is cut on its own (J/L, a short fade at each sound cut) over the ambience beds: the short-film grammar. Every clip keeps its own sound under the
music (muted per entry), retimed with the picture; the music can duck under it.

Look: a warm grade, vignette and grain on every shot; synced, a motion-blur + chromatic-aberration flare on each beat cut;
stills drift (Ken-Burns) or, as polaroids, drop in as cards. The edit is 48 fps when every clip is interpolated (interp/),
else 30. Output: <project>/edits/<out-name>.mp4.
"""

import argparse
import bisect
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root: config.py
sys.path.insert(0, str(HERE.parent / "pipeline"))
import config  # noqa: E402
import events  # noqa: E402
import polaroid  # noqa: E402  # video/, beside this file
FPS = 30  # the edit's frame rate; make_edit() raises it to HI_FPS when every clip is interpolated (edit_fps)
HI_FPS = 48  # RIFE x2 of the 24 fps i2v clips (video/interpolate.py): render at their own rate, no frame dropping
FADE_OUT = 0.5  # seconds the music fades out over at the end of the edit (--fade-out; 0 = hard stop)
WIDTH, HEIGHT = 1080, 1920  # the edit's frame; set_frame() sets it from the plan's (frame_size)
FRAMES = {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080), "16:9": (1920, 1080)}
AFMT = "aformat=sample_rates=48000:channel_layouts=stereo"  # every audio input is brought to this before mixing
AOUT = "[aout]"  # the filter graph's final audio pad
# --ambient-music: band-limit to a small speaker, narrow the stereo, add early room reflections, then drop the level so a
# loud master lands ~8 dB under typical clip audio (measured: -8 dB mean track -> ~-28 dB); --music-volume scales on top
AMBIENT_MUSIC = "highpass=f=200,lowpass=f=5000,extrastereo=m=0.4,aecho=0.8:0.6:35|70:0.3|0.2,volume=0.4"
# zoompan snaps its crop window to whole pixels each frame, so zooming/panning a
# 1080-wide frame makes edges crawl/shimmer and punch-ins soft. Zoom on a frame
# SUPERSAMPLE x larger and let zoompan scale down to the output size instead.
SUPERSAMPLE = 2

DEFAULT_BEAT_TIMES = config.data_path(config.DEFAULT_BEATS)


def load_beats(path):
    """(beat_times, start_time) from an audio/*.json beat file: {"start_time": s, "beats": [s, ...]} (older files: "drop_time")."""
    data = json.loads(Path(path).read_text())
    return data["beats"], data.get("start_time", data.get("drop_time"))

FITS = ("fill", "pan", "float", "breakout")
FOCUS = (0.5, 0.45)  # a shot's default focus (x, y): the middle, a bit above centre
MISFIT = 1.5  # a shot whose aspect is this far from the frame's (either way) gets the cross-shape default fit
PUNCH_OVER, PUNCH_SETTLE = 0.12, 6  # a punch snaps this much past its zoom and settles onto it over these frames
CARD = 0.94  # a floating shot's share of the frame's width/height
PAN_SPEED = 0.12  # a pan's steady speed, in frame widths (heights, for a tilt) per second
# handheld: a slow drift (grows with the amount) plus a hand tremor (grows with its square, so it is only there at the high end,
# and comes and goes with a slow envelope). Sway in shares of the frame's width, roll in radians; each motion is a sum of
# incommensurate sines (Hz, weight; weights sum to 1) so it never visibly repeats.
HANDHELD_DRIFT, HANDHELD_TREMOR, HANDHELD_ROLL, HANDHELD_ROLL_TREMOR = 0.007, 0.0015, 0.0025, 0.0008
HANDHELD_X = ((0.31, 0.6), (0.83, 0.4))
HANDHELD_Y = ((0.23, 0.55), (0.71, 0.45))
HANDHELD_R = ((0.17, 0.7), (0.57, 0.3))
TREMOR_X = ((2.1, 0.5), (3.7, 0.3), (5.3, 0.2))
TREMOR_Y = ((1.8, 0.5), (3.1, 0.3), (4.9, 0.2))
TREMOR_R = ((2.6, 0.6), (4.3, 0.4))
TREMOR_ENVELOPE = 0.13  # Hz: the tremor swells and fades between 40% and 100%


@dataclass
class Cut:
    clip: Path
    frames: int
    direction: str = "in"  # a still's drift: zoom in or out
    stretch: float = 1.0  # clip retime factor (>1 = slower) to fill the slot
    seg: int = 0          # the timeline entry it plays (its sound is placed per entry)
    flare: bool = False   # motion-blur + chromatic-aberration burst at the cut (a beat cut)
    stage: int = 0
    mute: bool = False
    fit: str = "fill"     # FITS
    focus: tuple = FOCUS
    shape: tuple = (1, 1)  # the source's (w, h)
    punches: tuple = ()   # frames inside the shot where the beat punch snaps (in, out, in, ...)
    punch_zoom: float = 1.3
    pop: int | None = None  # breakout: the frame the floating card snaps to fill
    handheld: float = 0.0  # the handheld camera's amount (0 = a locked-off camera)
    src_in: float = 0.0   # a clip's in point: seconds of the source skipped before the shot starts
    j: float = 0.0        # its sound starts this much before its picture (a J cut; hard-cut edits only)
    l: float = 0.0        # its sound runs this much past its picture (an L cut; hard-cut edits only)
    dip_in: float = 0.0   # s the picture fades up from black at its start (a dip to black from the shot before)
    dip_out: float = 0.0  # s it fades down to black at its end

def durations_to_frame_counts(durations):
    """Integer frame counts from CUMULATIVE frame boundaries, not per-clip
    rounding: independent rounding lets half-frame errors stack in one
    direction over dozens of cuts (audible drift), and handing ffmpeg a float
    duration (-t 0.9333...) can floor a frame short. Integer counts fed to
    -frames:v avoid both."""
    counts, total, prev = [], 0.0, 0
    for d in durations:
        total += d
        boundary = max(round(total * FPS), prev + 1)  # never a 0-frame clip
        counts.append(boundary - prev)
        prev = boundary
    return counts

def _pick_sources(clips, pngs, root_pngs, order, as_still, stills) -> tuple:
    """({stage: file}, stage order) for the requested sources: as_still mixes stills and clips, else one kind for all."""
    if as_still:
        ids = order if order is not None else sorted(set(clips) | set(as_still))
        return {n: (pngs if n in as_still else clips).get(n) for n in ids}, ids
    files = clips if clips and not stills else root_pngs  # stills (without as_still) always come from the root
    ids = order if order is not None else sorted(files)
    return {n: files.get(n) for n in ids}, ids


CUT_FOLDER = "cut"  # video/cut_clip.FOLDER


def project_root(pipeline_dir) -> Path:
    """The project a folder belongs to: pipeline_dir itself when it holds project.json, else its parent (interp/, hires/, ...)."""
    pipeline_dir = Path(pipeline_dir)
    return pipeline_dir if (pipeline_dir / "project.json").exists() else pipeline_dir.parent


def stage_sources(pipeline_dir, stills=False, order=None, as_still=(), stills_dir=None):
    """videos/stage_N.mp4 clips in stage-number order, or stage_N.png stills if the
    run has no clips (or stills=True). Only stage_<int> names count, so extras
    like stage_21a_facial_before.png are ignored. --order overrides the sequence
    (repeats/drops allowed) without renaming files. as_still mixes the two: those
    stages use stills_dir/stage_N.png (default pipeline_dir), every other one its clip.
    A stage trimmed in the board's Cut phase (<project>/cut/videos/stage_N.mp4) plays its cut instead of the folder's clip."""
    def found(folder, ext):
        return {int(p.stem[6:]): p for p in folder.glob(f"stage_*.{ext}") if p.stem[6:].isdigit()}

    clips, pngs = found(pipeline_dir / "videos", "mp4"), found(Path(stills_dir or pipeline_dir), "png")
    clips |= found(project_root(pipeline_dir) / CUT_FOLDER / "videos", "mp4")  # a stage's cut (the board's Cut phase) replaces its clip
    pick, ids = _pick_sources(clips, pngs, found(pipeline_dir, "png"), order, as_still, stills)
    missing = [n for n in ids if pick[n] is None]
    if missing:
        raise FileNotFoundError(f"stage(s) {missing} have no {'still/clip' if as_still else 'file'} in {pipeline_dir}"
                                + (f" (stills from {stills_dir})" if as_still and stills_dir else ""))
    return [pick[n] for n in ids]


RETIME = 0.10  # a synced clip is retimed by at most this much to land its end on a beat; past it, it is cut on a beat instead
MAX_STRETCH = 1.4  # a clip shorter than a beat may be slowed this much to fill one
CSV_DUR = "csv=p=0"  # ffprobe "-of" format: bare value, no header (shared by every probe)


def _probe(path, entries, stream=None) -> str:
    args = ["ffprobe", "-v", "error", *(["-select_streams", stream] if stream else []), "-show_entries", entries, "-of", CSV_DUR, str(path)]
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()


@lru_cache(maxsize=None)
def _duration(path: str, mtime: float) -> float:
    return float(_probe(path, "format=duration"))


def clip_duration(path) -> float:
    """A clip's length in seconds (cached per file version: a re-animate replaces the file under the same path)."""
    return _duration(str(path), Path(path).stat().st_mtime)


usable_duration = clip_duration  # the edit plays a clip whole; trims are cut/ files of their own


@lru_cache(maxsize=None)
def _has_audio(path: str, mtime: float) -> bool:
    return bool(_probe(path, "stream=codec_type", "a"))


def has_audio(path) -> bool:
    return _has_audio(str(path), Path(path).stat().st_mtime)


@lru_cache(maxsize=None)
def _fps(path: str, mtime: float) -> float:
    num, den = _probe(path, "stream=r_frame_rate", "v:0").split("/")
    return int(num) / int(den)


def clip_fps(path) -> float:
    return _fps(str(path), Path(path).stat().st_mtime)


@lru_cache(maxsize=None)
def _size(path: str, mtime: float) -> tuple:
    if path.endswith(".png"):
        from PIL import Image
        return Image.open(path).size
    w, h = _probe(path, "stream=width,height", "v:0").split(",")[:2]
    return int(w), int(h)


def source_size(path) -> tuple:
    """A clip's or still's (w, h)."""
    return _size(str(path), Path(path).stat().st_mtime)


def collage_stills(folder, stages) -> list:
    """The collage's stage_N.png files from folder, in the given order."""
    files = [Path(folder) / f"stage_{n}.png" for n in stages]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"collage: no {', '.join(missing)} in {folder}")
    return files


def build_clip(cut, out_path, audio=False):
    """Render one shot to its own file (audio=True keeps the clip's sound, for the unsynced one-pass join)."""
    if POLAROID and cut.clip.suffix == ".png":
        return build_polaroid_still(cut, out_path)
    source, graph = cut_filters(cut)
    sound = ["-map", "0:v", "-map", "0:a", "-c:a", "aac"] if audio and cut.clip.suffix == ".mp4" and has_audio(cut.clip) else ["-an"]
    if len(sound) > 1 and cut.src_in > 0:
        sound += ["-af", f"atrim=start={cut.src_in:.4f},asetpts=PTS-STARTPTS"]
    subprocess.run(["ffmpeg", "-y", *source, "-vf", graph, "-frames:v", str(cut.frames), *sound, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-preset", "veryfast", "-threads", "2", str(out_path), "-loglevel", "error"], check=True)


def plain(cut) -> bool:
    """A clip that only needs a static crop: it can be graded inline in the unsynced one-pass join."""
    return cut.clip.suffix == ".mp4" and cut.fit == "fill" and not cut.punches and cut.pop is None


def _drift(cut) -> str:
    """A still's Ken-Burns zoom: a snap past 1.0 at the cut, a spring back, then a ramp in or out to its end so it never stops
    before the cut, with a gentle pulse on top."""
    n = cut.frames
    target = 1.02 if cut.direction == "in" else 1.0
    drift = f"(1.03+({target}-1.03)*((on-4)/{max(n - 5, 1)}))"
    base = f"if(lte(on\\,1),1.02-0.02*on,if(lte(on\\,4),1.0+0.01*(on-1),{drift}))"
    return f"(({base})+0.009*sin(2*PI*on/{max(n, 1)}))"


def _punch(cut) -> str | None:
    """The beat punches' zoom: from each punch on, alternately snap PUNCH_OVER past punch_zoom and settle onto it, or back to 1."""
    if not cut.punches:
        return None
    z, expr = cut.punch_zoom, "1"
    for k, b in enumerate(cut.punches):
        seg = f"({z}+{z * PUNCH_OVER:.4f}*pow(max(0\\,1-(on-{b})/{PUNCH_SETTLE})\\,2))" if k % 2 == 0 else "1"
        expr = f"if(gte(on\\,{b})\\,{seg}\\,{expr})"
    return expr


def _zoom(cut) -> str | None:
    """zoompan's zoom of the shot: a still's drift times the punches; None = the shot doesn't zoom."""
    parts = [z for z in (_drift(cut) if cut.clip.suffix == ".png" else None, _punch(cut)) if z]
    return "*".join(f"({z})" for z in parts) or None


def _cover_crop(cut, w, h) -> tuple:
    """(scaled w, scaled h, crop x, crop y): the source scaled to cover w x h, cropped where its focus sits nearest the middle."""
    s = max(w / cut.shape[0], h / cut.shape[1])
    sw, sh = cut.shape[0] * s, cut.shape[1] * s
    return sw, sh, min(max(cut.focus[0] * sw - w / 2, 0), sw - w), min(max(cut.focus[1] * sh - h / 2, 0), sh - h)


def _cover(w, h) -> str:
    return f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos"


def _pan_from(centre, span, travel) -> float:
    """Where a pan of `travel` px starts so it runs centred on the focus (centre = the crop's offset there), inside 0..span."""
    travel = min(travel, span)
    return min(max(centre - travel / 2, 0), span - travel)


def _fill(cut) -> str:
    """The shot cropped to fill the frame. Moving (a pan, a zoom) it works on a frame SUPERSAMPLE x larger so the crop window's
    whole-pixel steps don't crawl. A pan (and a breakout, once it pops) travels left to right (a tall shot: top to bottom) at
    a steady PAN_SPEED, centred on the focus, so short and long shots drift alike."""
    zoom = _zoom(cut)
    pans = cut.fit in ("pan", "breakout")
    if not pans and not zoom:
        _, _, x, y = _cover_crop(cut, WIDTH, HEIGHT)
        return f"{_cover(WIDTH, HEIGHT)},crop={WIDTH}:{HEIGHT}:{int(x)}:{int(y)}"
    w, h = WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE
    sw, sh, x, y = _cover_crop(cut, w, h)
    cx, cy = (cut.focus[0] * sw - x) / w, (cut.focus[1] * sh - y) / h  # the focus inside the crop: the zoom's centre
    xs = f"{int(x)}"
    ys = f"{int(y)}"
    if pans:
        start = cut.pop or 0
        frames = max(cut.frames - 1 - start, 1)
        e = f"clip((n-{start})/{frames}\\,0\\,1)"
        travel = PAN_SPEED * w * frames / FPS  # supersampled px
        if sw - w > sh - h:  # a wide shot pans left to right, a tall one (in a wide frame) tilts top to bottom
            a = _pan_from(cut.focus[0] * sw - w / 2, sw - w, travel)
            xs, cx = f"'{a:.1f}+{min(travel, sw - w):.1f}*{e}'", 0.5
        else:
            a = _pan_from(cut.focus[1] * sh - h / 2, sh - h, travel)
            ys, cy = f"'{a:.1f}+{min(travel, sh - h):.1f}*{e}'", 0.5
    chain = f"{_cover(w, h)},crop={w}:{h}:{xs}:{ys}"
    if not zoom:
        return f"{chain},scale={WIDTH}:{HEIGHT}:flags=lanczos"
    zx = f"min(max({cx:.4f}*iw-iw/zoom/2\\,0)\\,iw-iw/zoom)"
    zy = f"min(max({cy:.4f}*ih-ih/zoom/2\\,0)\\,ih-ih/zoom)"
    return f"{chain},zoompan=z='{zoom}':d=1:x='{zx}':y='{zy}':s={WIDTH}x{HEIGHT}:fps={FPS}"


def _framing(cut) -> str:
    """The filtergraph that puts the source into the WIDTH x HEIGHT frame by its fit: a float is the whole shot as a card over
    its own blurred copy; a breakout lays the fill over that from its pop frame on (both layers frame-sized, a hard snap)."""
    if cut.fit not in ("float", "breakout"):
        return _fill(cut)
    s = min(WIDTH * CARD / cut.shape[0], HEIGHT * CARD / cut.shape[1])
    cw, ch = 2 * round(cut.shape[0] * s / 2), 2 * round(cut.shape[1] * s / 2)
    bw, bh = WIDTH // 4, HEIGHT // 4  # blurred small, then scaled up: cheap
    bg = f"{_cover(bw, bh)},crop={bw}:{bh},boxblur=12:2,scale={WIDTH}:{HEIGHT},eq=brightness=-0.12:saturation=1.15"
    card = f"scale={cw}:{ch}:flags=lanczos"
    if cut.fit == "float":
        return f"split=2[fb][fc];[fb]{bg}[fbg];[fc]{card}[fcard];[fbg][fcard]overlay=(W-w)/2:(H-h)/2"
    return (f"split=3[fb][fc][ff];[fb]{bg}[fbg];[fc]{card}[fcard];[fbg][fcard]overlay=(W-w)/2:(H-h)/2[ffloat];"
            f"[ff]{_fill(cut)}[ffill];[ffloat][ffill]overlay=0:0:enable='gte(n\\,{cut.pop})'")


def _handheld(cut) -> list:
    """A handheld camera over the framed shot: enlarge it just enough that no edge shows, roll it a little, then crop the frame
    back out with a moving offset. Each shot gets its own phases (from its timeline position), so cuts don't repeat the same move."""
    if cut.handheld <= 0:
        return []
    rng = np.random.default_rng(1000 + cut.seg)
    def wave(parts, amp):
        return "+".join(f"{amp * w:.5f}*sin(2*PI*({f}*n/{FPS}+{rng.random():.3f}))" for f, w in parts)
    def env():
        return f"(0.7+0.3*sin(2*PI*({TREMOR_ENVELOPE}*n/{FPS}+{rng.random():.3f})))"
    a = cut.handheld
    drift, tremor = HANDHELD_DRIFT * a * WIDTH, HANDHELD_TREMOR * a * a * WIDTH
    roll, roll_tremor = HANDHELD_ROLL * a, HANDHELD_ROLL_TREMOR * a * a
    reach, tilt = drift + tremor, roll + roll_tremor  # the most the frame ever moves (px) and rolls (rad)
    grow = max((WIDTH + HEIGHT * tilt + 2 * reach) / WIDTH, (HEIGHT + WIDTH * tilt + 2 * reach) / HEIGHT)
    ow, oh = 2 * round(WIDTH * grow / 2 + 1), 2 * round(HEIGHT * grow / 2 + 1)
    def move(slow, fast, amp, amp_fast):
        return f"{wave(slow, amp)}+{env()}*({wave(fast, amp_fast)})"
    return [f"scale={ow}:{oh}:flags=bicubic",
            f"rotate=a='{move(HANDHELD_R, TREMOR_R, roll, roll_tremor)}':fillcolor=black",
            f"crop={WIDTH}:{HEIGHT}:'(iw-ow)/2+{move(HANDHELD_X, TREMOR_X, drift, tremor)}'"
            f":'(ih-oh)/2+{move(HANDHELD_Y, TREMOR_Y, drift, tremor)}'"]


def _flare(cut) -> list:
    """Motion-blur streak + chromatic-aberration burst at a beat cut and the breakout's pop; a punch gets only the aberration
    (the blur switching off a few frames after the snap read as a second jolt). The streak is a horizontal avgblur, frame by
    frame: tmix buffered two frames and put the whole shot two frames behind its beat."""
    cuts = ([0] if cut.flare else []) + ([cut.pop] if cut.pop is not None else [])
    hits = cuts + list(cut.punches)
    def on(at, secs):
        return "+".join(f"between(n\\,{h}\\,{h + round(secs * FPS)})" for h in at)
    return ([f"avgblur=sizeX=14:sizeY=1:enable='{on(cuts, 0.1)}'"] if cuts else []) + \
        ([f"rgbashift=rh=3:rv=1:bh=-3:bv=-1:enable='{on(hits, 0.18)}'"] if hits else [])  # subtle: at 12px it read as rainbow edges on hair


def cut_filters(cut):
    """(ffmpeg input args, video filtergraph) that turn the cut's source into its framed, graded WIDTH x HEIGHT frames."""
    filters = [
        *([f"trim=start={cut.src_in:.4f}", "setpts=PTS-STARTPTS"] if cut.src_in > 0 else []),
        *([f"setpts=PTS*{cut.stretch:.5f}"] if abs(cut.stretch - 1.0) > 1e-6 else []),
        f"fps={FPS}",  # MiniMax clips are 24fps; resample so the frame math (zoompan's "on", n) matches the edit's
        # If the clip runs out, hold its last frame: -frames:v is only a max, and a short shot would push every later cut off the beat.
        "tpad=stop_mode=clone:stop_duration=10",
        _framing(cut),
        *_handheld(cut),
        "setsar=1",
        "eq=saturation=1.08:contrast=1.04:brightness=0.035:gamma=1.08",  # warm, rich grade; gamma/brightness lift keep it from reading dark
        "colorbalance=rm=0.025:gm=0.0:bm=-0.03:rs=0.015:bs=-0.015",
        "vignette=angle=PI/10",  # SMALLER angle = weaker vignette (default PI/5, max PI/2 = near-black corners)
        "noise=alls=10:allf=t+u",
        *_flare(cut),
        f"setpts=N/{FPS}/TB",  # even timestamps, frame by frame: a gap would make the concat run long
        *([f"fade=t=in:d={cut.dip_in:.3f}"] if cut.dip_in > 0 else []),
        *([f"fade=t=out:st={cut.frames / FPS - cut.dip_out:.4f}:d={cut.dip_out:.3f}"] if cut.dip_out > 0 else []),
    ]
    if cut.clip.suffix == ".png":
        source = ["-loop", "1", "-framerate", str(FPS), "-i", str(cut.clip)]  # still: loop it for the shot's length
    else:
        source = ["-i", str(cut.clip)]
    return source, ",".join(filters)


def voice_segments(cuts, muted=()):
    """One entry per clip with its own audio: (clip, edit start s, edit length s, source start s, source length s, atempo).
    A retimed clip gets atempo = 1/stretch to stay in step with its picture; a clip cut on a beat stops with it."""
    segs, t = [], 0
    for c in cuts:
        voiced = c.clip.suffix == ".mp4" and not c.mute and c.stage not in muted and has_audio(c.clip)
        if voiced:
            edit_len = c.frames / FPS
            segs.append((c.clip, t / FPS, edit_len, c.src_in, min(edit_len / c.stretch, clip_duration(c.clip) - c.src_in), 1 / c.stretch))
        t += c.frames
    return segs

POLAROID = {}  # {"size": px or None} while --polaroid is on: build_clip renders stills as cards
SFX_EXT = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
SFX_LEVEL_DB = -14.0  # every card sound is levelled to this mean volume before --card-sound-volume (the music sits near -8)
SFX_LEAD = 0.03  # a card sound starts this much before the impact (the attack of a shutter/thud reads as on time)
COLLAGE_HOLD_BEATS = 4  # beats the finished pile holds after the last card lands
COLLAGE_EVERY, COLLAGE_HOLD = 0.9, 2.5  # no-music edit: seconds between landings, and the hold after the last one


def _stage_id(path) -> int:
    stem = Path(path).stem
    return int(stem[6:]) if stem[6:].isdigit() else 0


def polaroid_card(still: Path):
    return polaroid.make_card(Path(still), polaroid.caption_for(_stage_id(still)), _stage_id(still))


def build_polaroid_still(cut, out_path):
    """A still as one card dropping onto its own blurred copy: the impact lands on the cut's first frame, no developing."""
    polaroid.render_collage([polaroid_card(cut.clip)], polaroid.blurred_background(cut.clip), cut.frames, FPS,
                            [-round(polaroid.LAND * 0.6)], out_path, push=0.04, develop_s=0, seed=_stage_id(cut.clip),
                            post_filters=polaroid.POST, card_w=POLAROID.get("size") or 900)


def build_collage(stills, frames, land_at, out_path, card_size):
    """The outro: the stills' cards pile up over a blurred copy of the last one, exactly `frames` long."""
    cards = [polaroid_card(f) for f in stills]
    return polaroid.render_collage(cards, polaroid.blurred_background(stills[-1]), frames, FPS, land_at, out_path,
                                   post_filters=polaroid.POST, card_w=card_size, seed=len(stills))

def mux(clip_paths, build_dir, audio, audio_start, total_dur, out_path, voices=(), clip_volume=1.0, music_f="", duck=0.0, fade_out=FADE_OUT,
        music_delay=0.0):
    """Picture + music (through the filter chain music_f, e.g. a volume or AMBIENT_MUSIC; it comes in music_delay s into
    the edit) + the voices under it."""
    if music_delay > 0:
        music_f = ",".join(f for f in (music_f, f"adelay={round(music_delay * 1000)}:all=1,apad") if f)
    fade = min(max(0.0, fade_out), total_dur)
    fade_f = f"afade=t=out:st={total_dur - fade:.3f}:d={fade:.3f}" if fade > 0 else ""  # applied to the final mix
    concat_list = build_dir / "concat_list.txt"
    concat_list.write_text("".join(f"file '{p.name}'\n" for p in clip_paths))
    silent = build_dir / "_silent_concat.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-c", "copy", str(silent), "-loglevel", "error"], check=True)
    if not voices:
        af = ",".join(f for f in (music_f, fade_f) if f)
        subprocess.run(["ffmpeg", "-y", "-i", str(silent), "-ss", str(audio_start), "-i", str(audio),
                        "-map", "0:v", "-map", "1:a", "-t", str(total_dur), "-c:v", "copy", *(["-af", af] if af else []),
                        "-c:a", "aac", "-b:a", "192k", *([] if music_delay > 0 else ["-shortest"]), str(out_path), "-loglevel", "error"], check=True)
        return
    # inputs: 0 = picture, 1 = music, 2.. = one per voiced appearance
    inputs = ["-i", str(silent), "-ss", str(audio_start), "-i", str(audio)]
    voice_inputs, chains = _voice_chains(voices, clip_volume)
    inputs += voice_inputs
    chains += _music_mix_chains(music_f, fade_f, duck)
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(chains), "-map", "0:v", "-map", AOUT,
                    "-t", str(total_dur), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(out_path), "-loglevel", "error"], check=True)


def _voice_chains(voices, clip_volume):
    """mux: one -i per voiced appearance (inputs 2..) and the filter chains that trim, time-stretch and place each, mixed into [voice]."""
    inputs, chains = [], []
    for k, (clip, start, _edit_len, src_start, src_len, tempo) in enumerate(voices):
        inputs += ["-i", str(clip)]
        tempo_f = f",atempo={tempo:.5f}" if abs(tempo - 1) > 1e-3 else ""
        chains.append(f"[{k + 2}:a]atrim=start={src_start:.4f}:duration={src_len:.4f},asetpts=PTS-STARTPTS{tempo_f},{AFMT},"
                      f"volume={clip_volume},adelay={round(start * 1000)}:all=1[v{k}]")
    n = len(voices)
    chains.append(f"{''.join(f'[v{k}]' for k in range(n))}amix=inputs={n}:normalize=0:duration=longest,apad[voice]" if n > 1
                  else "[v0]apad[voice]")
    return inputs, chains


def _music_mix_chains(music_f, fade_f, duck):
    """mux: the music (input 1, through music_f) under [voice], ducked by it when duck > 0, limited and faded into [aout]."""
    fade = f",{fade_f}" if fade_f else ""
    chains = [f"[1:a]{AFMT}{',' + music_f if music_f else ''}[music]"]
    if duck <= 0:
        return chains + [f"[music][voice]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95{fade}[aout]"]
    return chains + ["[voice]asplit=2[vkey][vmix]",
                     f"[music][vkey]sidechaincompress=threshold=0.02:ratio={2 + 10 * duck:.2f}:attack=20:release=350[ducked]",
                     f"[ducked][vmix]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95{fade}[aout]"]

EDIT_NICE = 15  # scheduling priority of the render (19 = lowest)
CPU_SHARE = 0.375  # share of the physical cores the edit renders on (with their SMT siblings); the rest stay free for other work


def edit_cpus():
    """Logical CPUs to render on: CPU_SHARE of the physical cores, each with all its hardware threads, so the cores left out stay
    completely idle (pinning half the logical CPUs would still load every core through its sibling)."""
    cpus = sorted(os.sched_getaffinity(0))
    cores = {}
    for c in cpus:
        try:
            key = Path(f"/sys/devices/system/cpu/cpu{c}/topology/core_id").read_text().strip(), \
                  Path(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id").read_text().strip()
        except OSError:
            key = (str(c), "0")
        cores.setdefault(key, []).append(c)
    groups = list(cores.values())
    keep = groups[:max(1, int(len(groups) * CPU_SHARE))]
    return [c for g in keep for c in g]


def _render_pool() -> list:
    """Pin this process (the ffmpeg children inherit it) to an idle share of the cores, at low priority; returns the CPUs."""
    cpus = edit_cpus()
    os.sched_setaffinity(0, cpus)
    os.nice(EDIT_NICE)  # a render yields to anything interactive
    return cpus


def edit_fps(clips):
    """HI_FPS when every video source is a clip at HI_FPS or more (an interp/ folder), else the default FPS: 24 fps clips keep the
    30 fps edit. Stills loop at any rate, so they don't count (an all-stills edit stays at 30)."""
    videos = [c for c in clips if c.suffix == ".mp4"]
    if videos and all(clip_fps(c) >= HI_FPS for c in videos):
        return HI_FPS
    return 30

def card_sound_files() -> list:
    files = sorted(f for f in config.POLAROID_SFX_DIR.glob("*") if f.suffix.lower() in SFX_EXT)
    if not files:
        raise FileNotFoundError(f"card sounds: no sound files in {config.POLAROID_SFX_DIR} -- put a few camera sounds there "
                                f"(shutter, flash, film eject...; {', '.join(SFX_EXT)})")
    return files


def card_times(cuts, overlap=0, collage_land=(), collage_start=None) -> list:
    """Edit seconds of every card impact: each polaroid still's first frame (its card hits on it) and each collage landing.
    overlap = frames each later cut overlaps the one before (a no-music edit's transitions)."""
    if not POLAROID and not collage_land:
        return []
    times, start, drop = [], 0, round(polaroid.LAND * 0.6)
    for k, c in enumerate(cuts):
        begin = start - k * overlap
        if POLAROID and c.clip.suffix == ".png":
            times.append(begin / FPS)
        if c.clip.name == "_collage":
            collage_start = begin
        start += c.frames
    if collage_land:
        times += [(collage_start + la + drop) / FPS for la in collage_land]
    return sorted(times)


@lru_cache(maxsize=None)
def sfx_gain_db(path: Path) -> float:
    """dB that brings the file's sound (leading silence cut) to SFX_LEVEL_DB mean volume, so files of any loudness sit alike."""
    r = subprocess.run(["ffmpeg", "-i", str(path), "-af", "silenceremove=start_periods=1:start_threshold=-40dB,volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True)
    mean = next((float(l.split("mean_volume:")[1].split()[0]) for l in r.stderr.splitlines() if "mean_volume:" in l), SFX_LEVEL_DB)
    return SFX_LEVEL_DB - mean


def add_card_sounds(out_path: Path, times, volume, seed=0):
    """Mix a camera sound into the finished edit at each time: the files are dealt out shuffled so neighbours differ, and every
    play is varied (pitch/speed +-8%, a random high- or low-cut, level) so even one file never repeats exactly. Each file's
    leading silence is cut, so the sound starts on its hit. The picture is copied as is."""
    files, rng = card_sound_files(), np.random.default_rng(seed)
    deck = []
    inputs, chains = ["-i", str(out_path)], []
    fmt = AFMT
    for k, t in enumerate(times):
        if not deck:
            deck = list(rng.permutation(len(files)))
        f = files[deck.pop()]
        inputs += ["-i", str(f)]
        gain = volume * rng.uniform(0.75, 1.1) * 10 ** (sfx_gain_db(f) / 20)
        pitch = rng.uniform(0.92, 1.08)  # resampled: higher = shorter and brighter
        tone = f"highpass=f={rng.uniform(150, 600):.0f}" if rng.random() < 0.5 else f"lowpass=f={rng.uniform(4500, 12000):.0f}"
        chains.append(f"[{k + 1}:a]silenceremove=start_periods=1:start_threshold=-40dB,{fmt},asetrate={48000 * pitch:.0f},"
                      f"aresample=48000,{tone},volume={gain:.3f},adelay={max(0, round((t - SFX_LEAD) * 1000))}:all=1[s{k}]")
    n = len(times)
    chains.append(f"[0:a]{fmt}[main]")
    chains.append(f"[main]{''.join(f'[s{k}]' for k in range(n))}amix=inputs={n + 1}:normalize=0:duration=first,"
                  f"alimiter=limit=0.95[aout]")
    tmp = out_path.with_name(out_path.stem + ".sfx.mp4")
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(chains), "-map", "0:v", "-map", AOUT,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(tmp), "-loglevel", "error"], check=True)
    os.replace(tmp, out_path)
    print(f"  card sounds: {n} from {len(files)} file(s) in {config.POLAROID_SFX_DIR}", flush=True)


def beat_collage(beat_times, audio_start, start_frame, n, every):
    """(frames, land_at) of the collage outro starting at edit frame start_frame: card k hits the table on beat b0 + k*every
    (b0 = the first beat it can drop onto), the pile then holds COLLAGE_HOLD_BEATS beats. Beats past the detected ones are
    extrapolated at the average spacing."""
    avg = (beat_times[-1] - beat_times[0]) / (len(beat_times) - 1)

    def bt(i):
        return beat_times[i] if i < len(beat_times) else beat_times[-1] + avg * (i - len(beat_times) + 1)

    def frame(i):  # edit frame of beat i, relative to the collage's start
        return round((bt(i) - audio_start) * FPS) - start_frame
    drop = round(polaroid.LAND * 0.6)  # frames from the start of a drop to its impact
    b0 = bisect.bisect_left(beat_times, audio_start + (start_frame + drop) / FPS)
    land_at = [frame(b0 + k * every) - drop for k in range(n)]
    return frame(b0 + (n - 1) * every + COLLAGE_HOLD_BEATS), land_at


def frame_size(frame, files) -> tuple:
    """The edit's (w, h): a FRAMES shape, or "auto" = the first shot's proportions, 1080 wide."""
    if frame in FRAMES:
        return FRAMES[frame]
    w, h = source_size(files[0])
    return 1080, 2 * round(1080 * h / w / 2)


def set_frame(size) -> None:
    """Render at this frame; the polaroid frames follow."""
    global WIDTH, HEIGHT
    WIDTH, HEIGHT = size
    polaroid.W, polaroid.H = WIDTH, HEIGHT

# xfade transitions offered for a no-music edit ("cut" = hard cuts, no xfade)
TRANSITIONS = ("fade", "fadeblack", "fadewhite", "dissolve", "fadeslow", "smoothleft", "smoothup", "slideleft", "wipeleft",
               "circleopen", "radial", "zoomin", "hblur", "pixelize", "cut")
STILL_SECONDS = 3.0  # how long a still holds in a no-music edit

SOUND_XF = 0.04  # hard cuts: each shot's sound fades in/out over this (s) so its cut never clicks
AMBIENCE_FADE = 1.0  # an ambience bed fades in and out over this (s)


def cut_sound(cuts, muted=()) -> list:
    """Hard cuts: each voiced shot's sound as (clip, edit start s, source start s, length s). A sound cut sits on its picture
    cut, moved earlier by the incoming shot's j (its sound leads in) and later by the outgoing shot's l (its sound runs on)."""
    starts, t = [], 0
    for c in cuts:
        starts.append(t / FPS)
        t += c.frames
    total = t / FPS
    edges = [0.0]
    for k in range(1, len(cuts)):
        edges.append(min(max(starts[k] - cuts[k].j + cuts[k - 1].l, edges[-1]), total))
    edges.append(total)
    segs = []
    for k, c in enumerate(cuts):
        if c.clip.suffix != ".mp4" or c.mute or c.stage in muted or not has_audio(c.clip):
            continue
        at, src = edges[k], c.src_in + edges[k] - starts[k]
        if src < 0:  # a lead longer than the source has before its in point: the sound starts with the source
            at, src = at - src, 0.0
        length = min(edges[k + 1] - at, clip_duration(c.clip) - src)
        if length > 1e-3:
            segs.append((c.clip, at, src, length))
    return segs


def _sound_chains(segs, base, clip_volume, chains) -> list:
    """cut_sound's segments as inputs base.. and chains [s0].. (faded at both ends, placed at their edit time); returns the -i args."""
    inputs = []
    for k, (clip, at, src, length) in enumerate(segs):
        pre = min(SOUND_XF, src, at)  # start the fade-in a touch early where the source and the edit allow it
        d = length + pre + SOUND_XF
        inputs += ["-i", str(clip)]
        chains.append(f"[{base + k}:a]atrim=start={src - pre:.4f}:duration={d:.4f},asetpts=PTS-STARTPTS,{AFMT},volume={clip_volume},"
                      f"afade=t=in:d={SOUND_XF},afade=t=out:st={max(0.0, d - SOUND_XF):.4f}:d={SOUND_XF},"
                      f"adelay={round((at - pre) * 1000)}:all=1[s{k}]")
    return inputs


def _ambience_chains(beds, base, chains) -> list:
    """Each bed (track, edit start s, length s, volume) looped over its span as input base+k, faded in and out -> [b{k}]."""
    inputs = []
    for k, (track, at, length, volume) in enumerate(beds):
        f = min(AMBIENCE_FADE, length / 2)
        inputs += ["-stream_loop", "-1", "-i", str(track)]
        chains.append(f"[{base + k}:a]atrim=duration={length:.4f},asetpts=PTS-STARTPTS,{AFMT},volume={volume},"
                      f"afade=t=in:d={f:.3f},afade=t=out:st={length - f:.4f}:d={f:.3f},adelay={round(at * 1000)}:all=1[b{k}]")
    return inputs


def _scenario_input(k, c, cut_paths, lens, fmt, muted, clip_volume, chains, sound=True) -> list:
    """Input k's video chain (a pre-rendered still, or the clip graded inline) and, with sound, its audio chain (silence when
    muted/no audio); returns this input's ffmpeg -i arguments."""
    src = cut_paths.get(k)
    if src:
        ins, vf = ["-i", str(src)], "null"
    else:
        ins, vf = cut_filters(c)
    chains.append(f"[{k}:v]{vf},trim=end_frame={c.frames},settb=AVTB,fps={FPS},setpts=PTS-STARTPTS[v{k}]")
    if not sound:
        return ins
    stem = c.clip.stem
    mute = stem[6:].isdigit() and int(stem[6:]) in muted
    if c.clip.suffix == ".mp4" and has_audio(src or c.clip) and not mute:
        skip = f"atrim=start={c.src_in:.4f}," if c.src_in > 0 and not src else ""  # a pre-rendered cut is already trimmed
        chains.append(f"[{k}:a]{skip}asetpts=PTS-STARTPTS,{fmt},volume={clip_volume},apad,atrim=duration={lens[k]:.4f}[a{k}]")
    else:
        chains.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={lens[k]:.4f}[a{k}]")
    return ins


def _music_chains(k, music, starts, total, chains) -> list:
    """Lay the track (input k) over the clips' joined sound [aj] -> [ajm]; returns its ffmpeg -i arguments.
    music = (audio, start_time in the song, music_filter, duck, cut index it comes in at)."""
    audio, song_start, music_f, duck, at = music
    delay = round(starts[at] * 1000)
    chains.append(f"[{k}:a]{AFMT}{',' + music_f if music_f else ''},adelay={delay}:all=1,apad,atrim=duration={total:.4f}[mus]")
    if duck > 0:
        chains.append("[aj]asplit=2[akey][amix]")
        chains.append(f"[mus][akey]sidechaincompress=threshold=0.02:ratio={2 + 10 * duck:.2f}:attack=20:release=350[mducked]")
        chains.append("[mducked][amix]amix=inputs=2:normalize=0:duration=longest[ajm]")
    else:
        chains.append("[mus][aj]amix=inputs=2:normalize=0:duration=longest[ajm]")
    return ["-ss", f"{song_start:.4f}", "-i", str(audio)]


def _fade_chains(total, fade_in, fade_out, chains, alabel="aj") -> None:
    """The final fade in/out on both picture and sound."""
    vf, af = [], []
    fi, fo = min(max(0.0, fade_in), total / 2), min(max(0.0, fade_out), total / 2)
    if fi > 0:
        vf.append(f"fade=t=in:d={fi:.3f}")
        af.append(f"afade=t=in:d={fi:.3f}")
    if fo > 0:
        vf.append(f"fade=t=out:st={total - fo:.3f}:d={fo:.3f}")
        af.append(f"afade=t=out:st={total - fo:.3f}:d={fo:.3f}")
    chains.append(f"[vj]{','.join(vf) or 'null'},format=yuv420p[vout]")
    chains.append(f"[{alabel}]{','.join(af) or 'anull'},alimiter=limit=0.95[aout]")


def scenario_mux(cut_paths, cuts, t_frames, transition, out_path, muted=(), clip_volume=1.0, fade_in=0.0, fade_out=FADE_OUT,
                 music=None, ambience=()):
    """Grade the clips and join every cut with xfade (acrossfade for the clips' own audio) in ONE ffmpeg pass, so each frame is
    encoded once; cut_paths = {cut index: pre-rendered file} for the shots that aren't plain (stills, pans, floats...). Each transition overlaps
    two cuts by t_frames, so the total is sum(frames) - (n-1) * t_frames. Hard cuts (t_frames 0) lay each shot's sound by
    cut_sound (J/L cuts) over the ambience beds (track, edit start s, length s, volume). music (see _music_chains) lays a
    track over it."""
    n = len(cuts)
    lens = [c.frames / FPS for c in cuts]
    total_frames = sum(c.frames for c in cuts) - (n - 1) * t_frames
    total, d = total_frames / FPS, t_frames / FPS
    inputs, chains = [], []
    fmt = AFMT
    for k, c in enumerate(cuts):  # input k = cut k (a clip seeked past its trim, or a still's pre-rendered file)
        inputs += _scenario_input(k, c, cut_paths, lens, fmt, muted, clip_volume, chains, sound=t_frames > 0)
    if t_frames == 0:
        chains.append("".join(f"[v{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[vj]")
        segs = cut_sound(cuts, muted)
        inputs += _sound_chains(segs, n, clip_volume, chains)
        inputs += _ambience_chains(ambience, n + len(segs), chains)
        parts = [f"[s{k}]" for k in range(len(segs))] + [f"[b{k}]" for k in range(len(ambience))]
        chains.append(f"{''.join(parts)}amix=inputs={len(parts)}:normalize=0:duration=longest,apad,atrim=duration={total:.4f}[aj]"
                      if parts else f"anullsrc=r=48000:cl=stereo,atrim=duration={total:.4f}[aj]")
        next_in = n + len(segs) + len(ambience)  # the music input comes after these
    else:
        next_in = n
        v, a, end = "v0", "a0", lens[0]
        for k in range(1, n):
            chains.append(f"[{v}][v{k}]xfade=transition={transition}:duration={d:.4f}:offset={end - d:.4f}[x{k}]")
            chains.append(f"[{a}][a{k}]acrossfade=d={d:.4f}:c1=tri:c2=tri[y{k}]")
            v, a, end = f"x{k}", f"y{k}", end - d + lens[k]
        chains.append(f"[{v}]null[vj]")
        chains.append(f"[{a}]anull[aj]")
    if music:
        starts = [sum(lens[:k]) - k * d for k in range(n)]
        inputs += _music_chains(next_in, music, starts, total, chains)
    _fade_chains(total, fade_in, fade_out, chains, "ajm" if music else "aj")

    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(chains), "-map", "[vout]", "-map", AOUT,
                    "-frames:v", str(total_frames), "-t", f"{total:.4f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", str(out_path), "-loglevel", "error"], check=True)
    return total_frames


# --- the edit spec ------------------------------------------------------------------------------------------------------
DEFAULTS = {"timeline": [], "source": {"clips": "interp", "stills": "hires"}, "music": None, "sync": True,
            "transition": {"type": "fade", "seconds": 0.6}, "clip_volume": 1.0, "fade_in": 0.0, "fade_out": FADE_OUT,
            "still_seconds": STILL_SECONDS, "frame": "auto", "punch": {"on": False, "every": 2, "zoom": 1.3},
            "handheld": {"on": False, "amount": 1.0}, "ambience": [],
            "polaroid": {"on": False, "collage": [], "size": None, "beats": 2, "sounds": False, "sound_volume": 0.8}}
MUSIC_DEFAULTS = {"beats": config.DEFAULT_BEATS, "track": None, "start": None, "in_at": 0, "volume": 1.0, "duck": 0.0,
                  "ambient": False}
STILL_BEATS = 4  # a synced still's hold when its entry gives no "beats"


def full_spec(spec: dict | None) -> dict:
    """The spec with every missing key at its default (nested blocks merged key by key)."""
    spec = spec or {}
    out = {**DEFAULTS, **{k: v for k, v in spec.items() if v is not None or k == "music"}}
    for k in ("source", "transition", "polaroid", "punch", "handheld"):
        out[k] = {**DEFAULTS[k], **(spec.get(k) or {})}
    if out.pop("zoom", None) and not spec.get("punch"):  # the old stills-only punch-in
        out["punch"] = {**DEFAULTS["punch"], "on": True, "zoom": float(spec["zoom"])}
    out["music"] = {**MUSIC_DEFAULTS, **spec["music"]} if spec.get("music") else None
    out["timeline"] = [{"as": "clip", **e} for e in spec.get("timeline") or []]
    return out


def project_spec(d) -> dict:
    """The project's saved edit spec (project.json "edit"), defaults filled in."""
    return full_spec(json.loads((Path(d) / "project.json").read_text()).get("edit"))


def fresh_cut(d, n) -> Path | None:
    """cut/videos/stage_N.mp4 unless the clip it was cut from (cut/_debug/stage_N/source.json) has been re-made since: a trim of
    an older animate would replay that older clip."""
    cut = Path(d) / CUT_FOLDER / "videos" / f"stage_{n}.mp4"
    if not cut.is_file():
        return None
    try:
        folder = json.loads((Path(d) / CUT_FOLDER / "_debug" / f"stage_{n}" / "source.json").read_text())["folder"]
        src = Path(d) / folder / "videos" / f"stage_{n}.mp4"
    except (OSError, ValueError, KeyError):
        return cut
    return None if src.is_file() and src.stat().st_mtime > cut.stat().st_mtime + 1 else cut


def source_file(d, spec, entry) -> Path:
    """The file an entry plays: a still from source.stills; a clip from cut/ when the stage was trimmed (and the trim is of its
    current clip), else source.clips."""
    n, d = int(entry["stage"]), Path(d)
    if entry.get("as") == "still":
        f = d / spec["source"]["stills"] / f"stage_{n}.png"
        if not f.is_file():
            raise FileNotFoundError(f"stage {n} has no still in {spec['source']['stills']}/")
        return f
    cut = fresh_cut(d, n)
    if cut:
        return cut
    f = d / spec["source"]["clips"] / "videos" / f"stage_{n}.mp4"
    if not f.is_file():
        raise FileNotFoundError(f"stage {n} has no clip in {spec['source']['clips']}/videos")
    return f


def song(music) -> tuple:
    """(beat times, start s in the song, audio file) of the spec's music: start defaults to the beat file's start_time, the
    audio to the mp3 beside the beat file."""
    beats_file = config.data_path(music["beats"])
    beat_times, file_start = load_beats(beats_file)
    start = file_start if music.get("start") is None else float(music["start"])
    if start is None:
        raise ValueError(f"{beats_file.name} has no start_time: set the music's start")
    audio = config.data_path(music["track"]) if music.get("track") else beats_file.with_suffix(".mp3")
    if not audio.is_file():
        raise FileNotFoundError(f"no audio: pick a track, or put {audio.name} next to the beat file")
    return beat_times, start, audio


def edit_beats(beat_times, start, t0, until) -> list:
    """The song's beats in edit seconds when the song comes in at edit time t0 from `start`, extrapolated at the average spacing
    past the last detected beat until `until`."""
    avg = (beat_times[-1] - beat_times[0]) / (len(beat_times) - 1)
    out = [t0 + b - start for b in beat_times if b >= start - 1e-6]
    while not out or out[-1] < until:
        out.append((out[-1] if out else t0) + avg)
    return out


# --- the plan -------------------------------------------------------------------------------------------------------------
@dataclass
class Plan:
    cuts: list          # one Cut per timeline entry (+ the collage outro's)
    entries: list       # per entry: {i, stage, as, file, at, length, src_len, stretch, snap, music, mute}
    total_frames: int
    overlap: int = 0    # unsynced: frames each later entry overlaps the one before (the transition)
    music: dict | None = None  # {"audio", "song_start", "at" (edit s it comes in), "in_at", "filter", "duck"}
    beats: list = None  # beat times inside the edit (s), for the timeline's grid
    collage: tuple | None = None  # (frames, land_at) of the outro pile
    collage_files: list = None
    sync: bool = False
    frame: tuple = (1080, 1920)
    ambience: list = None  # hard cuts: the beds as (track, edit start s, length s, volume)

    def as_json(self, d) -> dict:
        return {"fps": FPS, "total": round(self.total_frames / FPS, 3), "sync": self.sync, "overlap": round(self.overlap / FPS, 3),
                "frame": list(self.frame),
                "music": self.music and {"at": round(self.music["at"], 3), "in_at": self.music["in_at"],
                                         "song_start": self.music["song_start"], "track": str(Path(self.music["audio"]).name)},
                "beats": [round(b, 3) for b in self.beats or []],
                "collage": self.collage and {"cards": len(self.collage_files), "length": round(self.collage[0] / FPS, 3)},
                "entries": self.entries}


def _snap(t, length, grid) -> tuple:
    """(end, stretch, how) for a clip starting at edit time t: end on the beat nearest its natural end when that retimes it by at
    most RETIME; else cut it on the last beat it reaches ("cut"); a clip shorter than a beat is slowed to fill one ("slow")."""
    after = [b for b in grid if b > t + 0.05]
    target = t + length
    nearest = min(after, key=lambda b: abs(b - target))
    if abs((nearest - t) / length - 1) <= RETIME:
        return nearest, (nearest - t) / length, "beat"
    reached = [b for b in after if b <= target]
    if reached:
        return reached[-1], 1.0, "cut"
    return after[0], min((after[0] - t) / length, MAX_STRETCH), "slow"


def _synced_bounds(lengths, kinds, beats_of, in_at, grid) -> tuple:
    """Edit-time boundaries of every entry and each one's (stretch, how): before in_at at their own length, then snapped."""
    bounds, fits = [0.0], []
    for i, (length, kind) in enumerate(zip(lengths, kinds)):
        t = bounds[-1]
        if i < in_at:
            bounds.append(t + length)
            fits.append((1.0, None))
        elif kind == "still":
            j = bisect.bisect_right(grid, t + 0.05)
            bounds.append(grid[min(j + beats_of(i) - 1, len(grid) - 1)])
            fits.append((1.0, "beat"))
        else:
            end, stretch, how = _snap(t, length, grid)
            bounds.append(end)
            fits.append((stretch, how))
    return bounds, fits


def music_filter(music) -> str:
    """The music's own chain: the ambient speaker sound and its level."""
    vol = float(1.0 if music.get("volume") is None else music["volume"])  # 0 = silent: the beats still cut
    return ",".join(([AMBIENT_MUSIC] if music.get("ambient") else []) + ([f"volume={vol}"] if vol != 1 else []))


def default_fit(shape, frame) -> str:
    """fill, unless the shot's shape is far from the frame's: then a slow pan across it."""
    r = (shape[0] / shape[1]) / (frame[0] / frame[1])
    return "fill" if max(r, 1 / r) < MISFIT else "pan"


def _cuts(spec, files, frames, stretches, flares, frame, inside) -> list:
    """One Cut per entry with its fit and focus; inside[i] = the beat frames within entry i (None: not on the beat), which fire a
    breakout's pop (its first) and the punches (every nth of the rest). Stills drift, alternating in and out."""
    cuts, punch, hand = [], spec["punch"], spec["handheld"]
    for i, (e, f) in enumerate(zip(spec["timeline"], files)):
        shape, beats, focus = source_size(f), inside[i], e.get("focus") or {}
        c = Cut(f, frames[i], direction="in" if i % 2 == 0 else "out", stretch=stretches[i], seg=i, flare=flares[i],
                stage=int(e["stage"]), mute=bool(e.get("mute")), shape=shape,
                fit=e.get("fit") or default_fit(shape, frame),
                focus=(float(focus.get("x", FOCUS[0])), float(focus.get("y", FOCUS[1]))), punch_zoom=float(punch["zoom"]),
                handheld=float(hand["amount"]) if hand["on"] else 0.0,
                src_in=float(e.get("in") or 0) if f.suffix == ".mp4" else 0.0,
                j=float(e.get("j") or 0), l=float(e.get("l") or 0))
        rest = list(beats or [])
        if c.fit == "breakout":
            c.pop = rest.pop(0) if rest else frames[i] // 2
        if punch["on"] and rest and c.fit not in ("float", "pan"):  # a card and a pan show the whole picture: no zoom into it
            every = max(1, int(punch["every"]))
            c.punches = tuple(rest[every - 1::every])
        dip = min(float(e.get("dip") or 0), 2 * frames[i] / FPS) if i > 0 else 0.0  # a dip into the first shot is the fade-in
        if dip > 0:
            c.dip_in = dip / 2
            cuts[-1].dip_out = min(dip / 2, cuts[-1].frames / FPS)
        cuts.append(c)
    return cuts


def trimmed_length(f, entry) -> float:
    """A clip's length between the entry's in and out points (source seconds; out defaults to the clip's end)."""
    dur = clip_duration(f)
    out = min(float(entry.get("out") or dur), dur)
    return max(out - float(entry.get("in") or 0), 2 / HI_FPS)


def ambience_bed(bed, starts, ends) -> tuple:
    """(track, edit start s, length s, volume) of a spec ambience bed {"track", "from", "to", "volume"}: it runs from the start of
    timeline entry `from` to the end of entry `to` (default: the whole edit)."""
    track = config.data_path(bed["track"])
    if not track.is_file():
        raise FileNotFoundError(f"ambience: no {bed['track']}")
    a = min(max(int(bed.get("from") or 0), 0), len(starts) - 1)
    b = min(max(int(len(starts) - 1 if bed.get("to") is None else bed["to"]), a), len(starts) - 1)
    return track, starts[a], ends[b] - starts[a], float(1.0 if bed.get("volume") is None else bed["volume"])


def plan_edit(d, spec=None) -> Plan:
    """The edit's timing (see the module docstring): free, no rendering. Sets the module FPS from the sources."""
    global FPS
    d = project_root(d)
    spec = full_spec(spec) if spec is not None else project_spec(d)
    tl = spec["timeline"]
    if not tl:
        raise ValueError("the timeline is empty: add a stage")
    files = [source_file(d, spec, e) for e in tl]
    FPS = edit_fps(files)
    frame = frame_size(spec["frame"], files)
    kinds = ["still" if f.suffix == ".png" else "clip" for f in files]
    music = spec["music"]
    in_at = min(max(int(music["in_at"]), 0), len(tl) - 1) if music else 0
    synced = bool(music and spec["sync"])
    still_s = float(spec["still_seconds"])
    lengths = [trimmed_length(f, e) if k == "clip" else still_s for f, k, e in zip(files, kinds, tl)]
    plan = Plan([], [], 0, sync=synced, frame=frame)
    pol = spec["polaroid"]
    if synced:
        beat_times, start, audio = song(music)
        t0 = sum(lengths[:in_at])
        grid = edit_beats(beat_times, start, t0, t0 + 2 * sum(lengths[in_at:]) + 60)
        bounds, fits = _synced_bounds(lengths, kinds, lambda i: int(tl[i].get("beats") or STILL_BEATS), in_at, grid)
        edges = [round(b * FPS) for b in bounds]
        frames = [max(1, b - a) for a, b in zip(edges, edges[1:])]
        stretches = [s for s, _ in fits]
        flares = [i > in_at or (i == in_at and i > 0) for i in range(len(tl))]
        beat_frames = [round(b * FPS) for b in grid]
        inside = [None if i < in_at else [f - a for f in beat_frames if a + 2 < f < b - 2]
                  for i, (a, b) in enumerate(zip(edges, edges[1:]))]
        plan.cuts = _cuts(spec, files, frames, stretches, flares, frame, inside)
        plan.total_frames = sum(frames)
        plan.music = {"audio": audio, "song_start": start, "at": edges[in_at] / FPS, "in_at": in_at,
                      "filter": music_filter(music), "duck": float(music["duck"] or 0)}
        plan.beats = [b for b in grid if t0 - 1e-6 <= b <= plan.total_frames / FPS + 0.5 / FPS]
        starts = [e / FPS for e in edges[:-1]]
        hows = [h for _, h in fits]
        if pol["collage"]:
            plan.collage_files = collage_stills(d / spec["source"]["stills"], pol["collage"])
            plan.collage = beat_collage(beat_times, start - plan.music["at"], plan.total_frames, len(plan.collage_files),
                                        int(pol["beats"] or 2))
    else:
        frames = [max(2, int(s * FPS + 1e-6)) for s in lengths]
        t = spec["transition"]
        plan.overlap = 0 if t["type"] == "cut" else max(0, min(round(float(t["seconds"]) * FPS), min(frames) // 2))
        plan.cuts = _cuts(spec, files, frames, [1.0] * len(tl), [False] * len(tl), frame, [None] * len(tl))
        plan.total_frames = sum(frames) - (len(tl) - 1) * plan.overlap
        starts = [(sum(frames[:k]) - k * plan.overlap) / FPS for k in range(len(tl))]
        hows = [None] * len(tl)
        if plan.overlap == 0:
            ends = starts[1:] + [plan.total_frames / FPS]
            plan.ambience = [ambience_bed(b, starts, ends) for b in spec["ambience"]]
        if music:
            _, start, audio = song(music)
            plan.music = {"audio": audio, "song_start": start, "at": starts[in_at], "in_at": in_at,
                          "filter": music_filter(music), "duck": float(music["duck"] or 0)}
        if pol["collage"]:
            plan.collage_files = collage_stills(d / spec["source"]["stills"], pol["collage"])
            land_at = [plan.overlap + round(k * COLLAGE_EVERY * FPS) for k in range(len(plan.collage_files))]
            plan.collage = (land_at[-1] + round(COLLAGE_HOLD * FPS), land_at)
    for i, (e, f, c) in enumerate(zip(tl, files, plan.cuts)):
        plan.entries.append({"i": i, "stage": c.stage, "as": kinds[i], "file": str(f.relative_to(d)), "at": round(starts[i], 3),
                             "length": round(c.frames / FPS, 3), "src_len": round(lengths[i], 3),
                             "stretch": round(c.stretch, 4), "snap": hows[i], "music": bool(music) and i >= in_at,
                             "mute": c.mute, "fit": c.fit, "shape": list(c.shape),
                             "pop": round(c.pop / FPS, 3) if c.pop is not None else None,
                             "punches": [round(p / FPS, 3) for p in c.punches],
                             "in": round(c.src_in, 3), "j": c.j, "l": c.l})
    if plan.collage:
        plan.total_frames += plan.collage[0] - (plan.overlap if not synced else 0)
    return plan


# --- rendering ------------------------------------------------------------------------------------------------------------
def _set_polaroid(pol) -> None:
    POLAROID.clear()
    if pol["on"]:
        POLAROID["size"] = pol["size"]


def _render_cuts(cuts, build_dir) -> list:
    """Render every shot to its own file in parallel (zoompan is single-threaded; shots are independent), in order."""
    def render(item):
        i, cut = item
        path = build_dir / f"cut_{i:03d}_{cut.clip.stem}.mp4"
        build_clip(cut, path)
        return path

    with ThreadPoolExecutor(max_workers=len(_render_pool())) as pool:
        return list(pool.map(render, enumerate(cuts)))  # map keeps the order for the concat


def _out_path(d, out_name) -> Path:
    """<project>/edits/<out_name or the project's name>.mp4; an absolute out_name is used as is."""
    return Path(out_name) if out_name and Path(out_name).is_absolute() else Path(d) / "edits" / (out_name or f"{Path(d).name}.mp4")


def _render_synced(plan, spec, build_dir, out_path) -> None:
    """Every shot rendered on its own, concatenated, then the music (from its entry on) and the clips' sound laid under it."""
    clip_paths = _render_cuts(plan.cuts, build_dir)
    if plan.collage:
        clip_paths.append(build_collage(plan.collage_files, *plan.collage, build_dir / "cut_999_collage.mp4", spec["polaroid"]["size"]))
    m = plan.music
    voices = voice_segments(plan.cuts)
    mux(clip_paths, build_dir, m["audio"], m["song_start"], plan.total_frames / FPS, out_path, voices, float(spec["clip_volume"]),
        m["filter"], m["duck"], float(spec["fade_out"]), m["at"])
    pol = spec["polaroid"]
    if pol["sounds"]:
        coll = plan.collage and (plan.collage[1], plan.total_frames - plan.collage[0])
        times = card_times(plan.cuts, collage_land=coll[0], collage_start=coll[1]) if coll else card_times(plan.cuts)
        if times:
            add_card_sounds(out_path, times, float(pol["sound_volume"]), seed=len(times))


def _render_flowing(plan, spec, build_dir, out_path) -> None:
    """Unsynced: the shots that move or float pre-rendered (stills, pans, floats...), plain clips graded inline, all joined by the
    transition in one pass."""
    cuts = list(plan.cuts)
    def render(i):
        path = build_dir / f"cut_{i:03d}_{cuts[i].clip.stem}.mp4"
        build_clip(cuts[i], path, audio=True)
        return i, path

    with ThreadPoolExecutor(max_workers=len(_render_pool())) as pool:
        paths = dict(pool.map(render, [i for i, c in enumerate(cuts) if not plain(c)]))
    land_at = []
    if plan.collage:  # the outro: a shot of its own; its first card lands once the transition into it is over
        frames, land_at = plan.collage
        cuts.append(Cut(Path("_collage"), frames, seg=len(cuts)))
        paths[len(cuts) - 1] = build_collage(plan.collage_files, frames, land_at, build_dir / "cut_999_collage.mp4", spec["polaroid"]["size"])
    m = plan.music
    track = (m["audio"], m["song_start"], m["filter"], m["duck"], m["in_at"]) if m else None
    muted = {c.stage for c in cuts if c.mute}
    scenario_mux(paths, cuts, plan.overlap, spec["transition"]["type"], out_path, muted, float(spec["clip_volume"]),
                 float(spec["fade_in"]), float(spec["fade_out"]), track, plan.ambience or ())
    pol = spec["polaroid"]
    times = card_times(cuts, plan.overlap, land_at) if pol["sounds"] else []
    if times:
        add_card_sounds(out_path, times, float(pol["sound_volume"]), seed=len(times))


def make_edit(d, spec=None, out_name=None) -> Path:
    """Render the edit (see the module docstring) to <project>/edits/."""
    d = project_root(d)
    spec = full_spec(spec) if spec is not None else project_spec(d)
    plan = plan_edit(d, spec)
    set_frame(plan.frame)
    _set_polaroid(spec["polaroid"])
    if spec["polaroid"]["sounds"]:
        card_sound_files()  # fail before rendering, not after
    m = plan.music
    print(f"{d.name}: {len(plan.cuts)} shots, {'synced to the beat' if plan.sync else 'flowing'}, "
          f"{f'music {Path(m['audio']).name} from {m['song_start']:.2f}s at {m['at']:.2f}s' if m else 'no music'}, "
          f"total {plan.total_frames} frames / {plan.total_frames / FPS:.3f}s at {FPS} fps, {WIDTH}x{HEIGHT}", flush=True)
    for e in plan.entries:
        print(f"  #{e['stage']} {e['as']} at {e['at']:.2f}s, {e['length']:.2f}s" + (f" x{e['stretch']:.3f} ({e['snap']})" if e["snap"] else ""), flush=True)
    events.note("frames", n=plan.total_frames)
    out_path = _out_path(d, out_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    build_dir = d / "_debug" / f"edit_build_{out_path.stem}"  # per render: two renders at once never share shots
    shutil.rmtree(build_dir, ignore_errors=True)  # no stale shots from a previous layout
    build_dir.mkdir(parents=True)
    (_render_synced if plan.sync else _render_flowing)(plan, spec, build_dir, out_path)
    shutil.rmtree(build_dir, ignore_errors=True)  # kept only when the render fails, to debug it
    print(f"  -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipeline_dir", type=Path, help="the project folder (a folder inside it counts as its project)")
    ap.add_argument("--spec", type=Path, default=None, help="an edit spec JSON file (default: the project's project.json \"edit\")")
    ap.add_argument("--out-name", default=None, help="output file name in <project>/edits/ (default: <project>.mp4); an absolute path is used as is")
    ap.add_argument("--plan", action="store_true", help="print the timing plan as JSON and render nothing")
    a = ap.parse_args()
    spec = json.loads(a.spec.read_text()) if a.spec else None
    if a.plan:
        d = project_root(a.pipeline_dir)
        print(json.dumps(plan_edit(d, spec).as_json(d), indent=1))
        return
    make_edit(a.pipeline_dir, spec, a.out_name)


if __name__ == "__main__":
    main()
