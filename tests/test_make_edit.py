import json
import shutil
import subprocess
from pathlib import Path

import pytest

import config
import make_edit as mt


def test_frame_counts_come_from_cumulative_boundaries():
    durations = [0.9333] * 30
    counts = mt.durations_to_frame_counts(durations)
    assert all(c >= 1 for c in counts)
    assert sum(counts) == round(sum(durations) * mt.FPS)  # no drift from per-cut rounding


def test_stage_sources_mix_clips_and_stills_from_another_folder(tmp_path):
    clips, stills = tmp_path / "interp", tmp_path / "finish"
    (clips / "videos").mkdir(parents=True)
    stills.mkdir()
    for n in (1, 2, 3):
        (clips / "videos" / f"stage_{n}.mp4").touch()
        (stills / f"stage_{n}.png").touch()
    (stills / "stage_4.png").touch()
    got = mt.stage_sources(clips, as_still=[2, 4], stills_dir=stills)
    assert got == [clips / "videos/stage_1.mp4", stills / "stage_2.png", clips / "videos/stage_3.mp4", stills / "stage_4.png"]
    with pytest.raises(FileNotFoundError, match=r"\[4\]"):
        mt.stage_sources(clips, order=[1, 4], as_still=[2], stills_dir=stills)  # 4 has no clip


def _project(tmp_path, lengths, beat=0.5, start=1.0):
    """A project with interp clips of these lengths (empty files: their durations are patched in), a still per stage in hires/,
    and a beat file with a beat every `beat` s."""
    d = tmp_path / "proj"
    (d / "interp" / "videos").mkdir(parents=True)
    (d / "hires").mkdir()
    for n in range(1, len(lengths) + 1):
        (d / "interp" / "videos" / f"stage_{n}.mp4").touch()
        (d / "hires" / f"stage_{n}.png").touch()
    (d / "project.json").write_text(json.dumps({"engine": "krea2", "stages": [{"id": n} for n in range(1, len(lengths) + 1)]}))
    config.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    (config.AUDIO_DIR / "t.json").write_text(json.dumps({"start_time": start, "beats": [k * beat for k in range(400)]}))
    (config.AUDIO_DIR / "t.mp3").touch()
    return d, {d / "interp" / "videos" / f"stage_{n}.mp4": s for n, s in enumerate(lengths, 1)}


@pytest.fixture
def fake_media(monkeypatch):
    def install(durations):
        monkeypatch.setattr(mt, "clip_duration", lambda p: durations[Path(p)])
        monkeypatch.setattr(mt, "edit_fps", lambda files: 30)
    return install


def test_synced_clips_play_whole_and_end_on_beats(tmp_path, fake_media):
    d, dur = _project(tmp_path, [2.0, 4.1, 3.0])
    fake_media(dur)
    spec = {"timeline": [{"stage": 1}, {"stage": 2}, {"stage": 3}], "music": {"beats": "audio/t.json", "in_at": 1}, "sync": True}
    plan = mt.plan_edit(d, spec)
    e = plan.entries
    assert e[0]["at"] == 0 and e[0]["length"] == pytest.approx(2.0) and e[0]["snap"] is None  # before the music: its own length
    assert plan.music["at"] == pytest.approx(2.0)                                            # the song comes in on entry 1
    assert e[1]["length"] == pytest.approx(4.0) and e[1]["stretch"] == pytest.approx(4.0 / 4.1, abs=1e-3) and e[1]["snap"] == "beat"
    assert e[2]["at"] == pytest.approx(6.0) and e[2]["length"] == pytest.approx(3.0)
    assert plan.total_frames == 9 * 30


def test_a_clip_too_far_off_the_beat_is_cut_on_one(tmp_path, fake_media):
    d, dur = _project(tmp_path, [3.0, 2.0], beat=2.0, start=0.0)
    fake_media(dur)
    plan = mt.plan_edit(d, {"timeline": [{"stage": 1}, {"stage": 2}], "music": {"beats": "audio/t.json", "in_at": 0}})
    first = plan.entries[0]
    assert first["snap"] == "cut" and first["length"] == pytest.approx(2.0) and first["stretch"] == 1  # 3 s -> 2 s, never frozen


def test_a_synced_still_holds_its_beats(tmp_path, fake_media):
    d, dur = _project(tmp_path, [2.0, 2.0])
    fake_media(dur)
    plan = mt.plan_edit(d, {"timeline": [{"stage": 1}, {"stage": 2, "as": "still", "beats": 6}], "music": {"beats": "audio/t.json"}})
    assert plan.entries[1]["as"] == "still" and plan.entries[1]["length"] == pytest.approx(3.0)


def test_unsynced_entries_overlap_by_the_transition(tmp_path, fake_media):
    d, dur = _project(tmp_path, [2.0, 3.0])
    fake_media(dur)
    plan = mt.plan_edit(d, {"timeline": [{"stage": 1}, {"stage": 2}], "transition": {"type": "fade", "seconds": 0.5}})
    assert plan.overlap == 15 and plan.total_frames == 60 + 90 - 15 and plan.entries[1]["at"] == pytest.approx(1.5)
    assert mt.plan_edit(d, {"timeline": [{"stage": 1}, {"stage": 2}], "transition": {"type": "cut"}}).overlap == 0


def test_a_trimmed_stage_plays_its_cut_and_a_missing_clip_is_named(tmp_path, fake_media):
    d, dur = _project(tmp_path, [2.0, 2.0])
    cut = d / "cut" / "videos" / "stage_2.mp4"
    cut.parent.mkdir(parents=True)
    cut.touch()
    fake_media({**dur, cut: 1.5})
    plan = mt.plan_edit(d, {"timeline": [{"stage": 1}, {"stage": 2}]})
    assert plan.entries[1]["file"] == "cut/videos/stage_2.mp4" and plan.entries[1]["src_len"] == 1.5
    (d / "interp" / "videos" / "stage_1.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="stage 1 has no clip in interp"):
        mt.plan_edit(d, {"timeline": [{"stage": 1}]})


def _clip(p, seconds, tone):
    args = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=red:s=64x96:d={seconds}:r=24"]
    args += ["-f", "lavfi", "-i", f"sine=d={seconds}", "-shortest"] if tone else []
    subprocess.run([*args, "-pix_fmt", "yuv420p", str(p)], check=True)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_voice_segments_follow_each_entry_and_its_mute(tmp_path):
    silent, talky = tmp_path / "stage_1.mp4", tmp_path / "stage_2.mp4"
    _clip(silent, 2, False)
    _clip(talky, 2, True)
    cuts = [mt.Cut(silent, 60, stage=1), mt.Cut(talky, 66, stretch=1.1, stage=2), mt.Cut(talky, 60, stage=2, mute=True)]
    segs = mt.voice_segments(cuts)
    assert [s[0] for s in segs] == [talky] and segs[0][1] == pytest.approx(2.0)  # starts where its entry does
    assert segs[0][5] == pytest.approx(1 / 1.1)                                    # retimed with its picture


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("transition", ["fade", "cut"])
def test_an_unsynced_edit_plays_every_entry_in_full_through_transitions(tmp_path, transition):
    d = tmp_path / "proj"
    (d / "interp" / "videos").mkdir(parents=True)
    (d / "project.json").write_text(json.dumps({"engine": "krea2", "stages": [{"id": 1}, {"id": 2}]}))
    _clip(d / "interp" / "videos" / "stage_1.mp4", 2, True)
    _clip(d / "interp" / "videos" / "stage_2.mp4", 3, False)
    spec = {"timeline": [{"stage": 1}, {"stage": 2}], "transition": {"type": transition, "seconds": 0.5}, "fade_in": 0.2}
    out = mt.make_edit(d, spec, str(tmp_path / "out.mp4"))
    frames = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries",
                                 "stream=nb_read_frames", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout)
    assert frames == (150 if transition == "cut" else 135)  # each clip in full at 30 fps, one 0.5 s overlap
    assert mt.has_audio(out)
