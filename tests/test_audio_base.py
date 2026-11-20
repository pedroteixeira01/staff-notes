# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false

import logging
import shutil
import signal
import threading
import time
import wave
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import override

import numpy as np
import pytest
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]

from staff_notes.audio.base import BlockReader, RecorderInterface
from tests.conftest import (
    BLOCK_SIZE,
    FIXTURES_DIR,
    FS,
    FakeRecorder,
    InstallFakeSd,
    Int16Block,
    RecorderFactory,
    load_blocks,
    make_source,
    read_samples,
)

STAMP = datetime(2026, 1, 2, 3, 4, 5)
STAMP_TEXT = "2026-01-02_03-04-05"


# ---- construction --------------------------------------------------------------------------


def test_init_stores_configuration() -> None:
    recorder = FakeRecorder(fs=8000, output_dir="~/rec", block_size=256, mic_device="USB Mic")

    assert recorder._fs == 8000
    assert recorder._block_size == 256
    assert recorder._mic_device == "USB Mic"
    assert recorder._output_dir == Path("~/rec").expanduser()
    assert not str(recorder._output_dir).startswith("~")


@pytest.mark.parametrize("fs", [0, -1])
def test_init_rejects_non_positive_fs(fs: int) -> None:
    with pytest.raises(ValueError, match="fs must be"):
        FakeRecorder(fs=fs, output_dir=".", block_size=BLOCK_SIZE, mic_device=None)


@pytest.mark.parametrize("block_size", [0, -1])
def test_init_rejects_non_positive_block_size(block_size: int) -> None:
    with pytest.raises(ValueError, match="block_size must be"):
        FakeRecorder(fs=FS, output_dir=".", block_size=block_size, mic_device=None)


def test_init_accepts_the_smallest_valid_values() -> None:
    recorder = FakeRecorder(fs=1, output_dir=".", block_size=1, mic_device=None)

    assert (recorder._fs, recorder._block_size) == (1, 1)


def test_interface_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError, match="abstract"):
        RecorderInterface(  # pyright: ignore[reportAbstractUsage]
            fs=FS, output_dir=".", block_size=BLOCK_SIZE, mic_device=None
        )


def test_output_path_creates_directory_and_formats_name(tmp_path: Path) -> None:
    recorder = FakeRecorder(
        fs=FS, output_dir=tmp_path / "a" / "b", block_size=BLOCK_SIZE, mic_device=None
    )

    path = recorder._output_path("host_record", STAMP)

    assert path == tmp_path / "a" / "b" / f"host_record_{STAMP_TEXT}.wav"
    assert path.parent.is_dir()


# ---- _record -------------------------------------------------------------------------------


def test_record_writes_exactly_the_samples_it_read(recorder_factory: RecorderFactory) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    stop = threading.Event()
    recorder = recorder_factory(sys_source=make_source(blocks, stop))

    path = recorder.rec_sys(stop, STAMP)

    assert path.name == f"sys_record_{STAMP_TEXT}.wav"
    info = sf.info(path)
    assert (info.samplerate, info.channels, info.subtype) == (FS, 1, "PCM_16")
    assert info.frames == 2 * FS
    np.testing.assert_array_equal(read_samples(path), np.concatenate(blocks))


def test_record_converts_float_blocks_to_pcm16(recorder_factory: RecorderFactory) -> None:
    half_scale = [np.full(BLOCK_SIZE, 0.5, dtype=np.float32) for _ in range(4)]
    stop = threading.Event()
    recorder = recorder_factory(sys_source=make_source(half_scale, stop))

    path = recorder.rec_sys(stop, STAMP)

    samples = read_samples(path).astype(np.int32)
    assert samples.shape == (4 * BLOCK_SIZE,)
    assert np.all(np.abs(samples - 16384) <= 1)


def test_record_with_stop_already_set_writes_an_empty_valid_file(
    recorder_factory: RecorderFactory,
) -> None:
    stop = threading.Event()
    stop.set()
    recorder = recorder_factory(sys_source=make_source(load_blocks("tone_mono_2s.wav")))

    path = recorder.rec_sys(stop, STAMP)

    assert sf.info(path).frames == 0


def test_record_failing_to_open_the_source_leaves_no_file(
    recorder_factory: RecorderFactory, tmp_path: Path
) -> None:
    recorder = recorder_factory(sys_source=make_source([], fail_on_open="no such device"))

    with pytest.raises(RuntimeError, match="no such device"):
        recorder.rec_sys(threading.Event(), STAMP)

    assert list((tmp_path / "out").glob("*.wav")) == []


def test_record_error_discards_a_recording_that_is_too_short(
    recorder_factory: RecorderFactory, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")  # 3 blocks = 0.15 s, below MIN_KEEP_SECONDS (1 s)
    recorder = recorder_factory(sys_source=make_source(blocks, fail_after=3))

    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="read failed"):
        recorder.rec_sys(threading.Event(), STAMP)

    assert list((tmp_path / "out").glob("*.wav")) == []
    assert "too short" in caplog.text


def test_record_error_keeps_a_recording_that_is_long_enough(
    recorder_factory: RecorderFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeRecorder, "MIN_KEEP_SECONDS", 0.1)
    blocks = load_blocks("tone_mono_2s.wav")
    recorder = recorder_factory(sys_source=make_source(blocks, fail_after=3))

    with pytest.raises(RuntimeError, match="read failed"):
        recorder.rec_sys(threading.Event(), STAMP)

    kept = next(recorder._output_dir.glob("*.wav"))
    assert sf.info(kept).frames == 3 * BLOCK_SIZE


def test_record_flushes_periodically(
    recorder_factory: RecorderFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    flushes: list[int] = []
    original_flush = sf.SoundFile.flush

    def counting_flush(self: sf.SoundFile) -> None:
        flushes.append(1)
        original_flush(self)

    monkeypatch.setattr(sf.SoundFile, "flush", counting_flush)

    def count_flushes(flush_seconds: float) -> int:
        """Record 6 blocks and return how many times the file was flushed."""
        flushes.clear()
        monkeypatch.setattr(FakeRecorder, "FLUSH_SECONDS", flush_seconds)
        stop = threading.Event()
        blocks = load_blocks("tone_mono_2s.wav")[:6]
        recorder_factory(sys_source=make_source(blocks, stop)).rec_sys(stop, STAMP)
        return len(flushes)

    # soundfile also flushes on its own when closing; the control run never reaches the interval.
    baseline = count_flushes(flush_seconds=1000)
    periodic = count_flushes(flush_seconds=0.1) - baseline  # 1600 frames = 2 blocks

    assert periodic == 3  # 6 blocks, one flush every 2


# ---- WAV header and short-file cleanup -----------------------------------------------------


def test_header_stays_valid_for_strict_readers_while_recording(tmp_path: Path) -> None:
    path = tmp_path / "live.wav"
    frames = 3 * BLOCK_SIZE

    with sf.SoundFile(path, "w", samplerate=FS, channels=1, subtype="PCM_16") as file:
        RecorderInterface._keep_header_updated(file)
        file.write(np.zeros(frames, dtype=np.int16))
        file.flush()

        # The file is still open, like after a kill -9: `wave` trusts the header.
        with wave.open(str(path)) as reader:
            assert reader.getnframes() == frames


def test_without_the_header_update_strict_readers_fail(tmp_path: Path) -> None:
    """Control for the test above: it only means something if this is true."""
    path = tmp_path / "live.wav"

    with sf.SoundFile(path, "w", samplerate=FS, channels=1, subtype="PCM_16") as file:
        file.write(np.zeros(3 * BLOCK_SIZE, dtype=np.int16))
        file.flush()

        with pytest.raises(wave.Error), wave.open(str(path)):
            pass


def test_record_enables_the_header_update_on_the_file_it_writes(
    recorder_factory: RecorderFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[sf.SoundFile] = []
    monkeypatch.setattr(RecorderInterface, "_keep_header_updated", staticmethod(received.append))
    stop = threading.Event()
    recorder = recorder_factory(sys_source=make_source(load_blocks("tone_mono_2s.wav")[:2], stop))

    recorder.rec_sys(stop, STAMP)

    assert len(received) == 1
    assert isinstance(received[0], sf.SoundFile)  # not None: a failure here would be silent


def test_record_keeps_the_wav_header_valid_while_still_recording(
    recorder_factory: RecorderFactory,
) -> None:
    """End to end: a strict reader sees the frames written so far, with the file still open."""
    blocks = load_blocks("tone_mono_2s.wav")[:4]
    stop = threading.Event()
    seen: list[int] = []
    recorder = recorder_factory()
    path = recorder._output_path("sys_record", STAMP)

    @contextmanager
    def watching_source() -> Generator[BlockReader]:
        reads = 0

        def read() -> Int16Block:
            nonlocal reads
            if reads == 3:  # three blocks are on disk by now
                with wave.open(str(path)) as live:
                    seen.append(live.getnframes())
                stop.set()
            block = blocks[reads]
            reads += 1
            return block

        yield read

    recorder.sys_source = watching_source()
    recorder.rec_sys(stop, STAMP)

    assert seen == [3 * BLOCK_SIZE]


def test_header_update_failure_does_not_break_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "x.wav"

    with sf.SoundFile(path, "w", samplerate=FS, channels=1, subtype="PCM_16") as file:
        with monkeypatch.context() as patch, caplog.at_level(logging.DEBUG):
            patch.setattr(sf, "_snd", SimpleNamespace())  # soundfile internals changed
            RecorderInterface._keep_header_updated(file)  # must not raise

        file.write(np.zeros(BLOCK_SIZE, dtype=np.int16))

    assert "Could not enable automatic WAV header updates." in caplog.messages
    assert sf.info(path).frames == BLOCK_SIZE


def test_discard_if_short_removes_short_files(
    recorder_factory: RecorderFactory, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    short = tmp_path / "short.wav"
    shutil.copy(FIXTURES_DIR / "tone_mono_0_3s.wav", short)

    with caplog.at_level(logging.WARNING):
        recorder_factory()._discard_if_short(short)

    assert not short.exists()
    assert "Recording too short, discarded: short.wav" in caplog.messages


def test_discard_if_short_keeps_long_files(
    recorder_factory: RecorderFactory, tmp_path: Path
) -> None:
    long = tmp_path / "long.wav"
    shutil.copy(FIXTURES_DIR / "tone_mono_2s.wav", long)

    recorder_factory()._discard_if_short(long)

    assert long.exists()


def test_discard_if_short_keeps_a_file_exactly_as_long_as_the_minimum(
    recorder_factory: RecorderFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeRecorder, "MIN_KEEP_SECONDS", 2.0)
    exact = tmp_path / "exact.wav"
    shutil.copy(FIXTURES_DIR / "tone_mono_2s.wav", exact)  # exactly 2.0 s

    recorder_factory()._discard_if_short(exact)

    assert exact.exists()


def test_discard_if_short_tolerates_a_file_that_is_already_gone(
    recorder_factory: RecorderFactory, tmp_path: Path
) -> None:
    recorder_factory()._discard_if_short(tmp_path / "missing.wav")  # must not raise


def test_discard_if_short_removes_unreadable_files(
    recorder_factory: RecorderFactory, tmp_path: Path
) -> None:
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"this is not a wav file")

    recorder_factory()._discard_if_short(broken)

    assert not broken.exists()


# ---- microphone ----------------------------------------------------------------------------


def test_rec_mic_configures_the_stream_and_writes_its_samples(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    stop = threading.Event()
    fake = install_fake_sd(blocks, stop=stop)
    recorder = recorder_factory(mic_device="USB Mic")

    path = recorder.rec_mic(stop, STAMP)

    assert fake.stream_kwargs == [
        {
            "samplerate": FS,
            "channels": 1,
            "dtype": "int16",
            "blocksize": BLOCK_SIZE,
            "device": "USB Mic",
        }
    ]
    assert path.name == f"host_record_{STAMP_TEXT}.wav"
    np.testing.assert_array_equal(read_samples(path), np.concatenate(blocks))


def test_rec_mic_logs_overflow_and_keeps_recording(
    recorder_factory: RecorderFactory,
    install_fake_sd: InstallFakeSd,
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    stop = threading.Event()
    install_fake_sd(blocks, stop=stop, overflow_on={2})

    with caplog.at_level(logging.WARNING):
        path = recorder_factory().rec_mic(stop, STAMP)

    assert caplog.text.count("Mic overflow") == 1
    assert sf.info(path).frames == len(blocks) * BLOCK_SIZE


# ---- rec_all -------------------------------------------------------------------------------


def test_rec_all_records_both_sources_with_a_shared_timestamp(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd, tmp_path: Path
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    install_fake_sd(blocks, cycle=True, delay=0.002)
    recorder = recorder_factory(sys_source=make_source(blocks, cycle=True, delay=0.002))

    mic, system = recorder.rec_all(duration=0.2)

    assert mic.parent == system.parent == tmp_path / "out"
    assert mic.stem.removeprefix("host_record_") == system.stem.removeprefix("sys_record_")
    for path in (mic, system):
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.subtype) == (FS, 1, "PCM_16")
        assert info.frames > 0


def test_rec_all_waits_for_the_requested_duration(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    install_fake_sd(blocks, cycle=True, delay=0.002)
    recorder = recorder_factory(sys_source=make_source(blocks, cycle=True, delay=0.002))

    started = time.monotonic()
    recorder.rec_all(duration=0.3)
    elapsed = time.monotonic() - started

    assert 0.3 <= elapsed < 1.5


def test_rec_all_system_failure_stops_the_microphone_and_discards_short_files(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd, tmp_path: Path
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    install_fake_sd(blocks, cycle=True, delay=0.002)
    recorder = recorder_factory(sys_source=make_source([], fail_on_open="sys failed"))

    started = time.monotonic()
    with pytest.raises(ExceptionGroup) as raised:
        recorder.rec_all(duration=30)

    assert time.monotonic() - started < 5  # did not wait for the 30 s
    assert raised.value.message == "Recording failed"
    assert [str(error) for error in raised.value.exceptions] == ["sys failed"]
    assert list((tmp_path / "out").glob("*.wav")) == []


def test_rec_all_reports_the_errors_of_both_sides(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd
) -> None:
    install_fake_sd(load_blocks("tone_mono_2s.wav"), fail_on_open="mic failed")
    recorder = recorder_factory(sys_source=make_source([], fail_on_open="sys failed"))

    with pytest.raises(ExceptionGroup) as raised:
        recorder.rec_all(duration=30)

    assert sorted(str(error) for error in raised.value.exceptions) == ["mic failed", "sys failed"]


def test_rec_all_keeps_recordings_that_are_long_enough_when_one_side_fails(
    recorder_factory: RecorderFactory,
    install_fake_sd: InstallFakeSd,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(FakeRecorder, "MIN_KEEP_SECONDS", 0.0)
    blocks = load_blocks("tone_mono_2s.wav")
    install_fake_sd(blocks, cycle=True, delay=0.002)
    recorder = recorder_factory(
        sys_source=make_source(blocks, cycle=True, delay=0.002, fail_after=5)
    )

    with pytest.raises(ExceptionGroup):
        recorder.rec_all(duration=30)

    names = sorted(path.name.split("_")[0] for path in recorder._output_dir.glob("*.wav"))
    assert names == ["host", "sys"]


def test_rec_all_stops_cleanly_on_keyboard_interrupt(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    install_fake_sd(blocks, cycle=True, delay=0.002)

    @contextmanager
    def interrupting_source() -> Generator[BlockReader]:
        reads = 0

        def read() -> Int16Block:
            nonlocal reads
            reads += 1
            if reads == 40:
                # A real SIGINT aimed at the main thread, like Ctrl+C. (`_thread.interrupt_main`
                # only sets a flag and would not wake the blocking `stop.wait()`.)
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)  # pyright: ignore[reportArgumentType]
            time.sleep(0.002)
            return blocks[0]

        yield read

    recorder = recorder_factory(sys_source=interrupting_source())

    started = time.monotonic()
    mic, system = recorder.rec_all(duration=10)  # the interrupt must end it long before 10 s

    assert time.monotonic() - started < 5
    assert mic.exists()
    assert system.exists()


def test_rec_all_uses_a_single_timestamp_for_both_files(
    recorder_factory: RecorderFactory,
    install_fake_sd: InstallFakeSd,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TickingDatetime(datetime):
        """A clock that moves one second every time it is read."""

        _now: datetime = datetime(2026, 1, 2, 3, 4, 5)

        @classmethod
        @override
        def now(cls, tz: tzinfo | None = None) -> datetime:
            current = cls._now
            cls._now = current + timedelta(seconds=1)
            return current

    monkeypatch.setattr("staff_notes.audio.base.datetime", TickingDatetime)
    blocks = load_blocks("tone_mono_2s.wav")
    install_fake_sd(blocks, cycle=True, delay=0.002)
    recorder = recorder_factory(sys_source=make_source(blocks, cycle=True, delay=0.002))

    mic, system = recorder.rec_all(duration=0.1)

    assert mic.name == f"host_record_{STAMP_TEXT}.wav"
    assert system.name == f"sys_record_{STAMP_TEXT}.wav"


def test_rec_all_names_its_threads(
    recorder_factory: RecorderFactory, install_fake_sd: InstallFakeSd
) -> None:
    blocks = load_blocks("tone_mono_2s.wav")
    fake = install_fake_sd(blocks, cycle=True, delay=0.002)
    sys_threads: set[str] = set()

    @contextmanager
    def source() -> Generator[BlockReader]:
        def read() -> Int16Block:
            sys_threads.add(threading.current_thread().name)
            time.sleep(0.002)
            return blocks[0]

        yield read

    recorder_factory(sys_source=source()).rec_all(duration=0.1)

    assert fake.read_thread_names == {"rec-mic"}
    assert sys_threads == {"rec-sys"}
