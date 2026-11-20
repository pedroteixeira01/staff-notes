# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false

import threading
from datetime import datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from staff_notes.audio.base import RecorderInterface
from tests.conftest import BLOCK_SIZE, FS, FakeSoundcard, read_samples


def make_recorder(module: ModuleType, tmp_path: Path) -> RecorderInterface:
    return module.LinuxRecorder(fs=FS, output_dir=tmp_path, block_size=BLOCK_SIZE, mic_device=None)


def test_requires_every_constructor_argument(linux_module: ModuleType) -> None:
    with pytest.raises(TypeError, match="keyword-only"):
        linux_module.LinuxRecorder()


def test_opens_the_loopback_of_the_default_speaker(
    linux_module: ModuleType, fake_soundcard: FakeSoundcard, tmp_path: Path
) -> None:
    recorder = make_recorder(linux_module, tmp_path)

    with recorder._open_sys_source():
        pass

    assert fake_soundcard.microphone_calls == [("Test Speakers", True)]


def test_records_stereo_with_the_configured_block_size(
    linux_module: ModuleType, fake_soundcard: FakeSoundcard, tmp_path: Path
) -> None:
    recorder = make_recorder(linux_module, tmp_path)

    with recorder._open_sys_source():
        pass

    assert fake_soundcard.recorder_kwargs == [
        {"samplerate": FS, "channels": 2, "blocksize": BLOCK_SIZE}
    ]


def test_reader_returns_a_mono_downmix_of_the_stereo_block(
    linux_module: ModuleType, fake_soundcard: FakeSoundcard, tmp_path: Path
) -> None:
    recorder = make_recorder(linux_module, tmp_path)

    with recorder._open_sys_source() as read:
        block = read()

    left_and_right = (fake_soundcard.stereo_blocks[0] / 32768).astype(np.float32)
    assert block.shape == (BLOCK_SIZE,)
    np.testing.assert_allclose(block, left_and_right.mean(axis=1))
    # The fixture has a different tone per channel, so the mix must differ from each of them.
    assert not np.allclose(block, left_and_right[:, 0])
    assert not np.allclose(block, left_and_right[:, 1])


def test_releases_the_recorder_when_the_context_exits(
    linux_module: ModuleType, fake_soundcard: FakeSoundcard, tmp_path: Path
) -> None:
    recorder = make_recorder(linux_module, tmp_path)

    with recorder._open_sys_source():
        assert not fake_soundcard.recorders[0].closed

    assert fake_soundcard.recorders[0].closed


def test_rec_sys_writes_the_downmixed_audio(
    linux_module: ModuleType, fake_soundcard: FakeSoundcard, tmp_path: Path
) -> None:
    stop = threading.Event()
    fake_soundcard.stop = stop
    recorder = make_recorder(linux_module, tmp_path)

    path = recorder.rec_sys(stop, datetime(2026, 1, 2, 3, 4, 5))

    stereo = np.concatenate(fake_soundcard.stereo_blocks) / 32768
    recorded = read_samples(path) / 32768
    assert path.name == "sys_record_2026-01-02_03-04-05.wav"
    assert recorded.shape == (FS,)  # 1 s of mono
    np.testing.assert_allclose(recorded, stereo.mean(axis=1), atol=2 / 32768)
