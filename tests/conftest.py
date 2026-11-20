"""Shared helpers and fixtures for the test suite.

Nothing here touches a real audio device: the microphone (``sounddevice``) and the loopback
(``soundcard``) are replaced by fakes fed with the WAVs in ``tests/fixtures``.
"""

# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
import importlib
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast, final, override

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf  # pyright: ignore[reportMissingTypeStubs]

from staff_notes.audio.base import BlockReader, RecorderInterface
from staff_notes.config import Settings

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FS = 16000
BLOCK_SIZE = 800  # 0.05 s at 16 kHz; divides every fixture length exactly

Int16Block = npt.NDArray[np.int16]


# ---- audio helpers -------------------------------------------------------------------------


def read_samples(path: Path) -> Int16Block:
    """Read a WAV as raw ``int16`` samples (no scaling)."""
    data, _ = sf.read(path, dtype="int16")
    return cast("Int16Block", data)


def load_blocks(name: str, block_size: int = BLOCK_SIZE) -> list[Int16Block]:
    """Split a fixture WAV into consecutive blocks of ``block_size`` frames."""
    data = read_samples(FIXTURES_DIR / name)
    return [data[i : i + block_size] for i in range(0, len(data), block_size)]


def make_source(
    blocks: list[Int16Block] | list[npt.NDArray[np.float32]],
    stop: threading.Event | None = None,
    *,
    cycle: bool = False,
    delay: float = 0.0,
    fail_on_open: str | None = None,
    fail_after: int | None = None,
) -> AbstractContextManager[BlockReader]:
    """Build a fake system-sound source, like ``RecorderInterface._open_sys_source`` returns.

    Args:
        blocks: Blocks handed out, one per ``read()`` call.
        stop: Set right after the last block is read, which ends a ``_record`` loop. Ignored
            when ``cycle`` is true.
        cycle: Repeat the blocks forever instead of ending.
        delay: Seconds each ``read()`` sleeps, to emulate a real-time device.
        fail_on_open: If given, opening the source raises ``RuntimeError`` with this message.
        fail_after: If given, the ``read()`` after this many blocks raises ``RuntimeError``.
    """

    @contextmanager
    def source() -> Generator[BlockReader]:
        if fail_on_open is not None:
            raise RuntimeError(fail_on_open)

        position = 0

        def read() -> Int16Block:
            nonlocal position
            if fail_after is not None and position >= fail_after:
                raise RuntimeError("read failed")
            block = blocks[position % len(blocks)] if cycle else blocks[position]
            position += 1
            if not cycle and position == len(blocks) and stop is not None:
                stop.set()
            if delay:
                time.sleep(delay)
            return block  # pyright: ignore[reportReturnType]

        yield read

    return source()


# ---- recorder ------------------------------------------------------------------------------


class FakeRecorder(RecorderInterface):
    """Concrete recorder whose system source is injected by the test."""

    def __init__(
        self,
        *,
        fs: int,
        output_dir: Path | str,
        block_size: int,
        mic_device: int | str | None,
        sys_source: AbstractContextManager[BlockReader] | None = None,
    ) -> None:
        super().__init__(fs=fs, output_dir=output_dir, block_size=block_size, mic_device=mic_device)
        self.sys_source: AbstractContextManager[BlockReader] | None = sys_source

    @override
    def _open_sys_source(self) -> AbstractContextManager[BlockReader]:
        if self.sys_source is None:
            raise AssertionError("this test did not provide a system source")
        return self.sys_source


RecorderFactory = Callable[..., FakeRecorder]


@pytest.fixture
def recorder_factory(tmp_path: Path) -> RecorderFactory:
    """Build ``FakeRecorder`` objects that write into ``tmp_path / "out"``."""

    def make(
        *,
        fs: int = FS,
        block_size: int = BLOCK_SIZE,
        mic_device: int | str | None = None,
        sys_source: AbstractContextManager[BlockReader] | None = None,
    ) -> FakeRecorder:
        return FakeRecorder(
            fs=fs,
            output_dir=tmp_path / "out",
            block_size=block_size,
            mic_device=mic_device,
            sys_source=sys_source,
        )

    return make


# ---- fake sounddevice (microphone) ---------------------------------------------------------


@final
class FakeSounddevice:
    """Replaces the ``sd`` module used by ``RecorderInterface._open_mic_source``."""

    def __init__(
        self,
        blocks: list[Int16Block],
        *,
        stop: threading.Event | None,
        overflow_on: Iterable[int],
        cycle: bool,
        delay: float,
        fail_on_open: str | None,
    ) -> None:
        self.stream_kwargs: list[dict[str, object]] = []
        self.read_thread_names: set[str] = set()
        self._blocks = blocks
        self._stop = stop
        self._overflow_on = frozenset(overflow_on)
        self._cycle = cycle
        self._delay = delay
        self._fail_on_open = fail_on_open
        self._position = 0
        # Same name as the real class, since the code under test calls `sd.InputStream(...)`.
        self.InputStream = self._input_stream

    def _input_stream(self, **kwargs: object) -> "FakeSounddevice":
        if self._fail_on_open is not None:
            raise RuntimeError(self._fail_on_open)
        self.stream_kwargs.append(kwargs)
        return self

    def __enter__(self) -> "FakeSounddevice":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self, frames: int) -> tuple[Int16Block, bool]:
        assert frames == self._blocks[0].shape[0]
        self.read_thread_names.add(threading.current_thread().name)
        index = self._position
        block = self._blocks[index % len(self._blocks)] if self._cycle else self._blocks[index]
        self._position += 1
        if not self._cycle and self._position == len(self._blocks) and self._stop is not None:
            self._stop.set()
        if self._delay:
            time.sleep(self._delay)
        return block.reshape(-1, 1), index in self._overflow_on


InstallFakeSd = Callable[..., FakeSounddevice]


@pytest.fixture
def install_fake_sd(monkeypatch: pytest.MonkeyPatch) -> InstallFakeSd:
    """Replace ``sounddevice`` inside ``staff_notes.audio.base`` with a ``FakeSounddevice``."""

    def install(
        blocks: list[Int16Block],
        *,
        stop: threading.Event | None = None,
        overflow_on: Iterable[int] = (),
        cycle: bool = False,
        delay: float = 0.0,
        fail_on_open: str | None = None,
    ) -> FakeSounddevice:
        fake = FakeSounddevice(
            blocks,
            stop=stop,
            overflow_on=overflow_on,
            cycle=cycle,
            delay=delay,
            fail_on_open=fail_on_open,
        )
        monkeypatch.setattr(
            "staff_notes.audio.base.sd", SimpleNamespace(InputStream=fake.InputStream)
        )
        return fake

    return install


# ---- fake soundcard (system sound on Linux) ------------------------------------------------


@final
class FakeLoopbackRecorder:
    """Replaces the object returned by ``soundcard`` microphone ``.recorder(...)``."""

    def __init__(self, stereo_blocks: list[Int16Block], stop: threading.Event | None) -> None:
        self.closed = False
        self._blocks = stereo_blocks
        self._stop = stop
        self._position = 0

    def __enter__(self) -> "FakeLoopbackRecorder":
        return self

    def __exit__(self, *_: object) -> None:
        self.closed = True

    def record(self, numframes: int) -> npt.NDArray[np.float32]:
        assert numframes == self._blocks[0].shape[0]
        block = self._blocks[self._position]
        self._position += 1
        if self._position == len(self._blocks) and self._stop is not None:
            self._stop.set()
        # soundcard returns float32 in [-1, 1].
        return (block / 32768).astype(np.float32)


@final
class FakeSoundcard:
    """Replaces the ``soundcard`` module."""

    def __init__(self, stereo_blocks: list[Int16Block], speaker_name: str) -> None:
        self.stereo_blocks = stereo_blocks
        self.speaker_name = speaker_name
        self.stop: threading.Event | None = None
        self.microphone_calls: list[tuple[str, bool]] = []
        self.recorder_kwargs: list[dict[str, int]] = []
        self.recorders: list[FakeLoopbackRecorder] = []

    def default_speaker(self) -> SimpleNamespace:
        return SimpleNamespace(name=self.speaker_name)

    def get_microphone(self, name: str, include_loopback: bool = False) -> SimpleNamespace:
        self.microphone_calls.append((name, include_loopback))
        return SimpleNamespace(recorder=self._recorder)

    def _recorder(self, **kwargs: int) -> FakeLoopbackRecorder:
        self.recorder_kwargs.append(kwargs)
        recorder = FakeLoopbackRecorder(self.stereo_blocks, self.stop)
        self.recorders.append(recorder)
        return recorder


@pytest.fixture
def fake_soundcard(monkeypatch: pytest.MonkeyPatch) -> FakeSoundcard:
    """Make ``import soundcard`` return a fake, so no PulseAudio server is needed."""
    fake = FakeSoundcard(load_blocks("tone_stereo_1s.wav"), speaker_name="Test Speakers")
    monkeypatch.setitem(sys.modules, "soundcard", fake)
    return fake


@pytest.fixture
def linux_module(
    fake_soundcard: FakeSoundcard,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ModuleType]:
    """Import ``staff_notes.audio.linux`` against the fake ``soundcard``."""
    _ = fake_soundcard  # only needed to be installed in sys.modules before the import below
    monkeypatch.delitem(sys.modules, "staff_notes.audio.linux", raising=False)
    module = importlib.import_module("staff_notes.audio.linux")
    yield module
    sys.modules.pop("staff_notes.audio.linux", None)


# ---- settings ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep ``Settings`` away from the real environment and from ``~/.config``."""
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    # Cleared before each test; no teardown clear, since a test may have replaced `get_settings`.
    Settings.get_settings.cache_clear()
    yield


def load_settings(env_file: Path | None = None) -> Settings:
    """Build ``Settings`` reading only ``env_file`` (``None`` = no file) and the environment."""
    # pyright does not see `_env_file` in the signature pydantic generates for the fields.
    return Settings(_env_file=env_file)  # pyright: ignore[reportCallIssue]


@pytest.fixture
def make_settings() -> Callable[..., Settings]:
    """Build a ``Settings`` from explicit values only (no env vars, no file)."""

    def make(
        *,
        frequency: int = 16000,
        block_size: int = 1024,
        mic_device: int | str | None = None,
        record_output_path: str = ".",
    ) -> Settings:
        return Settings(
            _env_file=None,  # pyright: ignore[reportCallIssue]
            frequency=frequency,
            block_size=block_size,
            mic_device=mic_device,
            record_output_path=record_output_path,
        )

    return make
