# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false

import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from staff_notes.audio import recorder as recorder_module
from staff_notes.audio.recorder import create_recorder
from staff_notes.config import Settings

MakeSettings = Callable[..., Settings]


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_platforms_without_a_recorder_yet_raise(
    monkeypatch: pytest.MonkeyPatch, make_settings: MakeSettings, platform: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)

    with pytest.raises(NotImplementedError, match=f"No recorder for {platform}"):
        create_recorder(make_settings())


def test_unknown_platform_raises(
    monkeypatch: pytest.MonkeyPatch, make_settings: MakeSettings
) -> None:
    monkeypatch.setattr(sys, "platform", "freebsd14")

    with pytest.raises(NotImplementedError, match="Unsupported platform: freebsd14"):
        create_recorder(make_settings())


def test_linux_recorder_is_built_from_the_settings(
    monkeypatch: pytest.MonkeyPatch,
    linux_module: ModuleType,
    make_settings: MakeSettings,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    settings = make_settings(
        frequency=8000, block_size=512, mic_device=2, record_output_path=str(tmp_path)
    )

    recorder = create_recorder(settings)

    assert isinstance(recorder, linux_module.LinuxRecorder)
    assert recorder._fs == 8000
    assert recorder._block_size == 512
    assert recorder._mic_device == 2
    assert recorder._output_dir == tmp_path


def test_without_arguments_it_uses_the_cached_settings(
    monkeypatch: pytest.MonkeyPatch, linux_module: ModuleType, make_settings: MakeSettings
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    cached = make_settings(frequency=22050)
    monkeypatch.setattr(Settings, "get_settings", staticmethod(lambda: cached))

    recorder = create_recorder()

    assert isinstance(recorder, linux_module.LinuxRecorder)
    assert recorder._fs == 22050


def test_importing_the_factory_does_not_load_the_platform_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # linux.py imports soundcard, which needs a sound server: the import must stay lazy.
    monkeypatch.delitem(sys.modules, "staff_notes.audio.linux", raising=False)

    importlib.reload(recorder_module)

    assert "staff_notes.audio.linux" not in sys.modules
