from collections.abc import Generator
from contextlib import contextmanager
from typing import override

import soundcard as sc  # pyright: ignore[reportMissingTypeStubs]

from staff_notes.audio.base import AudioBlock, BlockReader, RecorderInterface


class LinuxRecorder(RecorderInterface):
    @override
    @contextmanager
    def _open_sys_source(self) -> Generator[BlockReader]:
        """Open the loopback of the default speaker and yield a function that reads one block.

        PulseAudio/PipeWire expose each output as a ``*.monitor`` source, which SoundCard lists
        as a loopback microphone. It is recorded in stereo and downmixed to mono, since the
        single-channel mode is unreliable on some backends.

        Yields:
            BlockReader: Function that returns one mono block of ``block_size`` frames.
        """
        loopback = sc.get_microphone(  # pyright: ignore[reportUnknownMemberType]
            sc.default_speaker().name,
            include_loopback=True,
        )

        with loopback.recorder(  # pyright: ignore[reportUnknownMemberType]
            samplerate=self._fs, channels=2, blocksize=self._block_size
        ) as recorder:

            def read() -> AudioBlock:
                stereo = recorder.record(numframes=self._block_size)  # pyright: ignore[reportUnknownMemberType]
                return stereo.mean(axis=1)

            yield read
