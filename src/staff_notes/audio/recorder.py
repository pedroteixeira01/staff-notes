import sys
from pathlib import Path

from staff_notes.audio.base import RecorderInterface


def create_recorder(
    fs: int = 16000,
    output_dir: Path | str = ".",
    block_size: int = 1024,
    mic_device: int | str | None = None,
) -> RecorderInterface:
    """Create the recorder for the current platform.

    Args:
        fs (int, optional): Sample rate in Hz used by both recordings. Defaults to 16000.
        output_dir (Path | str, optional): Directory where the WAV files are saved. It is
            created if missing. Defaults to ".".
        block_size (int, optional): Number of frames read per iteration. Defaults to 1024.
        mic_device (int | str | None, optional): Microphone device index or name. ``None``
            uses the system default. Defaults to None.

    Raises:
        NotImplementedError: If the current platform has no recorder yet.

    Returns:
        RecorderInterface: Recorder for the running operating system.
    """
    match sys.platform:
        case "linux":
            # Imported here so each platform only loads its own audio dependencies.
            from staff_notes.audio.linux import LinuxRecorder

            return LinuxRecorder(
                fs=fs,
                output_dir=output_dir,
                block_size=block_size,
                mic_device=mic_device,
            )
        case "win32" | "darwin":
            raise NotImplementedError(f"No recorder for {sys.platform} yet.")
        case _:
            raise NotImplementedError(f"Unsupported platform: {sys.platform}.")
