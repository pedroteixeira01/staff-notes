import sys

from staff_notes.audio.base import RecorderInterface
from staff_notes.config import Settings


def create_recorder(settings: Settings | None = None) -> RecorderInterface:
    """Create the recorder for the current platform.

    Args:
        settings (Settings | None, optional): Configuration to use. ``None`` loads the cached
            settings from the environment and the config file. Defaults to None.

    Raises:
        NotImplementedError: If the current platform has no recorder yet.

    Returns:
        RecorderInterface: Recorder for the running operating system.
    """
    settings = settings or Settings.get_settings()

    match sys.platform:
        case "linux":
            # Imported here so each platform only loads its own audio dependencies.
            from staff_notes.audio.linux import LinuxRecorder

            return LinuxRecorder(
                fs=settings.frequency,
                output_dir=settings.record_output_path,
                block_size=settings.block_size,
                mic_device=settings.mic_device,
            )
        case "win32" | "darwin":
            raise NotImplementedError(f"No recorder for {sys.platform} yet.")
        case _:
            raise NotImplementedError(f"Unsupported platform: {sys.platform}.")
