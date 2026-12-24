"""Records from a microphone, only between start() and stop()."""

import numpy as np

RATE = 16_000  # samples a second, which is what the speech model expects
LONGEST_SECONDS = 60


class Microphone:
    def __init__(self) -> None:
        self._stream = None
        self._pieces: list[np.ndarray] = []

    def start(self, device: str | None = None) -> None:
        """device is a name that sounddevice knows. None means the default microphone."""
        # Imported here because it needs an audio library that servers don't have.
        import sounddevice

        self.stop()  # in case the last recording was never finished
        left = RATE * LONGEST_SECONDS

        def on_sound(sound: np.ndarray, *_) -> None:
            nonlocal left
            self._pieces.append(sound[:, 0].copy())
            left -= len(sound)
            if left <= 0:
                raise sounddevice.CallbackStop  # turns the microphone off

        extra = None
        if device and device.endswith("Windows WASAPI"):
            # This system refuses our sample rate unless Windows may convert it.
            extra = sounddevice.WasapiSettings(auto_convert=True)
        self._stream = sounddevice.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="float32",
            callback=on_sound,
            device=device,
            extra_settings=extra,
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        """Turn the microphone off. Returns the sound since start(), which isn't saved anywhere."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        pieces, self._pieces = self._pieces, []
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype="float32")
