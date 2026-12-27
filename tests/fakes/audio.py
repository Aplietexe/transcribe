import wave
from pathlib import Path

from transcribe.media import prepare


def speech_flac(folder: Path, pcm: bytes) -> bytes:
    path = folder / "speech.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(pcm)
    with (
        prepare(path, "a" * 64, None, None, None) as source,
        source.payload(1) as frame,
    ):
        return b"".join(frame.chunks)
