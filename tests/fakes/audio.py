import wave
from pathlib import Path

from transcribe.media import flac


def speech_flac(folder: Path, pcm: bytes) -> bytes:
    path = folder / "speech.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(pcm)
    return flac(path)
