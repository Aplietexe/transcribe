import hashlib

from transcribe.model import APP, Request


def provenance(request: Request, data: bytes) -> dict[str, str]:
    return {
        "app": APP,
        "settings": request.settings,
        "revision": request.revision,
        "sha256": hashlib.sha256(data).hexdigest(),
        "input_id": "in-1",
    }


def worker_reply(request: Request, data: bytes) -> dict[str, object]:
    marker = data.decode()
    meta = provenance(request, data)
    if request.kind == "speech":
        return {
            "language": "es" if request.lang == "es" else "en",
            "segments": [{"start": 0.0, "end": 1.0, "text": marker, "words": []}],
            "warnings": [],
            "provenance": meta,
        }
    return {"html": marker, "width": 4, "height": 6, "provenance": meta}
