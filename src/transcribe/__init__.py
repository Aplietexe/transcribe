from typing import Literal

Language = Literal["auto", "es", "en"]
LANGUAGES: dict[str, Language] = {"auto": "auto", "es": "es", "en": "en"}


def package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("transcribe-filter")
    except PackageNotFoundError:
        return "0.0.0"
