"""transcribe-v1 GPU workers: Chandra OCR 2 on vLLM and WhisperX large-v3, one L4 each.

    modal deploy workers/app.py

`OCR().recognize` and `Speech().recognize` take one unit, {"data": bytes, "lang": str}.
OCR reads a PNG with lang "auto". Speech reads a whole recording as s16le mono 16 kHz
PCM with lang "auto", "es" or "en". Each returns a dict that validates as
transcribe.model.Layout or transcribe.model.Speech, with times in seconds from the first
sample, or {"error": str} when that unit can never be recognized. A raised exception is
a worker failure, not a verdict on the unit. Logs carry digests, sizes and timings, never
text or media.
"""

import hashlib
import io
import itertools
import json
import math
import time
import urllib.request
import uuid
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TypedDict, TypeGuard

import modal

APP = "transcribe-v1"
OCR_MODEL = "datalab-to/chandra-ocr-2"
OCR_REVISION = "af93b47dba1b47b6640c86ccf487ed2260ab9a09"
ASR_MODEL = "Systran/faster-whisper-large-v3"
ASR_REVISION = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
OCR_ID = f"{OCR_MODEL}@{OCR_REVISION}"
ASR_ID = f"{ASR_MODEL}@{ASR_REVISION}"
OCR_SETTINGS = "pdfium-300dpi/rgb/chandra0.2.0/layout/vllm0.25.1/bf16/12384"
SPEECH_SETTINGS = (
    "pcm16/16k/mono/whisperx3.8.6/large-v3/fp16/16/"
    "align-en-7a889657-es-272a92b1/torchaudio2.8.0-fa"
)
SPEECH_BATCH = 16
ALIGN_MAX_BATCH = 32
ALIGN_MAX_SAMPLES = 128 * 16000
ALIGN_MAX_PAD_RATIO = 1.25
ALIGN_MIN_SAMPLES = 400
LANGUAGES_WITHOUT_SPACES = frozenset({"ja", "zh"})


class Aligner(NamedTuple):
    bundle: str  # torchaudio 2.8.0 pipeline
    checkpoint: str
    sha256: str
    punkt: str


ALIGNERS = {
    "en": Aligner(
        "WAV2VEC2_ASR_LARGE_LV60K_960H",
        "wav2vec2_fairseq_large_lv60k_asr_ls960.pth",
        "7a88965716fbd598a595209bf45c1210a18a6935cfb0cf53527fc986c5543ac7",
        "english",
    ),
    "es": Aligner(
        "VOXPOPULI_ASR_BASE_10K_ES",
        "wav2vec2_voxpopuli_base_10k_asr_es.pt",
        "272a92b156b78e697e6c7cf7c64f274250a36d0047440e27a895a377d3af818f",
        "spanish",
    ),
}
PUNKT_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/"
    "4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip"
)
PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
# nvidia/cuda:12.9.1-devel-ubuntu24.04 and 12.4.1-cudnn-runtime-ubuntu22.04
CUDA_DEVEL = "nvidia/cuda@sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c"
CUDA_RUNTIME = "nvidia/cuda@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
UV = "0.11.2"

OCR_BATCH = 4
OCR_WAIT_MS = 100
MAX_TOKENS = 12384
RETRIES = 1
SAMPLE_RATE = 16000

HERE = Path(__file__).resolve().parent
OCR_DIR = Path("/models/chandra-ocr-2")
ASR_DIR = Path("/models/faster-whisper-large-v3")
ALIGN_DIR = Path("/models/aligners")
NLTK_DIR = Path("/usr/share/nltk_data")


class Rejected(Exception):
    """The unit itself can never be recognized."""


class Completion(NamedTuple):
    text: str
    tokens: int
    finish: str | None


def emit(event: dict) -> None:
    print(json.dumps(event, separators=(",", ":")), flush=True)


def fingerprint(unit) -> dict:
    data = unit.get("data") if isinstance(unit, dict) else None
    if not isinstance(data, bytes):
        return {}
    return {"sha256": hashlib.sha256(data).hexdigest()[:16], "bytes": len(data)}


def checked(unit, langs: tuple[str, ...]) -> tuple[bytes, str]:
    if not isinstance(unit, dict) or set(unit) != {"data", "lang"}:
        raise Rejected("a unit is a dict with exactly the keys 'data' and 'lang'")
    data, lang = unit["data"], unit["lang"]
    if not isinstance(data, bytes):
        raise Rejected("'data' must be bytes")
    if lang not in langs:
        raise Rejected(f"lang must be one of: {', '.join(langs)}")
    return data, lang


def decode_png(data: bytes):
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise Rejected(f"not a readable PNG image: {error}") from None


def read_pages(units: list, prepare, generate, looping, context: dict) -> list[dict]:
    """Recognize one dynamic batch of pages: one reply per unit, in order."""
    started = time.monotonic()
    replies: list[dict] = []
    notes: list[dict] = []
    pages = {}
    for i, unit in enumerate(units):
        notes.append(fingerprint(unit))
        try:
            data, _ = checked(unit, ("auto",))
            image = decode_png(data)
            prepared = prepare(image)
        except (Rejected, ValueError) as error:
            replies.append({"error": str(error)})
            notes[i]["error"] = str(error)
            continue
        size = {"width": image.width, "height": image.height}
        replies.append(
            {
                "html": "",
                **size,
                "warnings": [],
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR_ID,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "input_id": str(context.get("first_input") or ""),
                },
            }
        )
        notes[i] |= size
        pages[i] = prepared
    order = list(pages)
    done = (
        dict(zip(order, generate([pages[i] for i in order], 0), strict=True))
        if order
        else {}
    )
    tries = dict.fromkeys(order, 0)
    for attempt in range(1, RETRIES + 1):
        again = [i for i in order if looping(done[i].text)]
        if not again:
            break
        done.update(
            zip(again, generate([pages[i] for i in again], attempt), strict=True)
        )
        tries.update(dict.fromkeys(again, attempt))
    for i in order:
        reply, completion = replies[i], done[i]
        reply["html"] = completion.text
        if looping(completion.text):
            reply["warnings"].append("output still repeats after retry")
        if completion.finish == "length":
            reply["warnings"].append(f"output stopped at the {MAX_TOKENS}-token limit")
        if reply["warnings"] or completion.finish != "stop":
            replies[i] = {
                "error": "; ".join(reply["warnings"]) or "incomplete OCR output"
            }
        notes[i] |= {
            "tokens": completion.tokens,
            "finish": completion.finish,
            "retries": tries[i],
        }
    emit(
        {
            "event": "ocr_batch",
            **context,
            "size": len(units),
            "units": notes,
            "seconds": round(time.monotonic() - started, 3),
        }
    )
    return replies


def hear(unit, detect, transcribe, context: dict) -> dict:
    """Recognize one recording. `detect` names the language of its first speech, or
    None without speech; `transcribe` returns aligned WhisperX segments."""
    started = time.monotonic()
    note = {"event": "speech", **context, **fingerprint(unit)}
    try:
        pcm, lang = checked(unit, ("auto", *ALIGNERS))
        if len(pcm) % 2:
            raise Rejected("PCM data must hold whole 16-bit samples")
        language = lang
        if lang == "auto":
            language = detect(pcm) if pcm else None
            if language is not None and language not in ALIGNERS:
                raise Rejected(f"unsupported language: {language}")
        segments = transcribe(pcm, language) if pcm and language else []
        reply = speech_reply(language, segments)
        reply["provenance"] = {
            "app": APP,
            "settings": SPEECH_SETTINGS,
            "revision": ASR_ID,
            "sha256": hashlib.sha256(pcm).hexdigest(),
            "input_id": str(context.get("input") or ""),
        }
        note |= {
            "lang": lang,
            "language": reply["language"],
            "audio_seconds": round(len(pcm) / 2 / SAMPLE_RATE, 3),
            "segments": len(reply["segments"]),
            "words": sum(len(s["words"]) for s in reply["segments"]),
        }
    except Rejected as error:
        reply = {"error": str(error)}
        note["error"] = str(error)
    emit(note | {"seconds": round(time.monotonic() - started, 3)})
    return reply


def speech_reply(language: str | None, segments: list[dict]) -> dict:
    """Shape aligned WhisperX segments as a Speech dict of builtin types only."""
    result, untimed, dropped = [], 0, 0
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        if not (finite(segment.get("start")) and finite(segment.get("end"))):
            dropped += 1
            continue
        words = []
        for word in segment.get("words") or []:
            if finite(word.get("start")) and finite(word.get("end")):
                timed = interval(word["start"], word["end"])
                words.append(timed | {"word": str(word["word"])})
            else:
                untimed += 1
        words.sort(key=lambda w: (w["start"], w["end"]))
        timed = interval(segment["start"], segment["end"])
        result.append(timed | {"text": text, "words": words})
    result.sort(key=lambda s: (s["start"], s["end"]))
    warnings = []
    if not result:
        warnings.append("no speech detected")
    if untimed:
        warnings.append(
            f"words without aligned times left out of the word list: {untimed}"
        )
    if dropped:
        warnings.append(f"segments without valid times omitted: {dropped}")
    return {"language": language, "segments": result, "warnings": warnings}


def finite(value: object) -> TypeGuard[int | float]:
    return (
        value is not None
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def interval(start, end) -> dict:
    # Word times are interpolated separately, so an untimed word can end before it starts.
    start = max(0.0, round(float(start), 3))
    return {"start": start, "end": max(start, round(float(end), 3))}


def _align_blank_id(dictionary: dict[str, int]) -> int:
    for token in ("[pad]", "<pad>"):
        if token in dictionary:
            return dictionary[token]
    return 0


def _prepare_align_text(
    text: str,
    dictionary: dict[str, int],
    language: str,
    blank_id: int,
) -> tuple[list[int], list[int], bool]:
    """Map non-edge characters to aligner token IDs (-1 marks wildcard)."""
    stripped_left = text.lstrip()
    if not stripped_left:
        return [], [], False
    start_idx = len(text) - len(stripped_left)
    end_idx = len(text.rstrip())
    spaced = language not in LANGUAGES_WITHOUT_SPACES
    clean_cdx: list[int] = []
    tokens: list[int] = []
    has_wildcard = False
    for cdx in range(start_idx, end_idx):
        char_ = text[cdx].lower()
        if spaced and char_ == " ":
            char_ = "|"
        code = dictionary.get(char_)
        if code is not None and code >= 0 and code != blank_id:
            clean_cdx.append(cdx)
            tokens.append(code)
        elif char_ not in (" ", "|"):
            # Unknown chars (digits, punctuation, foreign script) and literal chars that
            # collide with blank_id (e.g. '-' == 0 in torchaudio bundles) use wildcard.
            clean_cdx.append(cdx)
            tokens.append(-1)
            has_wildcard = True
    return clean_cdx, tokens, has_wildcard


def _extract_ctc_spans(aligned: Sequence[int], blank_id: int) -> list[tuple[int, int]]:
    """Collapse a frame-wise CTC alignment path into non-blank (start, end) token spans."""
    spans: list[tuple[int, int]] = []
    n = len(aligned)
    i = 0
    while i < n:
        tok = aligned[i]
        if tok == blank_id:
            i += 1
            continue
        j = i + 1
        while j < n and aligned[j] == tok:
            j += 1
        spans.append((i, j))
        i = j
    return spans


def _ctc_forced_align_spans(
    log_probs: Sequence[Sequence[float]],
    tokens: Sequence[int],
    blank_id: int = 0,
) -> list[tuple[int, int]] | None:
    """Pure-Python CTC Viterbi forced alignment matching torchaudio.functional.forced_align."""
    num_frames = len(log_probs)
    num_tokens = len(tokens)
    if num_tokens == 0 or num_frames == 0:
        return None
    repeats = sum(1 for a, b in itertools.pairwise(tokens) if a == b)
    if num_frames < num_tokens + repeats:
        return None

    num_states = 2 * num_tokens + 1
    states = [blank_id] * num_states
    for k, tok in enumerate(tokens):
        states[2 * k + 1] = tok
    can_skip = [
        s >= 2 and states[s] != blank_id and states[s] != states[s - 2]
        for s in range(num_states)
    ]

    neg_inf = -math.inf
    prev = [neg_inf] * num_states
    frame0 = log_probs[0]
    prev[0] = float(frame0[blank_id])
    prev[1] = float(frame0[states[1]])
    backptr: list[bytearray] = [bytearray(num_states)]

    for t in range(1, num_frames):
        frame = log_probs[t]
        curr = [neg_inf] * num_states
        bp = bytearray(num_states)
        s_hi = min(num_states, 2 * t + 2)
        for s in range(s_hi):
            best = prev[s]
            step = 0
            if s >= 1:
                v1 = prev[s - 1]
                if v1 > best:
                    best = v1
                    step = 1
            if can_skip[s]:
                v2 = prev[s - 2]
                if v2 > best:
                    best = v2
                    step = 2
            if best > neg_inf:
                curr[s] = best + float(frame[states[s]])
                bp[s] = step
        prev = curr
        backptr.append(bp)

    end_state = (
        num_states - 1
        if prev[num_states - 1] >= prev[num_states - 2]
        else num_states - 2
    )
    if not math.isfinite(prev[end_state]):
        return None

    aligned = [0] * num_frames
    s = end_state
    for t in range(num_frames - 1, -1, -1):
        aligned[t] = states[s]
        s -= backptr[t][s]

    spans = _extract_ctc_spans(aligned, blank_id)
    return spans if len(spans) == num_tokens else None


def _trellis_spans(
    log_probs: Sequence[Sequence[float]],
    tokens: Sequence[int],
    blank_id: int = 0,
) -> list[tuple[int, int]] | None:
    """WhisperX stay-on-blank trellis fallback for tight segments (L <= T < L + repeats)."""
    num_frames = len(log_probs)
    num_tokens = len(tokens)
    if num_tokens == 0 or num_frames < num_tokens:
        return None

    neg_inf = -math.inf
    prev = [neg_inf] * (num_tokens + 1)
    prev[0] = 0.0
    changed: list[bytearray] = []
    best_t = 0
    best_end = neg_inf
    blk_cum = 0.0

    for t in range(num_frames):
        frame = log_probs[t]
        blk = float(frame[blank_id])
        blk_cum += blk
        curr = [neg_inf] * (num_tokens + 1)
        curr[0] = blk_cum
        row = bytearray(num_tokens)
        j_hi = min(num_tokens, t + 1)
        for j in range(1, j_hi + 1):
            stay = prev[j] + blk
            adv = prev[j - 1] + float(frame[tokens[j - 1]])
            if adv > stay:
                curr[j] = adv
                row[j - 1] = 1
            else:
                curr[j] = stay
        changed.append(row)
        if curr[num_tokens] > best_end:
            best_end = curr[num_tokens]
            best_t = t + 1
        prev = curr

    if best_t == 0 or not math.isfinite(best_end):
        return None

    starts = [0] * num_tokens
    ends = [0] * num_tokens
    j = num_tokens
    cur_end = best_t
    for t in range(best_t, 0, -1):
        if changed[t - 1][j - 1]:
            starts[j - 1] = t - 1
            ends[j - 1] = cur_end
            cur_end = t - 1
            j -= 1
            if j == 0:
                break
    else:
        return None
    return list(zip(starts, ends, strict=True))


def _align_emission_python(
    emission: object,
    tokens: list[int],
    blank_id: int,
    has_wildcard: bool,
) -> list[tuple[int, int]] | None:
    if not isinstance(emission, Sequence):
        return None
    rows: Sequence[Sequence[float]] = emission
    num_frames = len(rows)
    if not tokens or num_frames < len(tokens):
        return None
    num_classes = len(rows[0])
    if num_classes <= 1 or not (0 <= blank_id < num_classes):
        return None
    if any(tok >= num_classes for tok in tokens):
        return None
    if has_wildcard:
        wildcard_id = num_classes
        extended = [
            [
                *frame,
                max(val for idx, val in enumerate(frame) if idx != blank_id),
            ]
            for frame in rows
        ]
        resolved = [wildcard_id if tok < 0 else tok for tok in tokens]
        rows = extended
    else:
        resolved = tokens
    spans = _ctc_forced_align_spans(rows, resolved, blank_id)
    if spans is not None:
        return spans
    return _trellis_spans(rows, resolved, blank_id)


def _interpolate_nearest(values: list[float | None]) -> list[float | None]:
    """Pure-Python equivalent of whisperx.utils.interpolate_nans(..., method='nearest')."""
    valid = [i for i, v in enumerate(values) if v is not None]
    if not valid or len(valid) == len(values):
        return list(values)
    out = list(values)
    first = valid[0]
    first_val = values[first]
    for i in range(first):
        out[i] = first_val
    for left, right in itertools.pairwise(valid):
        if right - left == 1:
            continue
        left_val = values[left]
        right_val = values[right]
        mid = (left + right) // 2
        for i in range(left + 1, mid + 1):
            out[i] = left_val
        for i in range(mid + 1, right):
            out[i] = right_val
    last = valid[-1]
    last_val = values[last]
    for i in range(last + 1, len(values)):
        out[i] = last_val
    return out


def _spans_to_subsegments(
    text: str,
    clean_cdx: list[int],
    char_spans: list[tuple[int, int]],
    sentence_spans: list[tuple[int, int]],
    t1: float,
    t2: float,
    num_frames: int,
    language: str,
    avg_logprob: float | None = None,
) -> list[dict]:
    """Group aligned character frame spans into sentence subsegments and words without pandas."""
    n = len(text)
    ratio = (t2 - t1) / num_frames
    char_f_start: list[int] = [-1] * n
    char_f_end: list[int] = [-1] * n
    for cdx, (f_start, f_end) in zip(clean_cdx, char_spans, strict=True):
        char_f_start[cdx] = f_start
        char_f_end[cdx] = f_end

    if not sentence_spans:
        stripped = text.lstrip()
        s0 = len(text) - len(stripped)
        sentence_spans = [(s0, len(text.rstrip()))] if stripped else [(0, n)]

    spaced = language not in LANGUAGES_WITHOUT_SPACES
    subsegments: list[dict] = []
    for raw_sstart, raw_send in sentence_spans:
        sstart = max(0, min(raw_sstart, n))
        send = max(sstart, min(raw_send, n))
        sentence_text = text[sstart:send]

        s_f_start = -1
        s_f_end = -1
        sentence_words: list[dict] = []
        if spaced:
            pos = sstart
            while pos < send:
                if text[pos] == " ":
                    pos += 1
                    continue
                end_pos = pos + 1
                while end_pos < send and text[end_pos] != " ":
                    end_pos += 1
                w_f_start = -1
                w_f_end = -1
                for cdx in range(pos, end_pos):
                    fs = char_f_start[cdx]
                    if fs >= 0:
                        if w_f_start < 0 or fs < w_f_start:
                            w_f_start = fs
                        fe = char_f_end[cdx]
                        w_f_end = max(w_f_end, fe)
                if w_f_start >= 0:
                    if s_f_start < 0 or w_f_start < s_f_start:
                        s_f_start = w_f_start
                    s_f_end = max(s_f_end, w_f_end)
                word_text = text[pos:end_pos].strip()
                if word_text:
                    word_seg: dict = {"word": word_text}
                    if w_f_start >= 0:
                        word_seg["start"] = round(w_f_start * ratio + t1, 3)
                        word_seg["end"] = round(w_f_end * ratio + t1, 3)
                    sentence_words.append(word_seg)
                pos = end_pos
        else:
            for cdx in range(sstart, send):
                fs = char_f_start[cdx]
                fe = char_f_end[cdx]
                if fs >= 0 and text[cdx] != " ":
                    if s_f_start < 0 or fs < s_f_start:
                        s_f_start = fs
                    s_f_end = max(s_f_end, fe)
                word_text = text[cdx].strip()
                if not word_text:
                    continue
                word_seg = {"word": word_text}
                if fs >= 0:
                    word_seg["start"] = round(fs * ratio + t1, 3)
                    word_seg["end"] = round(fe * ratio + t1, 3)
                sentence_words.append(word_seg)

        s_start = round(s_f_start * ratio + t1, 3) if s_f_start >= 0 else None
        s_end = round(s_f_end * ratio + t1, 3) if s_f_end >= 0 else None

        if sentence_words:
            w_starts = [w.get("start") for w in sentence_words]
            if any(v is None for v in w_starts) and any(
                v is not None for v in w_starts
            ):
                interp_starts = _interpolate_nearest(w_starts)
                interp_ends = _interpolate_nearest(
                    [w.get("end") for w in sentence_words]
                )
                for w, st, en in zip(
                    sentence_words, interp_starts, interp_ends, strict=True
                ):
                    if "start" not in w and st is not None:
                        w["start"] = st
                    if "end" not in w and en is not None:
                        w["end"] = en

        sub: dict = {
            "text": sentence_text,
            "start": s_start,
            "end": s_end,
            "words": sentence_words,
        }
        if avg_logprob is not None:
            sub["avg_logprob"] = avg_logprob
        subsegments.append(sub)

    sub_starts = _interpolate_nearest([s["start"] for s in subsegments])
    sub_ends = _interpolate_nearest([s["end"] for s in subsegments])
    for s, st, en in zip(subsegments, sub_starts, sub_ends, strict=True):
        s["start"] = st
        s["end"] = en

    joiner = " " if spaced else ""
    grouped: dict[tuple[float, float], dict] = {}
    for s in subsegments:
        st, en = s["start"], s["end"]
        if st is None or en is None:
            continue
        key = (st, en)
        if key not in grouped:
            entry: dict = {
                "start": st,
                "end": en,
                "text": s["text"],
                "words": list(s["words"]),
            }
            if avg_logprob is not None:
                entry["avg_logprob"] = s["avg_logprob"]
            grouped[key] = entry
        else:
            grouped[key]["text"] += joiner + s["text"]
            grouped[key]["words"].extend(s["words"])

    if not grouped:
        fallback: dict = {"start": t1, "end": t2, "text": text, "words": []}
        if avg_logprob is not None:
            fallback["avg_logprob"] = avg_logprob
        return [fallback]

    return [grouped[key] for key in sorted(grouped)]


def _batch_segment_indices(
    lengths: list[int],
    max_batch: int = ALIGN_MAX_BATCH,
    max_samples: int = ALIGN_MAX_SAMPLES,
    max_pad_ratio: float = ALIGN_MAX_PAD_RATIO,
) -> list[list[int]]:
    """Sort segment indices by length and pack into VRAM- and padding-bounded batches."""
    if not lengths:
        return []
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    batches: list[list[int]] = []
    current: list[int] = []
    min_len = 0
    for idx in order:
        seg_len = max(lengths[idx], ALIGN_MIN_SAMPLES)
        if not current:
            current = [idx]
            min_len = seg_len
            continue
        next_size = len(current) + 1
        if (
            next_size <= max_batch
            and next_size * seg_len <= max_samples
            and seg_len <= min_len * max_pad_ratio
        ):
            current.append(idx)
        else:
            batches.append(current)
            current = [idx]
            min_len = seg_len
    if current:
        batches.append(current)
    return batches


def align_segments(
    segments: Sequence[dict],
    sample_count: int,
    emit_batches: Callable[[list[tuple[int, int]]], Sequence[tuple[Any, int]]],
    metadata: dict,
    *,
    sentence_splitter=None,
    align_emission: Callable[[Any, list[int], int, bool], list[tuple[int, int]] | None]
    | None = None,
    max_batch: int = ALIGN_MAX_BATCH,
    max_samples: int = ALIGN_MAX_SAMPLES,
    max_pad_ratio: float = ALIGN_MAX_PAD_RATIO,
) -> list[dict]:
    """Align ASR segments with length-sorted batched emissions and pure-Python grouping."""
    if not segments:
        return []
    dictionary: dict[str, int] = metadata["dictionary"]
    language: str = metadata["language"]
    blank_id = _align_blank_id(dictionary)
    max_duration = sample_count / SAMPLE_RATE
    align_fn = align_emission or _align_emission_python

    per_segment: list[list[dict]] = [[] for _ in segments]
    alignable: list[
        tuple[
            int, float, float, str, float | None, list[int], list[int], bool, int, int
        ]
    ] = []
    for sdx, segment in enumerate(segments):
        raw_start, raw_end = segment.get("start"), segment.get("end")
        text = str(segment.get("text", ""))
        avg_logprob = segment.get("avg_logprob")
        if not (finite(raw_start) and finite(raw_end)):
            per_segment[sdx] = [dict(segment)]
            continue
        t1, t2 = float(raw_start), float(raw_end)
        fallback: dict = {"start": t1, "end": t2, "text": text, "words": []}
        if avg_logprob is not None:
            fallback["avg_logprob"] = avg_logprob
        per_segment[sdx] = [fallback]

        if t1 >= max_duration or t2 <= t1:
            continue
        f1 = max(0, int(t1 * SAMPLE_RATE))
        f2 = min(sample_count, int(t2 * SAMPLE_RATE))
        if f2 <= f1:
            continue
        clean_cdx, tokens, has_wildcard = _prepare_align_text(
            text, dictionary, language, blank_id
        )
        if not clean_cdx:
            continue
        alignable.append(
            (sdx, t1, t2, text, avg_logprob, clean_cdx, tokens, has_wildcard, f1, f2)
        )

    if alignable:
        lengths = [item[9] - item[8] for item in alignable]
        batches = _batch_segment_indices(lengths, max_batch, max_samples, max_pad_ratio)
        for batch in batches:
            batch_ranges = [(alignable[i][8], alignable[i][9]) for i in batch]
            emitted = emit_batches(batch_ranges)
            for idx, (emission, num_frames) in zip(batch, emitted, strict=True):
                (
                    sdx,
                    t1,
                    t2,
                    text,
                    avg_logprob,
                    clean_cdx,
                    tokens,
                    has_wildcard,
                    _f1,
                    _f2,
                ) = alignable[idx]
                if num_frames <= 0:
                    continue
                spans = align_fn(emission, tokens, blank_id, has_wildcard)
                if spans is None or len(spans) != len(clean_cdx):
                    continue
                sentence_spans = (
                    list(sentence_splitter.span_tokenize(text))
                    if sentence_splitter is not None
                    else []
                )
                per_segment[sdx] = _spans_to_subsegments(
                    text,
                    clean_cdx,
                    spans,
                    sentence_spans,
                    t1,
                    t2,
                    num_frames,
                    language,
                    avg_logprob,
                )

    aligned: list[dict] = []
    for subsegments in per_segment:
        aligned.extend(subsegments)
    return aligned


def _align_speech_torch(
    segments: Sequence[dict],
    audio,
    model,
    metadata: dict,
    device: str,
    sentence_splitter=None,
) -> list[dict]:
    """Run batched wav2vec2 emissions and torchaudio.functional.forced_align on GPU."""
    import torch  # ty: ignore[import-not-found]
    import torch.nn.functional as F  # ty: ignore[import-not-found]
    from torchaudio.functional import forced_align  # ty: ignore[import-not-found]

    audio_1d = audio[0] if audio.ndim == 2 else audio
    sample_count = int(audio_1d.shape[0])
    model_type = metadata["type"]
    # torchaudio _Wav2Vec2Model applies layer_norm over the whole (B, T) batch; unwrap so
    # each waveform is normalized independently before zero-padding into the batch.
    unwrap_norm = (
        model_type == "torchaudio"
        and bool(getattr(model, "normalize_waveform", False))
        and hasattr(model, "model")
        and not bool(getattr(model, "append_star", False))
    )
    forward_model = model.model if unwrap_norm else model
    is_tensor_audio = torch.is_tensor(audio_1d)
    max_batch = ALIGN_MAX_BATCH if model_type == "torchaudio" else 1

    def emit_batches(batch_ranges: list[tuple[int, int]]) -> list[tuple[Any, int]]:
        batch_size = len(batch_ranges)
        padded_lengths = [max(f2 - f1, ALIGN_MIN_SAMPLES) for f1, f2 in batch_ranges]
        pad_len = max(padded_lengths)
        batch = torch.zeros((batch_size, pad_len), dtype=torch.float32)
        for i, (f1, f2) in enumerate(batch_ranges):
            seg = (
                audio_1d[f1:f2].to(dtype=torch.float32, device="cpu")
                if is_tensor_audio
                else torch.from_numpy(audio_1d[f1:f2]).to(dtype=torch.float32)
            )
            seg_len = f2 - f1
            if seg_len < ALIGN_MIN_SAMPLES:
                seg = F.pad(seg, (0, ALIGN_MIN_SAMPLES - seg_len))
            if unwrap_norm:
                seg = F.layer_norm(seg, seg.shape)
            batch[i, : seg.shape[0]] = seg
        lengths_t = torch.tensor(padded_lengths, dtype=torch.int64, device=device)
        batch_gpu = batch.to(device)
        with torch.inference_mode():
            if model_type == "torchaudio":
                raw_emissions, out_lengths = forward_model(batch_gpu, lengths=lengths_t)
            elif model_type == "huggingface":
                raw_emissions = model(batch_gpu).logits
                out_lengths = None
            else:
                raise NotImplementedError(
                    f"Align model of type {model_type} not supported."
                )
            emissions_cpu = torch.log_softmax(
                raw_emissions, dim=-1, dtype=torch.float32
            ).cpu()
        max_frames = int(emissions_cpu.shape[1])
        if out_lengths is not None:
            frame_counts = [
                max(0, min(int(x), max_frames)) for x in out_lengths.tolist()
            ]
        else:
            frame_counts = [max_frames] * batch_size
        return [
            (emissions_cpu[i, :frames], frames) for i, frames in enumerate(frame_counts)
        ]

    def align_emission(
        emission: Any,
        tokens: list[int],
        blank_id: int,
        has_wildcard: bool,
    ) -> list[tuple[int, int]] | None:
        if not torch.is_tensor(emission):
            return None
        num_frames = int(emission.shape[0])
        num_classes = int(emission.shape[1])
        num_tokens = len(tokens)
        if (
            num_tokens == 0
            or num_frames < num_tokens
            or num_classes <= 1
            or not (0 <= blank_id < num_classes)
        ):
            return None
        if any(tok >= num_classes for tok in tokens):
            return None
        if has_wildcard:
            non_blank_mask = torch.ones(num_classes, dtype=torch.bool)
            non_blank_mask[blank_id] = False
            wildcard_col = emission[:, non_blank_mask].max(dim=1, keepdim=True).values
            emission = torch.cat((emission, wildcard_col), dim=1)
            wildcard_id = num_classes
            resolved = [wildcard_id if tok < 0 else tok for tok in tokens]
        else:
            resolved = tokens
        repeats = sum(1 for a, b in itertools.pairwise(resolved) if a == b)
        if num_frames >= num_tokens + repeats:
            targets = torch.tensor([resolved], dtype=torch.int32)
            aligned_tokens, _ = forced_align(
                emission.unsqueeze(0).contiguous(), targets, blank=blank_id
            )
            spans = _extract_ctc_spans(aligned_tokens[0].tolist(), blank_id)
            if len(spans) == num_tokens:
                return spans
        return _trellis_spans(emission.tolist(), resolved, blank_id)

    return align_segments(
        segments,
        sample_count,
        emit_batches,
        metadata,
        sentence_splitter=sentence_splitter,
        align_emission=align_emission,
        max_batch=max_batch,
    )


def fetch(url: str, path: Path, sha256: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"{url} has sha256 {digest.hexdigest()}, not {sha256}")


def bake_ocr() -> None:
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    snapshot_download(OCR_MODEL, revision=OCR_REVISION, local_dir=OCR_DIR)


def bake_speech() -> None:
    import nltk  # ty: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    snapshot_download(ASR_MODEL, revision=ASR_REVISION, local_dir=ASR_DIR)
    for aligner in ALIGNERS.values():
        url = f"https://download.pytorch.org/torchaudio/models/{aligner.checkpoint}"
        fetch(url, ALIGN_DIR / aligner.checkpoint, aligner.sha256)
    archive = Path("/tmp/punkt_tab.zip")
    fetch(PUNKT_URL, archive, PUNKT_SHA256)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(NLTK_DIR / "tokenizers")
    archive.unlink()
    for aligner in ALIGNERS.values():
        nltk.data.find(f"tokenizers/punkt_tab/{aligner.punkt}/")


BAKE_ENV: dict[str, str | None] = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_XET_HIGH_PERFORMANCE": "1",
}
OFFLINE: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}
ocr_image = (
    modal.Image.from_registry(CUDA_DEVEL, add_python="3.12")
    .apt_install("build-essential")
    .uv_sync(str(HERE / "ocr"), uv_version=UV)
    .run_function(bake_ocr, env=BAKE_ENV)
    .env(
        OFFLINE | {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_NO_USAGE_STATS": "1"}
    )
)
speech_image = (
    modal.Image.from_registry(CUDA_RUNTIME, add_python="3.12")
    .apt_install("ffmpeg")
    .uv_sync(str(HERE / "speech"), uv_version=UV)
    .run_function(bake_speech, env=BAKE_ENV)
    .env(OFFLINE)
)


class _WorkerConfig(TypedDict):
    gpu: str
    cpu: int
    min_containers: int
    max_containers: int
    scaledown_window: int
    retries: int


WORKER: _WorkerConfig = {
    "gpu": "L4",
    "cpu": 4,
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 60,
    "retries": 0,
}
app = modal.App(APP)


@app.cls(image=ocr_image, memory=24576, startup_timeout=900, timeout=1500, **WORKER)
class OCR:
    @modal.enter()
    def load(self):
        started = time.monotonic()
        import torch  # ty: ignore[import-not-found]
        from chandra.model.util import (  # ty: ignore[import-not-found]
            detect_repeat_token,
            scale_to_fit,
        )
        from chandra.prompts import PROMPT_MAPPING  # ty: ignore[import-not-found]
        from chandra.settings import settings  # ty: ignore[import-not-found]
        from PIL import Image
        from transformers import AutoProcessor  # ty: ignore[import-not-found]
        from vllm import LLM, SamplingParams  # ty: ignore[import-not-found]

        llm = LLM(
            model=str(OCR_DIR),
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
            max_model_len=MAX_TOKENS + 8192,
            max_num_seqs=OCR_BATCH,
            limit_mm_per_prompt={"image": 1},
            enforce_eager=True,
            mm_processor_kwargs={"min_pixels": 3136, "max_pixels": 6291456},
            gdn_prefill_backend="triton",
            seed=0,
        )
        content = [
            {"type": "image"},
            {"type": "text", "text": PROMPT_MAPPING["ocr_layout"]},
        ]
        prompt = AutoProcessor.from_pretrained(str(OCR_DIR)).apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        def prepare(image):
            short = min(image.size)
            if short < settings.MIN_IMAGE_DIM:
                k = settings.MIN_IMAGE_DIM / short
                size = (int(image.width * k), int(image.height * k))
                image = image.resize(size, Image.Resampling.LANCZOS)
            return scale_to_fit(image)

        def generate(images, attempt):
            sampling = (
                SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, seed=0)
                if attempt == 0
                else SamplingParams(
                    temperature=min(0.2 * attempt, 0.8),
                    top_p=0.95,
                    max_tokens=MAX_TOKENS,
                    seed=attempt,
                )
            )
            requests = [
                {"prompt": prompt, "multi_modal_data": {"image": image}}
                for image in images
            ]
            outputs = llm.generate(requests, sampling, use_tqdm=False)
            firsts = [output.outputs[0] for output in outputs]
            return [
                Completion(c.text, len(c.token_ids), c.finish_reason) for c in firsts
            ]

        def looping(text):
            return detect_repeat_token(text) or (
                len(text) > 50 and detect_repeat_token(text, cut_from_end=50)
            )

        self.engine = prepare, generate, looping
        self.worker = uuid.uuid4().hex[:8]
        self.batches = 0
        emit(
            {
                "event": "ready",
                "worker": self.worker,
                "model": OCR_ID,
                "device": torch.cuda.get_device_name(),
                "seconds": round(time.monotonic() - started, 3),
            }
        )

    @modal.batched(max_batch_size=OCR_BATCH, wait_ms=OCR_WAIT_MS)
    def recognize(self, units: list[dict]) -> list[dict]:
        self.batches += 1
        context = {
            "worker": self.worker,
            "batch": self.batches,
            "first_input": modal.current_input_id(),
        }
        return read_pages(units, *self.engine, context)


@app.cls(image=speech_image, memory=12288, startup_timeout=600, timeout=1800, **WORKER)
class Speech:
    @modal.enter()
    def load(self):
        started = time.monotonic()
        import numpy as np  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        import whisperx  # ty: ignore[import-not-found]
        from nltk.tokenize import PunktTokenizer  # ty: ignore[import-not-found]

        asr = whisperx.load_model(
            str(ASR_DIR), device="cuda", compute_type="float16", local_files_only=True
        )
        vad = asr.vad_model
        aligners = {
            language: whisperx.load_align_model(
                language, "cuda", model_name=aligner.bundle, model_dir=str(ALIGN_DIR)
            )
            for language, aligner in ALIGNERS.items()
        }
        splitters = {
            language: PunktTokenizer(aligner.punkt)
            for language, aligner in ALIGNERS.items()
        }

        def samples(pcm):
            return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768

        def detect(pcm):
            audio = samples(pcm)
            scores = vad(
                {"waveform": vad.preprocess_audio(audio), "sample_rate": SAMPLE_RATE}
            )
            chunks = vad.merge_chunks(
                scores,
                30,
                onset=asr._vad_params["vad_onset"],
                offset=asr._vad_params["vad_offset"],
            )
            if not chunks:
                return None
            start, end = (int(chunks[0][k] * SAMPLE_RATE) for k in ("start", "end"))
            return asr.detect_language(audio[start:end])

        def transcribe(pcm, language):
            audio = samples(pcm)
            result = asr.transcribe(audio, batch_size=SPEECH_BATCH, language=language)
            segments = result["segments"]
            if not segments:
                return []
            model, metadata = aligners[language]
            return _align_speech_torch(
                segments, audio, model, metadata, "cuda", splitters[language]
            )

        self.engine = detect, transcribe
        self.worker = uuid.uuid4().hex[:8]
        emit(
            {
                "event": "ready",
                "worker": self.worker,
                "model": ASR_ID,
                "aligners": {lang: a.bundle for lang, a in ALIGNERS.items()},
                "device": torch.cuda.get_device_name(),
                "seconds": round(time.monotonic() - started, 3),
            }
        )

    @modal.method()
    def recognize(self, unit: dict) -> dict:
        context = {"worker": self.worker, "input": modal.current_input_id()}
        return hear(unit, *self.engine, context)
