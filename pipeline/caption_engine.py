"""Whisper word-timestamp alignment and Zack D. Films clean white ASS caption generator."""

import json
import subprocess
from pathlib import Path

from pipeline.config import CAPTION_STYLE, VIDEO_HEIGHT, VIDEO_WIDTH, WHISPER_CLI


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360000
    m = (cs_total % 360000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def extract_word_timestamps(audio_wav: Path, work_dir: Path) -> list[dict]:
    """Run local Whisper to obtain exact word-level timestamps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(WHISPER_CLI),
        str(audio_wav),
        "--model",
        "base",
        "--language",
        "en",
        "--word_timestamps",
        "True",
        "--output_format",
        "json",
        "--output_dir",
        str(work_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    json_path = work_dir / f"{audio_wav.stem}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Whisper JSON missing: {json_path}\n{res.stderr}")
    data = json.loads(json_path.read_text())
    words = []
    for seg in data.get("segments", []):
        for w in seg.get("words", []):
            txt = w.get("word", "").strip()
            if txt:
                words.append(
                    {
                        "word": txt,
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                        "probability": round(float(w.get("probability", 1.0)), 4),
                    }
                )
    return words


_BOUNDARY_WORDS = {
    "beneath",
    "through",
    "across",
    "inside",
    "outside",
    "until",
    "while",
    "against",
    "under",
    "into",
    "onto",
    "about",
    "with",
    "without",
    "before",
    "after",
    "and",
    "but",
    "yet",
    "so",
    "as",
}


def chunk_words_for_zack_style(
    words: list[dict],
    max_words: int | None = None,
    max_chars: int | None = None,
) -> list[dict]:
    """Group Whisper word timestamps into crisp 1-line Zack-style phrase cards."""
    if max_words is None:
        max_words = int(CAPTION_STYLE.get("max_words_per_chunk", 3))
    if max_chars is None:
        max_chars = int(CAPTION_STYLE.get("max_chars_per_line", 21))

    chunks: list[dict] = []
    buf: list[dict] = []

    for idx, w in enumerate(words):
        clean_low = w["word"].lower().strip(".,!?—;:")
        cur_chars = sum(len(x["word"]) + 1 for x in buf)

        # Flush cleanly BEFORE boundary prepositions/conjunctions so phrases never orphan
        if buf and (
            (len(buf) >= 2 and clean_low in _BOUNDARY_WORDS)
            or (cur_chars + len(w["word"]) > (max_chars + (4 if len(buf) == 1 else 0)) and len(buf) >= 1)
        ):
            cleaned = " ".join(x["word"] for x in buf).replace(" ,", ",").replace(" .", ".")
            chunks.append(
                {
                    "text": cleaned,
                    "start": buf[0]["start"],
                    "end": max(buf[-1]["end"], buf[0]["start"] + 0.16),
                    "words": list(buf),
                }
            )
            buf = []

        buf.append(w)
        txt = w["word"]
        next_gap = (words[idx + 1]["start"] - w["end"]) if idx + 1 < len(words) else 99.0
        total_chars = sum(len(x["word"]) + 1 for x in buf)
        ends_hard_punct = txt.endswith((".", "!", "?", "—", ";", ":"))
        ends_comma = txt.endswith(",")
        # Avoid flushing a 1-word orphan on a trailing comma (e.g., "Now,") unless followed by a long pause
        comma_flush = ends_comma and (len(buf) >= 2 or next_gap > 0.28 or len(txt) >= 12)

        if (
            len(buf) >= max_words
            or (total_chars >= max_chars and len(buf) >= 2)
            or total_chars >= (max_chars + 5)
            or ends_hard_punct
            or comma_flush
            or next_gap >= 0.15
        ):
            cleaned = " ".join(x["word"] for x in buf).replace(" ,", ",").replace(" .", ".")
            chunks.append(
                {
                    "text": cleaned,
                    "start": buf[0]["start"],
                    "end": max(buf[-1]["end"], buf[0]["start"] + 0.16),
                    "words": list(buf),
                }
            )
            buf = []

    if buf:
        cleaned = " ".join(x["word"] for x in buf)
        chunks.append({"text": cleaned, "start": buf[0]["start"], "end": buf[-1]["end"], "words": list(buf)})

    # Rebalance 3+1 and 1+3 single-word orphans into clean 2+2 word cards ONLY within continuous speech (<0.22s gap)
    # so spotlight words after an intentional focus/sentence pause never pop onto screen prematurely before the pause!
    rebalanced: list[dict] = []
    for c in chunks:
        c_words = c.get("words") or []
        if (
            rebalanced
            and len(c_words) == 1
            and len(rebalanced[-1].get("words") or []) == 3
            and not rebalanced[-1]["text"].endswith((".", "!", "?", "—", ";", ":"))
            and (c["start"] - rebalanced[-1]["end"]) <= 0.22
        ):
            prev_w = list(rebalanced[-1]["words"])
            left_w = prev_w[:2]
            right_w = [prev_w[2], c_words[0]]
            rebalanced[-1] = {
                "text": " ".join(x["word"] for x in left_w).replace(" ,", ",").replace(" .", "."),
                "start": left_w[0]["start"],
                "end": max(left_w[-1]["end"], left_w[0]["start"] + 0.16),
                "words": left_w,
            }
            rebalanced.append(
                {
                    "text": " ".join(x["word"] for x in right_w).replace(" ,", ",").replace(" .", "."),
                    "start": right_w[0]["start"],
                    "end": max(right_w[-1]["end"], right_w[0]["start"] + 0.16),
                    "words": right_w,
                }
            )
        else:
            rebalanced.append(c)

    rebalanced2: list[dict] = []
    idx_r = 0
    while idx_r < len(rebalanced):
        cur = rebalanced[idx_r]
        cur_w = cur.get("words") or []
        if (
            idx_r + 1 < len(rebalanced)
            and len(cur_w) == 1
            and not cur["text"].endswith((".", "!", "?", "—", ";", ":"))
            and len(rebalanced[idx_r + 1].get("words") or []) == 3
            and (rebalanced[idx_r + 1]["start"] - cur["end"]) <= 0.20
        ):
            nxt_w = list(rebalanced[idx_r + 1]["words"])
            left_w = [cur_w[0], nxt_w[0]]
            right_w = nxt_w[1:]
            rebalanced2.append(
                {
                    "text": " ".join(x["word"] for x in left_w).replace(" ,", ",").replace(" .", "."),
                    "start": left_w[0]["start"],
                    "end": max(left_w[-1]["end"], left_w[0]["start"] + 0.16),
                    "words": left_w,
                }
            )
            rebalanced2.append(
                {
                    "text": " ".join(x["word"] for x in right_w).replace(" ,", ",").replace(" .", "."),
                    "start": right_w[0]["start"],
                    "end": max(right_w[-1]["end"], right_w[0]["start"] + 0.16),
                    "words": right_w,
                }
            )
            idx_r += 2
        else:
            rebalanced2.append(cur)
            idx_r += 1
    chunks = rebalanced2

    # Merge any remaining 1-word orphan chunks ONLY across tight continuous speech (never across intentional pauses)
    merged: list[dict] = []
    for c in chunks:
        is_terminal_orphan = (
            len(c["text"].split()) == 1
            and c["text"].endswith((".", "!", "?", "—", ";", ":"))
        )
        max_gap = 0.24 if is_terminal_orphan else 0.18
        max_width = max(24, max_chars + 6) if is_terminal_orphan else (max_chars + 4)
        if (
            merged
            and len(c["text"].split()) == 1
            and len(merged[-1]["text"].split()) <= 2
            and not merged[-1]["text"].endswith((".", "!", "?", "—", ";", ":"))
            and (c["start"] - merged[-1]["end"]) <= max_gap
            and (len(merged[-1]["text"]) + 1 + len(c["text"])) <= max_width
        ):
            merged[-1]["text"] = f"{merged[-1]['text']} {c['text']}"
            merged[-1]["end"] = max(merged[-1]["end"], c["end"])
            merged[-1]["words"] = list(merged[-1].get("words") or []) + list(c.get("words") or [])
        else:
            merged.append(c)

    # Second pass: merge any remaining leading 1-word orphan forward into the next phrase (within continuous speech)
    final_chunks: list[dict] = []
    i = 0
    while i < len(merged):
        cur = merged[i]
        if (
            i + 1 < len(merged)
            and len(cur["text"].split()) == 1
            and len(merged[i + 1]["text"].split()) <= 2
            and not cur["text"].endswith((".", "!", "?", "—", ";", ":"))
            and (merged[i + 1]["start"] - cur["end"]) <= 0.20
            and (len(cur["text"]) + 1 + len(merged[i + 1]["text"])) <= (max_chars + 5)
        ):
            nxt = dict(merged[i + 1])
            nxt["text"] = f"{cur['text']} {nxt['text']}"
            nxt["start"] = cur["start"]
            nxt["words"] = list(cur.get("words") or []) + list(nxt.get("words") or [])
            final_chunks.append(nxt)
            i += 2
        else:
            final_chunks.append(cur)
            i += 1

    # Fallback rebalance: eliminate any remaining 1-word orphan chunks when not separated by a dramatic >0.28s pause
    rebalanced_final: list[dict] = []
    rebalance_max_width = max(24, max_chars + 6)
    j = 0
    while j < len(final_chunks):
        c = dict(final_chunks[j])
        if len(c["text"].split()) == 1:
            prev_gap = (c["start"] - rebalanced_final[-1]["end"]) if rebalanced_final else 99.0
            next_gap_f = (final_chunks[j + 1]["start"] - c["end"]) if (j + 1 < len(final_chunks)) else 99.0
            prev_ok = (
                bool(rebalanced_final)
                and prev_gap <= 0.26
                and not rebalanced_final[-1]["text"].endswith((".", "!", "?", "—", ";", ":"))
            )
            next_ok = (
                j + 1 < len(final_chunks)
                and next_gap_f <= 0.26
                and not c["text"].endswith((".", "!", "?", "—", ";", ":"))
            )
            if (
                prev_ok
                and len(rebalanced_final[-1]["text"].split()) >= 3
                and len(rebalanced_final[-1].get("words") or []) >= 3
            ):
                prev_words = list(rebalanced_final[-1]["words"])
                last_w = prev_words[-1]
                cur_words = [last_w] + list(c.get("words") or [])
                cand_text = (
                    " ".join(x["word"] for x in cur_words).replace(" ,", ",").replace(" .", ".").strip()
                    if c.get("words")
                    else f"{last_w['word']} {c['text']}".strip()
                )
                if len(cand_text) <= rebalance_max_width:
                    kept_words = prev_words[:-1]
                    rebalanced_final[-1]["words"] = kept_words
                    rebalanced_final[-1]["text"] = (
                        " ".join(x["word"] for x in kept_words).replace(" ,", ",").replace(" .", ".").strip()
                    )
                    rebalanced_final[-1]["end"] = max(
                        kept_words[-1]["end"], kept_words[0]["start"] + 0.16
                    )
                    c["words"] = cur_words
                    c["text"] = cand_text
                    c["start"] = last_w["start"]
                    c["end"] = max(c["end"], cur_words[-1]["end"])
                    rebalanced_final.append(c)
                    j += 1
                    continue
            if prev_ok and (len(rebalanced_final[-1]["text"]) + 1 + len(c["text"])) <= rebalance_max_width:
                rebalanced_final[-1]["text"] = f"{rebalanced_final[-1]['text']} {c['text']}"
                rebalanced_final[-1]["end"] = max(rebalanced_final[-1]["end"], c["end"])
                rebalanced_final[-1]["words"] = list(rebalanced_final[-1].get("words") or []) + list(c.get("words") or [])
                j += 1
                continue
            if next_ok:
                nxt = dict(final_chunks[j + 1])
                if (len(c["text"]) + 1 + len(nxt["text"])) <= rebalance_max_width:
                    nxt["text"] = f"{c['text']} {nxt['text']}"
                    nxt["start"] = c["start"]
                    nxt["words"] = list(c.get("words") or []) + list(nxt.get("words") or [])
                    final_chunks[j + 1] = nxt
                    j += 1
                    continue
                nxt_words = list(nxt.get("words") or [])
                if len(nxt["text"].split()) >= 3 and len(nxt_words) >= 3:
                    first_w = nxt_words[0]
                    cur_words = list(c.get("words") or []) + [first_w]
                    cand_text = (
                        " ".join(x["word"] for x in cur_words).replace(" ,", ",").replace(" .", ".").strip()
                        if c.get("words")
                        else f"{c['text']} {first_w['word']}".strip()
                    )
                    if len(cand_text) <= rebalance_max_width:
                        rem_words = nxt_words[1:]
                        nxt["words"] = rem_words
                        nxt["text"] = (
                            " ".join(x["word"] for x in rem_words).replace(" ,", ",").replace(" .", ".").strip()
                        )
                        nxt["start"] = rem_words[0]["start"]
                        nxt["end"] = max(rem_words[-1]["end"], rem_words[0]["start"] + 0.16)
                        final_chunks[j + 1] = nxt
                        c["words"] = cur_words
                        c["text"] = cand_text
                        c["end"] = max(c["end"], cur_words[-1]["end"])
                        rebalanced_final.append(c)
                        j += 1
                        continue
            if next_ok:
                nxt = dict(final_chunks[j + 1])
                nxt["text"] = f"{c['text']} {nxt['text']}"
                nxt["start"] = c["start"]
                nxt["words"] = list(c.get("words") or []) + list(nxt.get("words") or [])
                final_chunks[j + 1] = nxt
                j += 1
                continue
            if prev_ok:
                rebalanced_final[-1]["text"] = f"{rebalanced_final[-1]['text']} {c['text']}"
                rebalanced_final[-1]["end"] = max(rebalanced_final[-1]["end"], c["end"])
                rebalanced_final[-1]["words"] = list(rebalanced_final[-1].get("words") or []) + list(c.get("words") or [])
                j += 1
                continue
        rebalanced_final.append(c)
        j += 1
    chunks = rebalanced_final

    # Clamp Frame 0 hook start to 0.0s when narration onset <= 0.25s
    if chunks and chunks[0]["start"] <= 0.25:
        chunks[0]["start"] = 0.0

    # Enforce monotonic starts and ends across chunks and words, and close micro-flicker gaps (<80ms)
    prev_end = 0.0
    for i, c in enumerate(chunks):
        c["start"] = max(prev_end, float(c["start"]))
        c["end"] = max(c["start"], float(c["end"]))
        w_list = c.get("words") or []
        w_prev = c["start"]
        for w in w_list:
            w["start"] = max(w_prev, float(w["start"]))
            w["end"] = max(w["start"], float(w["end"]))
            w_prev = w["end"]
        if w_list:
            c["end"] = max(c["end"], w_list[-1]["end"])
        if i + 1 < len(chunks):
            next_start = max(c["start"], float(chunks[i + 1]["start"]))
            gap = next_start - c["end"]
            if gap < 0.08:
                c["end"] = next_start
        for w in w_list:
            w["end"] = min(float(w["end"]), c["end"])
            w["start"] = min(float(w["start"]), float(w["end"]))
        prev_end = c["end"]
    return chunks


def _resolve_card_end_time(
    start_s: float,
    raw_end_s: float,
    next_start_s: float | None,
    text: str,
    total_dur: float | None = None,
) -> float:
    """Hold cards seamlessly across continuous speech (<0.26s), but clear cleanly during intentional pauses."""
    e = max(start_s + 0.12, raw_end_s)
    ends_sentence = text.rstrip().endswith((".", "!", "?"))
    if next_start_s is not None:
        if e >= next_start_s:
            return next_start_s
        gap = next_start_s - e
        # Continuous speech without sentence-final full stop: bridge smoothly (zero flicker)
        if gap <= 0.26 and not (ends_sentence and gap >= 0.20):
            return next_start_s
        # Intentional focus or sentence pause (>0.26s): hold for a crisp 0.14s decay then clear to blank
        return min(next_start_s - 0.06, e + 0.14)
    if total_dur is not None and total_dur - e <= 0.45:
        return max(e, total_dur - 0.06)
    return e


def write_ass_file(chunks: list[dict], out_ass: Path, total_dur: float | None = None) -> Path:
    """Write ASS subtitle file matching Zack D. Films exact lower-third typography."""
    st = CAPTION_STYLE
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {VIDEO_WIDTH}
PlayResY: {VIDEO_HEIGHT}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ZackMain,{st['font_name']},{st['font_size']},{st['primary_colour']},&H000000FF,{st['outline_colour']},{st['back_colour']},{st['bold']},0,0,0,100,100,0,0,1,{st['outline']},{st['shadow']},{st['alignment']},{st['margin_l']},{st['margin_r']},{st['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for idx, c in enumerate(chunks):
        txt = c["text"].replace("{", "(").replace("}", ")")
        s = float(c["start"])
        next_s = float(chunks[idx + 1]["start"]) if idx + 1 < len(chunks) else None
        e = _resolve_card_end_time(s, float(c["end"]), next_s, txt, total_dur=total_dur)
        lines.append(
            f"Dialogue: 0,{_fmt_ass_time(s)},{_fmt_ass_time(e)},ZackMain,,0,0,0,,{txt}\n"
        )
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def _load_caption_font(size: int):
    from PIL import ImageFont

    candidates = [
        (CAPTION_STYLE.get("font_path", "/System/Library/Fonts/Avenir Next.ttc"), int(CAPTION_STYLE.get("font_index", 8))),
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ]
    for path, idx in candidates:
        p = Path(path)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size, index=idx)
            except Exception:
                continue
    return ImageFont.load_default()


def _wrap_caption_text(text: str, max_chars: int = 18) -> str:
    words = text.split()
    if len(text) <= max_chars or len(words) <= 2:
        return text
    mid = max(1, len(words) // 2)
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def _fit_caption_font_and_text(
    draw,
    text: str,
    base_size: int = 76,
    max_width_px: int = 840,
    stroke_w: int = 6,
):
    """Fit bold mobile-legible display typography cleanly within 840px safe margin."""
    clean = text.strip()
    for sz in (base_size, base_size - 4, base_size - 8):
        font = _load_caption_font(sz)
        bbox = draw.textbbox((0, 0), clean, font=font, stroke_width=stroke_w)
        if (bbox[2] - bbox[0]) <= max_width_px:
            return font, clean
    wrapped = _wrap_caption_text(clean, max_chars=18)
    for sz in (base_size - 4, base_size - 8, base_size - 12):
        font = _load_caption_font(sz)
        bbox = draw.textbbox((0, 0), wrapped, font=font, stroke_width=stroke_w)
        if (bbox[2] - bbox[0]) <= max_width_px:
            return font, wrapped
    return _load_caption_font(base_size - 12), wrapped


def render_caption_card_png(
    text: str,
    out_png: Path,
    highlight_terms: set[str] | None = None,
) -> Path:
    """Render a single transparent RGBA mobile-legible caption card with restrained semantic accent."""
    from PIL import Image, ImageDraw, ImageFilter

    strip_w = VIDEO_WIDTH
    strip_h = int(CAPTION_STYLE.get("strip_height", 340))
    base_size = int(CAPTION_STYLE.get("font_size", 76))
    stroke_w = int(round(float(CAPTION_STYLE.get("outline", 6.0))))
    margin_l = int(CAPTION_STYLE.get("margin_l", 120))
    margin_r = int(CAPTION_STYLE.get("margin_r", 120))
    max_width_px = strip_w - margin_l - margin_r
    primary_rgba = tuple(CAPTION_STYLE.get("primary_rgba", (247, 249, 252, 255)))
    accent_rgba = tuple(CAPTION_STYLE.get("accent_rgba", (255, 209, 102, 255)))
    stroke_rgba = tuple(CAPTION_STYLE.get("stroke_rgba", (11, 14, 20, 255)))

    probe_draw = ImageDraw.Draw(Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0)))
    font, rendered_txt = _fit_caption_font_and_text(
        probe_draw, text, base_size=base_size, max_width_px=max_width_px, stroke_w=stroke_w
    )

    lines = rendered_txt.split("\n")
    ascent, descent = font.getmetrics()
    line_h = ascent + descent + 10
    total_h = line_h * len(lines) - 10
    start_y = (strip_h - total_h) * 0.5 + ascent * 0.52

    shadow_layer = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    sdraw.multiline_text(
        (strip_w // 2, strip_h // 2 + 4),
        rendered_txt,
        font=font,
        fill=(0, 0, 0, 190),
        stroke_width=stroke_w + 1,
        stroke_fill=(0, 0, 0, 190),
        anchor="mm",
        align="center",
        spacing=10,
    )
    canvas = shadow_layer.filter(ImageFilter.GaussianBlur(radius=2.8))
    draw = ImageDraw.Draw(canvas)

    norm_highlights = {t.lower().strip(".,!?—;:") for t in (highlight_terms or set()) if str(t).strip()}
    multi_highlights = [h.split() for h in sorted(norm_highlights, key=len, reverse=True) if " " in h]
    hyphen_parts = {part for h in norm_highlights if "-" in h for part in h.split("-") if len(part) >= 3}

    for li, line in enumerate(lines):
        cy = start_y + li * line_h
        tokens = line.split(" ")
        clean_tokens = [tok.lower().strip(".,!?—;:") for tok in tokens]
        accent_mask = [False] * len(tokens)
        # 1) Match multi-word highlight phrases first (e.g. "grand piano", "six atmospheres")
        matched_line = False
        for phrase in multi_highlights:
            plen = len(phrase)
            for start_i in range(len(clean_tokens) - plen + 1):
                if clean_tokens[start_i : start_i + plen] == phrase:
                    for k in range(start_i, start_i + plen):
                        accent_mask[k] = True
                    matched_line = True
                    break
            if matched_line:
                break
        # 2) Otherwise match single-token or hyphenated highlight terms
        if not matched_line:
            for ti, ctok in enumerate(clean_tokens):
                if ctok in norm_highlights or (ctok in hyphen_parts) or ("-" in ctok and any(p in norm_highlights for p in ctok.split("-"))):
                    accent_mask[ti] = True
                    break

        full_w = draw.textlength(line, font=font)
        cx = (strip_w - full_w) * 0.5
        space_w = draw.textlength(" ", font=font)
        for ti, tok in enumerate(tokens):
            fill_col = accent_rgba if accent_mask[ti] else primary_rgba
            draw.text(
                (cx, cy),
                tok,
                font=font,
                fill=fill_col,
                stroke_width=stroke_w,
                stroke_fill=stroke_rgba,
                anchor="lm",
            )
            cx += draw.textlength(tok, font=font) + space_w

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def render_caption_overlay_track(
    chunks: list[dict],
    total_dur: float,
    out_dir: Path,
    highlight_terms: set[str] | None = None,
) -> Path:
    """Render mobile-legible bold RGBA caption strips centered in safe lower-third zone."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("cap_*.png"):
        old_png.unlink()

    strip_w = VIDEO_WIDTH
    strip_h = int(CAPTION_STYLE.get("strip_height", 340))
    blank_path = out_dir / "cap_blank.png"
    Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0)).save(blank_path)

    manifest_lines: list[str] = []
    cursor = 0.0
    for idx, ch in enumerate(chunks):
        ch_s = float(ch["start"])
        if idx == 0 and ch_s <= 0.25:
            ch_s = 0.0
        s = max(cursor, ch_s)
        next_s = float(chunks[idx + 1]["start"]) if idx + 1 < len(chunks) else None
        e = _resolve_card_end_time(s, float(ch["end"]), next_s, str(ch.get("text", "")), total_dur=total_dur)
        if s - cursor > 0.005:
            manifest_lines.append(f"file '{blank_path.name}'\n")
            manifest_lines.append(f"duration {s - cursor:.4f}\n")

        card_path = out_dir / f"cap_{idx:03d}.png"
        render_caption_card_png(ch["text"], card_path, highlight_terms=highlight_terms)
        manifest_lines.append(f"file '{card_path.name}'\n")
        manifest_lines.append(f"duration {e - s:.4f}\n")
        cursor = e

    tail = max(0.05, total_dur + 0.02 - cursor)
    manifest_lines.append(f"file '{blank_path.name}'\n")
    manifest_lines.append(f"duration {tail:.4f}\n")
    manifest_lines.append(f"file '{blank_path.name}'\n")

    concat_path = out_dir / "captions_concat.txt"
    concat_path.write_text("".join(manifest_lines), encoding="utf-8")
    return concat_path


def reconcile_words_with_script(words: list[dict], script_text: str) -> list[dict]:
    """Align Whisper word timestamps back to exact script spelling (preserving numbers like 16,000)."""
    import difflib
    import re

    # Merge punctuation/digit suffix tokens emitted by Whisper (e.g. "16" + ",000" -> "16,000", "Earth" + "'s")
    merged_words: list[dict] = []
    for w in words:
        raw_txt = str(w.get("word", ""))
        stripped = raw_txt.strip()
        if merged_words and stripped and stripped.startswith(("-", ",", ".", "'", "’", "%")):
            merged_words[-1]["word"] = merged_words[-1]["word"].rstrip() + stripped
            merged_words[-1]["end"] = max(merged_words[-1]["end"], w["end"])
        else:
            merged_words.append(dict(w))

    spoken_digits = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "eleven": "11",
        "twelve": "12",
        "thirteen": "13",
        "fourteen": "14",
        "fifteen": "15",
        "sixteen": "16",
        "seventeen": "17",
        "eighteen": "18",
        "nineteen": "19",
        "twenty": "20",
        "thirty": "30",
        "forty": "40",
        "fifty": "50",
        "sixty": "60",
        "seventy": "70",
        "eighty": "80",
        "ninety": "90",
    }

    def norm(tok: str) -> str:
        t = tok.lower().strip(".,!?;:\"'()[]—–")
        t = re.sub(r"(\d+(?:\.\d+)?)%", r"\1percent", t)
        t = re.sub(r"(\d+(?:\.\d+)?)mm\b", r"\1millimeters", t)
        t = re.sub(r"(\d+(?:\.\d+)?)cm\b", r"\1centimeters", t)
        if t in ("mm", "millimeter"):
            t = "millimeters"
        elif t in ("cm", "centimeter"):
            t = "centimeters"
        cleaned = re.sub(r"[^a-z0-9]", "", t)
        return spoken_digits.get(cleaned, cleaned)

    raw_ref: list[str] = []
    for tok in script_text.replace("—", " ").replace("–", " ").split():
        raw_ref.append(tok)

    w_norm = [norm(w["word"]) for w in merged_words]
    r_norm = [norm(t) for t in raw_ref]
    sm = difflib.SequenceMatcher(None, w_norm, r_norm, autojunk=False)
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for wi, rj in zip(range(i1, i2), range(j1, j2)):
                item = dict(merged_words[wi])
                # Always restore script punctuation/commas (e.g. "1,200", "16,000") when alphanumeric digits match
                item["word"] = raw_ref[rj]
                out.append(item)
        elif tag == "replace":
            # 1:1 phonetic fix (e.g. "pain" -> "pane") or 1:2 split ("subsank," -> "sub" "sank,")
            if (i2 - i1) == 1 and (j2 - j1) == 2:
                joined_ref = r_norm[j1] + r_norm[j1 + 1]
                if w_norm[i1] == joined_ref or difflib.SequenceMatcher(None, w_norm[i1], joined_ref).ratio() >= 0.72:
                    s0, e0 = merged_words[i1]["start"], merged_words[i1]["end"]
                    l1 = max(1, len(r_norm[j1]))
                    l2 = max(1, len(r_norm[j1 + 1]))
                    mid = round(s0 + (e0 - s0) * (l1 / (l1 + l2)), 3)
                    out.append({"word": raw_ref[j1], "start": s0, "end": mid})
                    out.append({"word": raw_ref[j1 + 1], "start": mid, "end": e0})
                    continue
            # 2+:1 merge (e.g. ["16", "000"] or ["earth", "s"] -> ["16,000"])
            if (i2 - i1) >= 2 and (j2 - j1) == 1:
                out.append(
                    {
                        "word": raw_ref[j1],
                        "start": merged_words[i1]["start"],
                        "end": merged_words[i2 - 1]["end"],
                    }
                )
                continue
            if (i2 - i1) == 3 and (j2 - j1) == 2 and (w_norm[i1] + w_norm[i1 + 1] == r_norm[j1]):
                out.append(
                    {
                        "word": raw_ref[j1],
                        "start": merged_words[i1]["start"],
                        "end": merged_words[i1 + 1]["end"],
                    }
                )
                out.append(
                    {
                        "word": raw_ref[j1 + 1],
                        "start": merged_words[i1 + 2]["start"],
                        "end": merged_words[i1 + 2]["end"],
                    }
                )
                continue
            if (i2 - i1) == (j2 - j1):
                for wi, rj in zip(range(i1, i2), range(j1, j2)):
                    item = dict(merged_words[wi])
                    if (
                        (not any(c.isdigit() for c in merged_words[wi]["word"]) and not any(c.isdigit() for c in raw_ref[rj]))
                        or w_norm[wi] == r_norm[rj]
                    ):
                        item["word"] = raw_ref[rj]
                    out.append(item)
                continue
            # General M:N replacement (e.g. 2:3 Whisper mishearing ["present","English"] -> ["press","an","inward"]):
            # interpolate exact script words proportionally across the Whisper time span.
            span_s = float(merged_words[i1]["start"])
            raw_span_e = max(span_s + 0.08 * (j2 - j1), float(merged_words[i2 - 1]["end"]))
            span_e = min(raw_span_e, float(merged_words[i2]["start"])) if i2 < len(merged_words) else raw_span_e
            span_e = max(span_s, span_e)
            weights = [max(1, len(re.sub(r"[^a-zA-Z0-9]", "", raw_ref[rj]))) for rj in range(j1, j2)]
            total_w = max(1, sum(weights))
            cur_t = span_s
            for rj, w_len in zip(range(j1, j2), weights):
                seg_dur = (span_e - span_s) * (w_len / total_w)
                nxt_t = span_e if rj == (j2 - 1) else round(cur_t + seg_dur, 3)
                end_t = round(min(span_e, max(cur_t, nxt_t)) if rj < (j2 - 1) else span_e, 3)
                out.append({"word": raw_ref[rj], "start": round(cur_t, 3), "end": end_t})
                cur_t = end_t
        elif tag == "delete":
            for wi in range(i1, i2):
                out.append(dict(merged_words[wi]))
        # ignore pure script 'insert' with no audio span
    for idx_o, item in enumerate(out):
        item["start"] = float(item["start"])
        item["end"] = max(item["start"], float(item["end"]))
        if idx_o > 0:
            item["start"] = max(item["start"], out[idx_o - 1]["start"])
            out[idx_o - 1]["end"] = min(out[idx_o - 1]["end"], item["start"])
            item["end"] = max(item["start"], item["end"])
    return out
