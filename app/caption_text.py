"""Caption text clean-up shared by the caption steps: prefixes, read text, cuts."""

import re

from app.naming import strip_read_text, terms


def number_vi(count):
    return "một" if count == 1 else str(count)


def joined(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " và " + items[-1]


def drop_clauses(caption, bad):
    """`caption` without the comma clauses for which `bad(clause)` holds; (text, cut).

    "Người đàn ông áo nâu cúi vào máy, tay cầm cưa tay." keeps its subject and loses
    only ", tay cầm cưa tay". A sentence whose first clause is bad goes whole: the rest
    would have no subject. The 2B model's rewrite tends to copy the draft unchanged,
    so this cut is what removes an unsupported action.
    """
    kept, cut = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", caption.strip()):
        if not bad(sentence):
            kept.append(sentence)
            continue
        end = sentence[-1] if sentence[-1:] in ".!?" else "."
        clauses = [c.strip() for c in sentence.rstrip(".!?").split(",")]
        if bad(clauses[0]):
            cut.append(sentence)
            continue
        good = [c for c in clauses if not bad(c)]
        cut += [c for c in clauses if bad(c)]
        kept.append(", ".join(good) + end)
    return " ".join(kept).strip(), cut


def drop_sentences(caption, phrases):
    """`caption` without the sentences naming any of `phrases`; (text, dropped)."""
    sentences = re.split(r"(?<=[.!?])\s+", caption.strip())
    kept, dropped = [], []
    for sentence in sentences:
        found = {p for p, _, _ in terms(sentence)}
        (dropped if found & set(phrases) else kept).append(sentence)
    return " ".join(kept).strip(), dropped


CAPTION_PREFIX = re.compile(r"^(?:(?:ảnh|hình)\s*\d+|toàn cảnh)\s*[:.\-–]\s*", re.I)


def strip_caption_prefix(caption, repairs):
    """Drop a leading "Ảnh 1:" / "Toàn cảnh:" the model copies from the prompt."""
    cleaned = CAPTION_PREFIX.sub("", caption, count=1)
    if cleaned != caption:
        repairs.append("stripped_caption_prefix")
        cleaned = cleaned[:1].upper() + cleaned[1:]
    return cleaned


def clean_caption(text):
    repairs = []
    caption = strip_caption_prefix(" ".join((text or "").split()), repairs)
    caption = re.sub(r"\bR\d+\b", "", caption)  # an ID the model may still echo
    caption, removed = strip_read_text(caption)
    return " ".join(caption.split()), removed
