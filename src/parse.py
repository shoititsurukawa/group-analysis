"""Parse a WhatsApp group-chat export into tidy CSV tables.

Usage:
    python src/parse.py                 # every .zip in the project folder or data/raw/
    python src/parse.py path/to/export.zip
    python src/parse.py path/to/chat.txt

Writes, for each chat, into data/<chat-name>/:
    messages.csv  one row per message (multi-line messages are joined)
    events.csv    system lines: joins, adds, leaves, number changes...
    title.txt     the chat's name
and data/names.csv, shared by all chats: fill "display_name" to rename senders.
"""
from __future__ import annotations

import re
import sys
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path

import emoji
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# "8/29/26, 22:24 - ..." (also accepts 4-digit years and 12-hour clocks: "1:05 PM", "1:05 p. m.")
LINE_RE = re.compile(
    r"^(\d{1,2})/(\d{1,2})/(\d{2,4}),? (\d{1,2}):(\d{2})(?::\d{2})?"
    r"(?:\s?([AaPp])\.?\s?[Mm]\.?)? - (.*)$"
)
# "Sender: text". Senders never contain a colon or a quote; system lines that do
# (e.g. a group renamed to 'a: b') are caught by the quote check.
SENDER_RE = re.compile(r"^([^:\"]{1,80}): ?(.*)$", re.S)

INVISIBLE_RE = re.compile("[‎‏‪-‮﻿]")
MENTION_RE = re.compile("@⁨(.*?)⁩")
URL_RE = re.compile(r"https?://\S+")
EDITED_TAG = "<This message was edited>"
MEDIA_RE = re.compile(r"^<[^<>]*omitted>$")
DELETED = {"This message was deleted", "You deleted this message"}

EVENT_PATTERNS = [
    ("joined", re.compile(r"joined using (?:this group's invite link|a group link)")),
    ("added", re.compile(r" added |was added|were added")),
    ("left", re.compile(r" left\.?$")),
    ("removed", re.compile(r" removed ")),
    ("number_change", re.compile(r"changed (?:their|your) phone number|changed to \+")),
    ("group_settings", re.compile(r"changed (?:the group|this group)|created group|changed the subject")),
]


def find_exports(args: list[str]) -> list[Path]:
    if args:
        return [Path(a) for a in args]
    hits = sorted(ROOT.glob("*.zip")) + sorted((DATA / "raw").glob("*.zip")) + sorted((DATA / "raw").glob("*.txt"))
    if not hits:
        sys.exit("No export found: put the WhatsApp .zip in the project folder or data/raw/")
    return hits


def chat_title(path: Path) -> str:
    """'WhatsApp Chat with My Group.zip' -> 'My Group'."""
    return re.sub(r"\s+", " ", re.sub(r"^WhatsApp Chat with ", "", path.stem)).strip()


def slugify(title: str) -> str:
    """Folder name for a chat: 'Viagem à Praia (2024 🏖️)' -> 'viagem-a-praia-2024'."""
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
    return slug or "chat"


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            txt = [n for n in z.namelist() if n.lower().endswith(".txt")]
            if not txt:
                sys.exit(f"No .txt chat inside {path.name}")
            raw = z.read(txt[0])
    else:
        raw = path.read_bytes()
    return raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


def detect_day_first(lines: list[str]) -> bool:
    """WhatsApp writes dates in the phone's locale: M/D/Y or D/M/Y. Decide from the data."""
    first_gt_12 = second_gt_12 = 0
    for line in lines:
        m = LINE_RE.match(line)
        if m:
            first_gt_12 += int(m.group(1)) > 12
            second_gt_12 += int(m.group(2)) > 12
    return first_gt_12 > second_gt_12


def to_datetime(m: re.Match, day_first: bool) -> datetime:
    a, b, y, hh, mm, ampm = (m.group(i) for i in range(1, 7))
    month, day = (int(b), int(a)) if day_first else (int(a), int(b))
    year = int(y) + (2000 if len(y) == 2 else 0)
    hour = int(hh)
    if ampm:
        hour = hour % 12 + (12 if ampm.lower() == "p" else 0)
    return datetime(year, month, day, hour, int(mm))


def classify_event(text: str) -> str:
    for name, pattern in EVENT_PATTERNS:
        if pattern.search(text):
            return name
    return "other"


def split_records(text: str) -> tuple[list[tuple[datetime, str]], bool]:
    lines = text.split("\n")
    day_first = detect_day_first(lines)
    records: list[list] = []
    for line in lines:
        m = LINE_RE.match(line)
        if m:
            records.append([to_datetime(m, day_first), m.group(7)])
        elif records:  # continuation of a multi-line message
            records[-1][1] += "\n" + line
    return [(ts, body.rstrip("\n")) for ts, body in records], day_first


def build_tables(records) -> tuple[pd.DataFrame, pd.DataFrame]:
    messages, events = [], []
    for ts, body in records:
        m = SENDER_RE.match(body)
        if not m:
            clean = INVISIBLE_RE.sub("", body).strip()
            events.append({"timestamp": ts, "event": classify_event(clean), "text": clean})
            continue

        sender = INVISIBLE_RE.sub("", m.group(1)).strip()
        raw = m.group(2)
        mentions = [INVISIBLE_RE.sub("", x).strip().lstrip("~").strip() for x in MENTION_RE.findall(raw)]
        text = MENTION_RE.sub(lambda x: "@" + x.group(1).lstrip("~").strip(), raw)
        text = INVISIBLE_RE.sub("", text)

        is_edited = EDITED_TAG in text
        text = text.replace(EDITED_TAG, "").strip()

        if MEDIA_RE.match(text):
            kind = "media"
        elif text in DELETED:
            kind = "deleted"
        elif text.startswith("POLL:"):
            kind = "poll"
        elif not text:
            kind = "empty"
        elif text.endswith("(file attached)"):
            kind = "file"
        else:
            kind = "text"

        is_text = kind == "text"
        emojis = [e["emoji"] for e in emoji.emoji_list(text)] if is_text else []
        plain = URL_RE.sub("", text) if is_text else ""
        messages.append({
            "timestamp": ts,
            "sender": sender,
            "kind": kind,
            "text": text,
            "is_edited": is_edited,
            "n_chars": len(plain.strip()),
            "n_words": len(plain.split()),
            "n_emojis": len(emojis),
            "emojis": "".join(emojis),
            "n_links": len(URL_RE.findall(text)) if is_text else 0,
            "mentions": "|".join(mentions),
        })
    return pd.DataFrame(messages), pd.DataFrame(events)


def write_names_template() -> Path:
    """One row per sender across all parsed chats, so you can give phone numbers a readable name.
    Names you already filled in are kept; new senders are appended."""
    path = DATA / "names.csv"
    frames = [pd.read_csv(p, usecols=["sender"], dtype=str, keep_default_na=False)
              for p in DATA.glob("*/messages.csv")]
    counts = pd.concat(frames)["sender"].value_counts()
    if path.exists():
        names = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = [s for s in counts.index if s not in set(names["sender"])]
        names = pd.concat([names, pd.DataFrame({"sender": new, "display_name": ""})])
    else:
        names = pd.DataFrame({"sender": counts.index, "display_name": ""})
    names["messages"] = names["sender"].map(counts).fillna(0).astype(int)
    names.sort_values("messages", ascending=False, kind="stable").to_csv(path, index=False, encoding="utf-8-sig")
    return path


def parse_export(src: Path) -> None:
    records, day_first = split_records(read_text(src))
    messages, events = build_tables(records)
    if messages.empty:
        print(f"Skipped {src.name}: no messages recognised (is it a WhatsApp export?)")
        return
    title = chat_title(src)
    out = DATA / slugify(title)
    out.mkdir(parents=True, exist_ok=True)
    messages.to_csv(out / "messages.csv", index=False, encoding="utf-8-sig")
    events.to_csv(out / "events.csv", index=False, encoding="utf-8-sig")
    (out / "title.txt").write_text(title, encoding="utf-8")

    print(f"{src.name}  (dates as {'D/M/Y' if day_first else 'M/D/Y'})")
    print(f"  {len(messages):,} messages from {messages['sender'].nunique()} senders, "
          f"{messages['timestamp'].min():%Y-%m-%d} to {messages['timestamp'].max():%Y-%m-%d}")
    print(f"  {len(events):,} system events")
    print("  by kind: " + ", ".join(f"{k} {v:,}" for k, v in messages["kind"].value_counts().items()))
    print(f"  -> {out.relative_to(ROOT)}")


def main() -> None:
    for src in find_exports(sys.argv[1:]):
        parse_export(src)
    if any(DATA.glob("*/messages.csv")):
        names = write_names_template()
        print(f"Edit {names.relative_to(ROOT)} to name senders (shared by all chats)")


if __name__ == "__main__":
    main()
