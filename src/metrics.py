"""Metrics on the parsed chat (run src/parse.py first).

Usage:
    python src/metrics.py            # every parsed chat -> output/<chat-name>/report.md
    python src/metrics.py viagem     # only chats whose folder name contains "viagem"
    python src/metrics.py --anon     # replaces names with "Member 01", "Member 02"...

Every function takes the messages DataFrame from load() and returns a table,
so you can also import this module from a notebook:
    import metrics as M; df = M.load(M.chat_dirs()[0])
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"

CONVERSATION_GAP = pd.Timedelta(hours=2)   # silence that ends a conversation
REPLY_WINDOW = pd.Timedelta(minutes=5)     # a turn this soon after another counts as a reply
MIN_MESSAGES = 50                          # people below this are left out of rate-based awards

LAUGH_RE = re.compile(r"\b(?:k{3,}\w*|(?:ha){2,}h?|(?:he){2,}h?|(?:hi){2,}|(?:rs)+|lol|lmao|rofl)\b", re.I)
WORD_RE = re.compile(r"[a-záàâãéêíóôõúüç]+(?:'[a-z]+)?", re.I)
URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@\S+")
SKIN_TONE_RE = re.compile("[\U0001F3FB-\U0001F3FF]")

STOPWORDS = set("""
a à ao aos as às até com como da das de dela dele deles do dos e é ela elas ele eles em entre era eram
essa essas esse esses esta está estão estas este estes eu foi for foram há isso isto já lá lhe mais mas me
mesmo meu minha muito na não nas nem no nos nós num numa o os ou para pela pelas pelo pelos por porque pra
pro qual quando que quem se sem ser seu sua são só também te tem tá tô tu um uma umas uns vai vc vcs você
vocês vou ter ta to q pq tb tbm né ne ai aí sim mas então ja ja bem tão estou estava ser sou fazer faz
tudo nada aqui ali agora hoje ainda acho assim gente coisa dia dias vez ser sobre depois antes nossa nosso
the and for are but not you all any can had her was one our out has him his how its may new now old see two
who did get got let say she too use that with have this will your from they been were what when there their
would about which them then than into just like some could other only also very much more most such over
yes yeah its it's i'm don't dont im is it in on of to at by as an or be my me we he so if do no up go am us
nao tava tenho sei pode mim fui tinha onde todo toda todos vamos vem dá deu fica ficar estar quer tem vai ver
era foi fosse seria isso tudo pois cada outro outra tinha temos estamos vão sei sabe gente
""".split())


# ----------------------------------------------------------------------------- loading

def chat_dirs(filters: list[str] | None = None) -> list[Path]:
    """Parsed chats (data/<chat-name>/), optionally only those whose name contains a filter."""
    dirs = sorted(p.parent for p in DATA.glob("*/messages.csv"))
    if not dirs:
        sys.exit("No parsed chats in data/: run  python src/parse.py  first")
    if filters:
        dirs = [d for d in dirs if any(f.lower() in d.name for f in filters)]
        if not dirs:
            sys.exit(f"No parsed chat matches {filters}")
    return dirs


def cli_args() -> tuple[list[Path], bool]:
    args = sys.argv[1:]
    return chat_dirs([a for a in args if not a.startswith("--")]), "--anon" in args


def load(chat: Path, anonymize: bool = False) -> pd.DataFrame:
    path = chat / "messages.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=False,
                     dtype={"text": str, "emojis": str, "mentions": str, "sender": str})
    df["name"] = df["sender"]
    names_path = DATA / "names.csv"
    if names_path.exists():
        names = pd.read_csv(names_path, dtype=str, keep_default_na=False)
        mapping = {s: n.strip() for s, n in zip(names["sender"], names["display_name"]) if n.strip()}
        df["name"] = df["sender"].map(mapping).fillna(df["sender"])
    if anonymize:
        ranked = df["name"].value_counts().index
        alias = {n: f"Member {i:02d}" for i, n in enumerate(ranked, 1)}
        df["name"] = df["name"].map(alias)
    df["date"] = df["timestamp"].dt.normalize()
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.dayofweek  # 0 = Monday
    df["is_text"] = df["kind"] == "text"
    df["n_laughs"] = df["text"].where(df["is_text"], "").str.count(LAUGH_RE)
    df["is_question"] = df["is_text"] & df["text"].str.contains(r"\?", regex=True)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    title_file = chat / "title.txt"
    df.attrs["title"] = title_file.read_text(encoding="utf-8").strip() if title_file.exists() else chat.name
    df.attrs["output"] = OUTPUT / chat.name
    return df


# ----------------------------------------------------------------------------- overall

def daily_counts(df: pd.DataFrame) -> pd.Series:
    """Messages per calendar day, including days with zero messages."""
    days = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    return df.groupby("date").size().reindex(days, fill_value=0)


def overview(df: pd.DataFrame) -> dict:
    daily = daily_counts(df)
    per_person = df["name"].value_counts()
    top_decile = max(1, round(len(per_person) * 0.10))
    hourly = df.groupby("hour").size()
    weekday = df.groupby("weekday").size()
    return {
        "first_day": daily.index.min(),
        "last_day": daily.index.max(),
        "days": len(daily),
        "active_days": int((daily > 0).sum()),
        "messages": len(df),
        "senders": df["name"].nunique(),
        "avg_per_day": daily.mean(),
        "median_per_day": daily.median(),
        "busiest_day": daily.idxmax(),
        "busiest_day_count": int(daily.max()),
        "busiest_hour": int(hourly.idxmax()),
        "busiest_weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                            "Saturday", "Sunday"][int(weekday.idxmax())],
        "top10pct_people": top_decile,
        "top10pct_share": per_person.iloc[:top_decile].sum() / len(df),
        "top_sender_share": per_person.iloc[0] / len(df),
        "media": int((df["kind"] == "media").sum()),
        "deleted": int((df["kind"] == "deleted").sum()),
        "edited": int(df["is_edited"].sum()),
        "emojis": int(df["n_emojis"].sum()),
        "links": int(df["n_links"].sum()),
        "laughs": int(df["n_laughs"].sum()),
        "questions": int(df["is_question"].sum()),
        "words": int(df["n_words"].sum()),
        "conversations": int(conversations(df)["conversation"].nunique()),
    }


def hour_weekday_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """7 x 24 table (rows Monday..Sunday) of message counts."""
    return (df.groupby(["weekday", "hour"]).size().unstack(fill_value=0)
              .reindex(index=range(7), columns=range(24), fill_value=0))


# ----------------------------------------------------------------------------- per person

def per_person(df: pd.DataFrame) -> pd.DataFrame:
    text = df[df["is_text"]]
    g = df.groupby("name")
    out = pd.DataFrame({
        "messages": g.size(),
        "text_messages": text.groupby("name").size(),
        "media": df[df["kind"] == "media"].groupby("name").size(),
        "deleted": df[df["kind"] == "deleted"].groupby("name").size(),
        "edited": g["is_edited"].sum(),
        "words": g["n_words"].sum(),
        "avg_chars": text.groupby("name")["n_chars"].mean(),
        "emojis": g["n_emojis"].sum(),
        "links": g["n_links"].sum(),
        "laughs": g["n_laughs"].sum(),
        "questions": g["is_question"].sum(),
        "night_share": g["hour"].apply(lambda h: (h < 5).mean()),
        "morning_share": g["hour"].apply(lambda h: ((h >= 5) & (h < 8)).mean()),
        "active_days": g["date"].nunique(),
        "first_message": g["timestamp"].min(),
        "last_message": g["timestamp"].max(),
    }).fillna(0)
    for col in ("text_messages", "media", "deleted", "edited", "words", "emojis", "links", "laughs", "questions"):
        out[col] = out[col].astype(int)
    out["share"] = out["messages"] / out["messages"].sum()
    out["emojis_per_msg"] = out["emojis"] / out["text_messages"].clip(lower=1)
    out["laughs_per_msg"] = out["laughs"] / out["text_messages"].clip(lower=1)
    out["questions_per_msg"] = out["questions"] / out["text_messages"].clip(lower=1)

    conv = conversations(df)
    firsts = conv.groupby("conversation").head(1)
    lasts = conv.groupby("conversation").tail(1)
    out["conversations_started"] = firsts["name"].value_counts().reindex(out.index, fill_value=0)
    out["conversations_ended"] = lasts["name"].value_counts().reindex(out.index, fill_value=0)

    t = turns(df)
    out["longest_burst"] = t.groupby("name")["messages"].max().reindex(out.index, fill_value=0)
    replies = t[t["is_reply"]]
    out["median_reply_min"] = replies.groupby("name")["reply_min"].median().reindex(out.index)
    out["replies"] = replies.groupby("name").size().reindex(out.index, fill_value=0)
    out["replies_received"] = replies.groupby("prev_name").size().reindex(out.index, fill_value=0)
    out["mentions_made"] = df[df["mentions"] != ""].groupby("name")["mentions"].apply(
        lambda s: s.str.split("|").str.len().sum()).reindex(out.index, fill_value=0)
    return out.sort_values("messages", ascending=False)


# ----------------------------------------------------------------------------- conversation flow

def conversations(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a 'conversation' id: a new one starts after CONVERSATION_GAP of silence."""
    gap = df["timestamp"].diff()
    return df.assign(conversation=(gap.isna() | (gap > CONVERSATION_GAP)).cumsum())


def turns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapses consecutive messages by the same person into one turn."""
    new_turn = df["name"] != df["name"].shift()
    turn_id = new_turn.cumsum()
    t = df.groupby(turn_id).agg(name=("name", "first"), start=("timestamp", "first"),
                                end=("timestamp", "last"), messages=("timestamp", "size"))
    t["prev_name"] = t["name"].shift()
    t["reply_min"] = (t["start"] - t["end"].shift()).dt.total_seconds() / 60
    t["is_reply"] = t["prev_name"].notna() & (t["reply_min"] <= REPLY_WINDOW.total_seconds() / 60)
    return t.reset_index(drop=True)


def reply_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Who answers whom: counts of (replier -> person replied to) within REPLY_WINDOW."""
    t = turns(df)
    r = t[t["is_reply"]]
    return (r.groupby(["name", "prev_name"]).size().rename("replies").reset_index()
              .rename(columns={"name": "from", "prev_name": "to"})
              .sort_values("replies", ascending=False))


# ----------------------------------------------------------------------------- content

def top_emojis(df: pd.DataFrame, n: int = 15) -> pd.Series:
    import emoji
    c = Counter()
    for s in df.loc[df["n_emojis"] > 0, "emojis"]:
        c.update(SKIN_TONE_RE.sub("", e["emoji"]) for e in emoji.emoji_list(s))
    return pd.Series(dict(c.most_common(n)), name="count")


def top_words(df: pd.DataFrame, n: int = 25, min_len: int = 3) -> pd.Series:
    c = Counter()
    for s in df.loc[df["is_text"], "text"]:
        s = MENTION_RE.sub(" ", URL_RE.sub(" ", s))
        for w in WORD_RE.findall(s.lower()):
            if len(w) >= min_len and w not in STOPWORDS and not LAUGH_RE.fullmatch(w):
                c[w] += 1
    return pd.Series(dict(c.most_common(n)), name="count")


def most_mentioned(df: pd.DataFrame, n: int = 10) -> pd.Series:
    """By the name as written in the @mention (WhatsApp uses each phone's contact name)."""
    m = df.loc[df["mentions"] != "", "mentions"].str.split("|").explode()
    return m.value_counts().head(n)


# ----------------------------------------------------------------------------- awards

def awards(df: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """(award, winner, value, what it means)."""
    p = per_person(df)
    regular = p[p["messages"] >= MIN_MESSAGES]
    result = []

    def add(title, table, col, fmt, desc, lowest=False):
        col_data = table[col].dropna()
        if col_data.empty:
            return
        who = col_data.idxmin() if lowest else col_data.idxmax()
        result.append((title, who, fmt(col_data[who]), desc))

    add("Chatterbox", p, "messages", lambda v: f"{v:,.0f} messages", "Most messages sent")
    add("Novelist", regular, "avg_chars", lambda v: f"{v:.0f} chars/message", "Longest messages on average")
    add("Meme Lord", p, "media", lambda v: f"{v:,.0f} media", "Most photos, videos, stickers and audios")
    add("Night Owl", regular, "night_share", lambda v: f"{v:.0%} after midnight", "Biggest share of messages 00:00-05:00")
    add("Early Bird", regular, "morning_share", lambda v: f"{v:.0%} before 8am", "Biggest share of messages 05:00-08:00")
    add("Emoji Royalty", regular, "emojis_per_msg", lambda v: f"{v:.2f} emojis/message", "Most emojis per message")
    add("Laugh Track", regular, "laughs_per_msg", lambda v: f"{v:.2f} laughs/message", "kkkk, haha, rs per message")
    add("Chat Reviver", p, "conversations_started", lambda v: f"{v:,.0f} restarts",
        f"First to speak after {CONVERSATION_GAP.total_seconds() / 3600:.0f}h+ of silence")
    add("Last Word", p, "conversations_ended", lambda v: f"{v:,.0f} endings", "Last message before the silence")
    add("Machine Gun", p, "longest_burst", lambda v: f"{v:,.0f} in a row", "Most messages in a row with no one else")
    add("Curious Mind", regular, "questions_per_msg", lambda v: f"{v:.0%} questions", "Highest share of messages with a ?")
    add("Magnet", p, "replies_received", lambda v: f"{v:,.0f} replies", "Most often answered within 5 minutes")
    add("Link Dealer", p, "links", lambda v: f"{v:,.0f} links", "Most links shared")
    add("Second Thoughts", p, "edited", lambda v: f"{v:,.0f} edits", "Most edited messages")
    return result


# ----------------------------------------------------------------------------- report

def report(df: pd.DataFrame, anonymized: bool = False) -> str:
    o = overview(df)
    p = per_person(df)
    lines = [
        f"# {df.attrs.get('title', 'Group chat')}", "",
        f"**{o['first_day']:%d %b %Y} – {o['last_day']:%d %b %Y}** ({o['days']} days, {o['active_days']} with messages)", "",
        "## Overview", "",
        f"- {o['messages']:,} messages from {o['senders']} people, in {o['conversations']:,} conversations",
        f"- {o['avg_per_day']:.0f} messages per day on average (median {o['median_per_day']:.0f})",
        f"- Busiest day: {o['busiest_day']:%a %d %b} with {o['busiest_day_count']:,} messages",
        f"- Busiest hour: {o['busiest_hour']:02d}:00; busiest weekday: {o['busiest_weekday']}",
        f"- The top {o['top10pct_people']} people (10%) sent {o['top10pct_share']:.0%} of all messages",
        f"- {o['media']:,} media, {o['links']:,} links, {o['emojis']:,} emojis, {o['laughs']:,} laughs, "
        f"{o['questions']:,} questions",
        f"- {o['edited']:,} messages edited, {o['deleted']:,} deleted", "",
        "## Top 15 senders", "",
        "| # | Name | Messages | Share | Avg chars | Media |", "|---|---|---:|---:|---:|---:|",
    ]
    for i, (name, r) in enumerate(p.head(15).iterrows(), 1):
        lines.append(f"| {i} | {name} | {r['messages']:,} | {r['share']:.1%} | {r['avg_chars']:.0f} | {r['media']:,} |")
    lines += ["", f"## Awards (rates only count people with {MIN_MESSAGES}+ messages)", "",
              "| Award | Winner | | |", "|---|---|---|---|"]
    lines += [f"| {a} | {w} | {v} | {d} |" for a, w, v, d in awards(df)]
    lines += ["", "## Who replies to whom (top 10)", "", "| Replier | Replied to | Times |", "|---|---|---:|"]
    lines += [f"| {r['from']} | {r['to']} | {r['replies']} |" for _, r in reply_pairs(df).head(10).iterrows()]
    lines += ["", "## Top emojis", "", " ".join(f"{e} {c}" for e, c in top_emojis(df).items())]
    lines += ["", "## Top words", "", ", ".join(f"{w} ({c})" for w, c in top_words(df).items())]
    mm = most_mentioned(df)
    if len(mm) and not anonymized:  # mentions carry real names, so skip them when anonymizing
        lines += ["", "## Most @mentioned", "", ", ".join(f"{n} ({c})" for n, c in mm.items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    chats, anon = cli_args()
    for chat in chats:
        df = load(chat, anonymize=anon)
        out = df.attrs["output"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report(df, anonymized=anon), encoding="utf-8")
        per_person(df).to_csv(out / "per_person.csv", encoding="utf-8-sig")
        o = overview(df)
        print(f"{df.attrs['title']}: {o['messages']:,} messages, {o['senders']} people, "
              f"{o['first_day']:%d %b %Y} – {o['last_day']:%d %b %Y}")
        print(f"  -> {out.relative_to(ROOT)}/report.md, per_person.csv")


if __name__ == "__main__":
    main()
