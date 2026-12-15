# WhatsApp group chat analysis

Turns a WhatsApp group export into metrics, charts and a one-page "Wrapped" poster.

## Get the export

In WhatsApp, open the group, then **Export chat** → **Without media**
(Android: ⋮ → More → Export chat; iPhone: tap the group name → Export Chat).
Put the `.zip` you get in this folder or in `data/raw/`. Several exports can sit side by side.

## Run

```powershell
python -m pip install --user pandas matplotlib emoji networkx
python src/parse.py      # every export (.zip in this folder or data/raw/) -> data/<chat-name>/
python src/metrics.py    # -> output/<chat-name>/report.md, per_person.csv
python src/plots.py      # -> output/<chat-name>/poster.png and single charts
```

Each chat gets its own folder, named after the group. To run only one chat, pass part of its
folder name, for example `python src/plots.py viagem`.

Add `--anon` to `metrics.py` or `plots.py` to show "Member 01", "Member 02"… instead of names.
That only changes the labels: the word list can still contain names people typed in messages.

## Name the senders

Most senders appear as phone numbers (people not saved in your contacts). After the first
`parse.py` run, open `data/names.csv` (shared by all chats), fill the `display_name` column for anyone you want,
then rerun `metrics.py` and `plots.py`. Use Notepad or VS Code, not Excel: Excel turns `+55 …` into a formula.

## Files

| File | What it does |
|---|---|
| `src/parse.py` | Reads the export (zip or txt), joins multi-line messages, separates system events, tags media / deleted / edited messages, extracts emojis, links and @mentions |
| `src/metrics.py` | Overview, per-person table, conversations, reply pairs, top emojis and words, awards. Import it from a notebook: `import metrics as M; df = M.load(M.chat_dirs()[0])` |
| `src/plots.py` | Timeline (per day, week or month depending on the chat's length), weekday × hour heatmap, top senders, emojis, reply network, poster |

Settings at the top of `metrics.py`: `CONVERSATION_GAP` (2 h of silence starts a new
conversation), `REPLY_WINDOW` (5 min counts as a reply), `MIN_MESSAGES` (50, minimum for
per-message awards).

## Notes

- Timestamps in the export are to the minute, so reply times are approximate.
- The export only covers messages since you joined the group.
- `data/`, `output/` and the export are git-ignored: they hold the chat, names and phone numbers.
