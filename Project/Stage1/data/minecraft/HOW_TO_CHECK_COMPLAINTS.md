# Ticking the vague complaints

`tools/collect_feedback.py` writes `feedback_complaints_to_check.csv`: posts from
feedback.minecraft.net that use words like "crash", "broken", "not working" or "lag".
New posts are sorted vaguest first: posts with no signs of a real bug report (no version
number, no steps, no "when I...") and shortest come first; detailed ones are at the bottom.

**Need more to check?** Run `python tools/collect_feedback.py` again (it now takes up to 300
posts per topic; `--per-topic 500` for even more). Rows you already have keep their place and
their ticks; the new ones are added below them with `new` in the `new` column.

Put **yes** in the `keep` column for **62 or more** posts (a few extra is fine; the build
script takes what it needs). Leave everything else empty. Save as **CSV UTF-8** if you use Excel.

## When to put yes

The post says something in the game **is broken**, but gives **no details** to find it:
no place, no steps, no version, no what-exactly. These become *missing_info*.

- "The game keeps crashing since the update, fix it"
- "Villagers are bugged"
- "So much lag now"

## When to leave it empty

- **A suggestion** that uses those words: "fix combat by adding a cooldown bar",
  "make lag machines impossible". Nothing is broken.
- **An opinion** about a design choice: "the new textures are broken looking". It is a taste, not a fault.
- **A real bug report with details**: where it happens, what you did, what went wrong
  ("in 1.21.4, hoppers under a composter stop pulling items"). That is a *valid_bug*,
  and those come from Mojira.
- **Not about Java Edition** (a Bedrock-only or console problem), or not in English.

When unsure, leave it empty: a wrong label hurts more than one example fewer.

Your ticks are kept if you run `collect_feedback.py` again. Then run
`python tools/build_minecraft_dataset.py`.
