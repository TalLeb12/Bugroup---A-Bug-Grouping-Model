# End-to-end test set (Minecraft: Java Edition)

200 player reports; fingerprint `aca11513e4e5` (changes if the reports change).

| Label | Reports |
|---|---|
| valid_bug | 120 |
| spam | 40 |
| missing_info | 40 |

| Label | Source | Reports |
|---|---|---|
| missing_info | mojira_incomplete | 30 |
| missing_info | mojira_title_only | 10 |
| spam | feedback_suggestion | 40 |
| valid_bug | mojira_bug | 81 |
| valid_bug | mojira_duplicate | 39 |

## The right answers

| Stage | Answer | From |
|---|---|---|
| 1 Triage | label | Mojang's resolution (Fixed or confirmed / Incomplete), feedback.minecraft.net suggestions (spam), bug titles only (missing info) |
| 2 Merging | bug | a Mojira bug and its tickets resolved Duplicate |
| 3 Root causes | root_cause_pairs.csv | groups of bugs Mojang links as 'relates to' in one category |
| 4 Severity | truth_bugs.csv severity | Mojang Priority: Very Important = very_high, Important = high, Normal = medium, Low = low |
| 5 Urgency | truth_bugs.csv urgency_rank | Mojang Priority, then votes |

Bugs by number of reports in the test: {1: 56, 2: 17, 3: 2, 4: 6}.  
63 of 81 bugs have a Mojang Priority (only those count for Stages 4 and 5).  
15 root causes in the catalog; 59 connected pairs, 59 unrelated pairs (different category, no link).

## Keep in mind

- 'Relates to' groups stand in for root causes: Mojang linked them as connected, which usually but not always means one fault. Read root_causes_catalog.json and drop a cause that looks like a grab bag.
- Mojang Priority is set only on some confirmed bugs, so Stages 4 and 5 are scored on that part.
- Mojira tickets are written for a bug tracker; real in-game feedback is messier.
- Spam is only feedback.minecraft.net ideas and opinions (English, no bug words). Mojira Invalid / Works As Intended tickets are not used: they are written as bug reports. The 20 that were here were swapped on 2026-12-27, along with 3 feedback rows that read like bugs; the other 177 reports did not change.
