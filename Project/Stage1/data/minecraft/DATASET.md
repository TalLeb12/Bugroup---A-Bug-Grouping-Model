# Stage 1 Minecraft dataset

1000 reports about Minecraft: Java Edition, split 700 / 150 / 150 (train / validation / test), stratified by label and source.

| Label | Source | Where it comes from |
|---|---|---|
| valid_bug | mojira_fixed | Mojira tickets resolved **Fixed** (Mojang reproduced and fixed them) |
| spam | feedback_suggestion | Posts on feedback.minecraft.net (Mojang's feature-suggestion site): suggestions and opinions, never bug reports |
| missing_info | mojira_incomplete | Mojira tickets resolved **Incomplete** (not completely described) |
| missing_info | feedback_complaint | feedback.minecraft.net posts that say something is broken, with no details (checked by hand) |
| missing_info | mojira_title_only | Title only of a Mojira Fixed ticket (a real bug, details taken away); never a ticket also used as valid_bug |

## Counts

```
split                             test  train  validation   All
label        source                                            
missing_info feedback_complaint      2      7           2    11
             mojira_incomplete      28    132          28   188
             mojira_title_only       8     35           8    51
spam         feedback_suggestion    37    176          37   250
valid_bug    mojira_fixed           75    350          75   500
All                                150    700         150  1000
```

## Median length (characters)

```
label
missing_info    108.5
spam            322.5
valid_bug       692.5
```

Text = ticket title + description (code blocks, links and markup removed, cut at 1000 characters), or the feedback post's title + text.

## Things to keep in mind

- The Mojira labels are Mojang's resolutions, not ours. A few will look wrong (an Incomplete ticket can describe its bug well enough).
- Spam is only feedback.minecraft.net posts; Mojira Invalid / Works As Intended tickets are not used, because they are written as bug reports.
- feedback_complaint (ticked by hand) and mojira_title_only (details removed by us) are our labels; every other label is Mojang's.
- Title-only bugs are short by construction. Check that the model does not just learn 'short = missing_info': compare its errors on mojira_title_only and mojira_incomplete.
- Mojira tickets often follow a template (Steps to Reproduce, Expected, Observed). Check that the model does not just learn the template or the text length: compare errors by source.
