# Archived project branches — 2026-12-01

The following inactive branches are preserved by annotated Git tags. Their
complete histories remain reachable, including commits not merged elsewhere.
Only the active branch names are retired. Main, zr and teammate branches are
unchanged. The two active Qiaomiao branches use the `QT/` prefix.

| Historical branch | Last update | Archive tag | Preserved commit |
| --- | --- | --- | --- |
| `codex/ego4d-milestone-results` | 2026-11-10 | `archive/QT/2026-12-01/ego4d-milestone-results` | `e19839e1a376` |
| `codex/localization-pilot-results` | 2026-11-09 | `archive/QT/2026-12-01/localization-pilot-results` | `a9ed8b828504` |
| `codex/ren-hints-box-refinement-20261120` | 2026-11-20 | `archive/QT/2026-12-01/ren-hints-box-refinement-20261120` | `2be55a29f1fb` |

## Inspect or restore

Fetch the archive tags, then create a new local branch at the chosen tag:

```bash
git fetch origin --tags
git switch -c QT/restored-localization-pilot archive/QT/2026-12-01/localization-pilot-results
# Optional: publish that restored branch under its new name.
git push -u origin QT/restored-localization-pilot
```

The [JSON manifest](branch_archive_20261201.json) records the exact commit IDs.
Archiving does not merge or discard these commits, change dataset access,
or delete any model/data files. Archives are historical evidence; use the
current experiment README for supported setup and current results.
