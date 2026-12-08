#!/usr/bin/env bash
# Rebuild every result in the report from scratch. Collection steps are resumable:
# if a public API throttles, run the same command again and it continues.
set -euo pipefail

sentibot eval goemotions                      # emotion model vs VADER on GoEmotions

sentibot election races                       # race table (provisional results)
sentibot election collect --what news         # GDELT headlines, five outlets
sentibot election collect --what posted       # headlines posted to r/politics
sentibot election collect --what reddit       # comments under those posts
sentibot election run
sentibot framing run
sentibot annotate sample --n 100              # then both annotators fill the sheet
# sentibot annotate score

sentibot market collect --since 2026-09-01 --until 2026-12-05
sentibot market run

sentibot read "mamdani" --stance --limit 200  # case studies
sentibot read "AI" --stance --limit 200
