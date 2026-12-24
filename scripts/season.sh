#!/usr/bin/env bash
# Point the README at the right scene: scripts/season.sh <month 1-12 | season name>
set -euo pipefail
case "${1:-}" in
  12|1|2|winter)     season=winter ;;
  3|4|5|summer)      season=summer ;;
  6|7|8|9|monsoon)   season=monsoon ;;
  10|11|autumn)      season=autumn ;;
  *) echo "usage: $0 <month 1-12 | winter | summer | monsoon | autumn>" >&2; exit 1 ;;
esac
sed -i.bak -E "/assets\/[a-z]+\.gif/ s/winter|summer|monsoon|autumn/$season/g" README.md
rm README.md.bak
grep -q "assets/$season.gif" README.md
echo "$season"
