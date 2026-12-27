#!/bin/bash
cd "$(dirname "$0")/dl"
curl -sS -L -o nv_games.csv "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv" --max-time 120
for y in $(seq 2015 2026); do curl -sS -L -o stats_team_week_$y.csv "https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_$y.csv" --max-time 120; done
echo "games+stats done"
