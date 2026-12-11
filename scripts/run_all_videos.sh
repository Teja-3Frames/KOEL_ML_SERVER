#!/usr/bin/env bash
# Every video in a folder: detector (skipped if detections exist) -> full chain -> annotated video.
#
#   scripts/run_all_videos.sh [VIDEO_DIR] [WEIGHTS] [PROCEDURE]
#   NO_RENDER=1 scripts/run_all_videos.sh ...      # skip the annotated videos (faster)
#   REDETECT=1  scripts/run_all_videos.sh ...      # run the detector again even if detections exist
#
# Outputs per video in outputs/video/<weights name>/:
#   <name>.dets.jsonl  <name>.events.jsonl  <name>.report.json  <name>.log  <name>_annotated.mp4
# and a summary table at the end (also saved as summary.txt).
set -euo pipefail
cd "$(dirname "$0")/.."

VIDEO_DIR=${1:-${KOEL_VIDEO_DIR:-../Video}}
WEIGHTS=${2:-models/koel_v3.pt}
PROCEDURE=${3:-configs/procedures/msl_board_v2.yaml}
# Python with ultralytics (detector) and Python for the rest. On a machine with one environment
# that has everything, both are just `python`. Override with DET_PY=... PY=...
if [[ -z ${DET_PY:-} ]]; then
  DET_PY=python; [[ -x $HOME/miniconda3/envs/objdet_env/bin/python ]] && DET_PY=$HOME/miniconda3/envs/objdet_env/bin/python
fi
if [[ -z ${PY:-} ]]; then
  PY=python; [[ -x .venv/bin/python ]] && PY=.venv/bin/python
fi
W=$(basename "$WEIGHTS"); W=${W%.pt}; OUT=outputs/video/${W//./_}   # koel_v3.pt -> koel_v3, koel_v3.engine -> koel_v3_engine
mkdir -p "$OUT"
SUMMARY=$OUT/summary.txt
: > "$SUMMARY"

shopt -s nullglob
for v in "$VIDEO_DIR"/*.mp4; do
  name=$(basename "$v" .mp4)
  dets=$OUT/$name.dets.jsonl
  echo "=== $name"
  if [[ ! -s $dets || ${REDETECT:-0} == 1 ]]; then
    "$DET_PY" scripts/detect_video.py "$v" --weights "$WEIGHTS" --out "$dets" 2>&1 | grep -v -i warning || true
  else
    echo "  detections exist, skipping detector"
  fi
  "$PY" scripts/replay_video.py "$dets" --procedure "$PROCEDURE" > "$OUT/$name.log" 2>&1 || true
  if [[ ${NO_RENDER:-0} != 1 ]]; then
    "$PY" scripts/render_video.py "$v" --dets "$dets" --procedure "$PROCEDURE" > /dev/null 2>&1 || echo "  render failed"
  fi
  lock=$(grep -m1 -E "board locked|orientation not OK" "$OUT/$name.log" || echo "board never locked")
  first=$(grep -m1 -E '"kind": "CONTROL"' "$OUT/$name.log" | sed -E 's/^ *([0-9.]+) .*"to": "([A-Z_]+)".*/\2 at \1 s/' || true)
  issues=$(grep -c ISSUE_OPENED "$OUT/$name.log" || true)
  final=$(grep -m1 "^final" "$OUT/$name.log" | cut -c8-110 || true)
  printf "%-42s | %s | first change: %s | issues: %s | %s\n" "$name" "$lock" "${first:-none}" "$issues" "$final" | tee -a "$SUMMARY"
done
echo; echo "summary: $SUMMARY"; cat "$SUMMARY"
