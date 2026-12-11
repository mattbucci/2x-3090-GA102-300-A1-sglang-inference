#!/usr/bin/env bash
# rollout_image_janitor.sh — delete-after-use for per-instance rollout images.
#
# The 2026-08-31 six-scaffold rollout Dockerfile adds ~5.6 GB of UNIQUE layers per
# instance (dcode conda env + node 22 tarball + npm prefixes + scaffold homes) on
# top of each instance's swebench eval base — layers are per-parent, so nothing is
# shared across instances. 300 instances ≈ 1.7 TB: cannot persist on /.
#
# Rule: an instance's rollout image is deletable once its prediction exists in the
# lane currently rolling (= most recently modified runs/*/predictions.jsonl) AND
# that prediction was written AFTER the image was created (the lane's
# logs/<iid>.log mtime vs the image's Created time). Without the second clause
# the rule is "delete every image whose instance is in the newest lane", and a
# finished 300/300 lane stays the newest until the next lane's first prediction
# lands — so the next lane's (or a smoke's) freshly built first image was
# deleted between `docker build` and `docker run` (qwen36 docker-serving smoke
# 2026-09-20: rc=125 "Unable to find image ... locally", empty prediction).
# Later lanes rebuild the image on demand — ensure_rollout_image() in
# docker_rollout.py already treats a missing tag as "build it" (this is the same
# path the post-scaffold-edit image nuke relies on). The image of the instance
# currently rolling is protected automatically: its container holds a reference,
# so `docker rmi` fails and we retry next pass.
# swebench/sweb.eval.* base images stay as a pull cache while / has more than
# BASE_KEEP_FREE_GB free (default 200): the scorer and the next lane reuse
# them. Below that, and only while a rollout container is up (never under the
# scorer, which runs from the same images), the base image of every instance
# the rolling lane has finished goes too: 300 bases add about 330 GB and
# filled / at instance 239 of a full lane (2026-12-09). Whoever needs one
# again pulls it.
#
# `--stack-mode bind` lanes (docker_rollout.py) build no rollout image at all:
# for them the base-image rule is the only thing this script does. The same
# "used before, not after" clause protects a base another lane just pulled:
# it is deletable only if the lane's log for the instance is newer than the
# image's last pull (LastTagTime).
set -u
RUNS_DIR="${RUNS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/runs}"
INTERVAL="${INTERVAL:-600}"
BASE_KEEP_FREE_GB="${BASE_KEEP_FREE_GB:-200}"
while true; do
  lane=$(ls -t "$RUNS_DIR"/*/predictions.jsonl 2>/dev/null | head -1)
  if [ -n "${lane:-}" ]; then
    n=0; b=0; lane_dir=$(dirname "$lane")
    rolling=$(docker ps -q --filter name=swebench-rollout- 2>/dev/null)
    free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    low=0
    [ -n "$rolling" ] && [ "${free_gb:-9999}" -lt "$BASE_KEEP_FREE_GB" ] && low=1
    while IFS= read -r iid; do
      [ -z "$iid" ] && continue
      log_epoch=$(stat -c %Y "$lane_dir/logs/${iid}.log" 2>/dev/null) || continue
      if created=$(docker image inspect -f '{{.Created}}' "swebench-rollout/${iid}:latest" 2>/dev/null); then
        img_epoch=$(date -d "$created" +%s 2>/dev/null) || continue
        [ "$log_epoch" -gt "$img_epoch" ] || continue   # image is newer than the lane's use of it: someone else's, or in flight
        docker rmi "swebench-rollout/${iid}:latest" >/dev/null 2>&1 || continue
        n=$((n+1))
      fi
      if [ "$low" = 1 ]; then
        base="swebench/sweb.eval.x86_64.${iid//__/_1776_}:latest"
        pulled=$(docker image inspect -f '{{.Metadata.LastTagTime.Unix}}' "$base" 2>/dev/null) || continue
        case "$pulled" in ''|*[!0-9]*) continue ;; esac
        [ "$log_epoch" -gt "$pulled" ] || continue      # pulled after this lane used it: the next lane's
        docker rmi "$base" >/dev/null 2>&1 && b=$((b+1))
      fi
    done < <(grep -o '"instance_id"[[:space:]]*:[[:space:]]*"[^"]*"' "$lane" | sed 's/.*"\([^"]*\)"$/\1/')
    # Per-instance build cache has no cross-instance reuse; idle cache is dead weight.
    # BUT prune only while the driver is in its model-rollout phase (a rollout
    # container is up) and no docker pull/build is in flight: containerd content
    # GC races an in-progress pull's ingest ("commit failed: rename ... no such
    # file", 2 lost instances on 2026-09-01).
    if [ -n "$(docker ps -q --filter name=swebench-rollout- 2>/dev/null)" ] && ! pgrep -f 'docker (pull|build) ' >/dev/null; then
      docker builder prune -af >/dev/null 2>&1
      docker image prune -f >/dev/null 2>&1  # dangling: old layers left by moved tags / refused rmi
    fi
    [ $((n + b)) -gt 0 ] && echo "[janitor $(date '+%F %T')] lane=$(basename "$(dirname "$lane")") removed=${n} images, ${b} base images; / free=$(df --output=avail -h / | tail -1 | tr -d ' ')"
  fi
  sleep "$INTERVAL"
done
