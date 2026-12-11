#!/usr/bin/env bash
# Produce evals/swebench/docker/rg-<ver>-linux-x64, the ripgrep binary the
# bind stack mounts at /usr/bin/rg (docker_rollout.py --stack-mode bind).
#
#   vendor_rg.sh            fetch the Ubuntu archive .deb and extract usr/bin/rg
#
# Why this exact build: Dockerfile.rollout's `apt-get install ripgrep` put
# jammy's ripgrep 13.0.0-2ubuntu0.1 on every per-instance rollout image (it is
# the ONE package that step adds; curl / xz-utils / ca-certificates are
# already in the official eval image and were only upgraded). The bind stack
# keeps the same binary so the two stack modes differ in nothing the default
# lane's agent can run. It links libc / libm / libgcc_s only, which every
# eval image (ubuntu:22.04) carries. Both the .deb and the extracted binary
# are sha256-pinned; the binary is gitignored like the other vendored tools.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VER="${RG_VERSION:-13.0.0-2ubuntu0.1}"
OUT="$HERE/docker/rg-${VER}-linux-x64"
DEB_URL="http://archive.ubuntu.com/ubuntu/pool/universe/r/rust-ripgrep/ripgrep_${VER}_amd64.deb"
declare -A DEB_SHA=(
  [13.0.0-2ubuntu0.1]=cd857d6b567e53cd929d2cab8fc99239e5807d37672ddc86e9a30a81d47ec1f3
)
declare -A SHA=(
  [13.0.0-2ubuntu0.1]=c7b19d09729dca815896b47ccf3f7beca13af202fcb20801034f197a2474ace2
)

if [[ -z "${SHA[$VER]:-}" || -z "${DEB_SHA[$VER]:-}" ]]; then
  echo "no pinned sha256 for ripgrep $VER — add the .deb and binary hashes first" >&2; exit 1
fi
if [[ -f "$OUT" && "$(sha256sum "$OUT" | cut -d' ' -f1)" == "${SHA[$VER]}" ]]; then
  echo "$OUT  sha256=${SHA[$VER]} (already present)"; exit 0
fi
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
curl -fL --retry 3 -o "$work/ripgrep.deb" "$DEB_URL"
got="$(sha256sum "$work/ripgrep.deb" | cut -d' ' -f1)"
if [[ "$got" != "${DEB_SHA[$VER]}" ]]; then
  echo "sha256 mismatch for the ripgrep $VER .deb: got $got want ${DEB_SHA[$VER]}" >&2; exit 1
fi
( cd "$work" && ar x ripgrep.deb && tar -xf data.tar.* ./usr/bin/rg )
got="$(sha256sum "$work/usr/bin/rg" | cut -d' ' -f1)"
if [[ "$got" != "${SHA[$VER]}" ]]; then
  echo "sha256 mismatch for the extracted rg $VER: got $got want ${SHA[$VER]}" >&2; exit 1
fi
install -m 0755 "$work/usr/bin/rg" "$OUT.partial" && mv "$OUT.partial" "$OUT"
echo "$OUT  sha256=$got"
