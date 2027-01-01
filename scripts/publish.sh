#!/usr/bin/env bash
# Build the chorus-tts image and push it to a container registry.
#
#   scripts/publish.sh                      # lean image: :<git-sha> and :latest
#   VERSION=1.0.0 scripts/publish.sh        # also tags :1.0.0
#   NO_PUSH=1 scripts/publish.sh            # build and tag only
#   IMAGE=docker.io/<user>/chorus-tts scripts/publish.sh
#   FULL=1 scripts/publish.sh               # bake every add-on in; tags :full, :<ver>-full, :<sha>-full
#
# Log in first (GHCR):
#   gh auth refresh -h github.com -s write:packages
#   gh auth token | docker login ghcr.io -u <github-login> --password-stdin
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-ghcr.io/mynewwish/chorus-tts}"
EXTRA_ENGINES="${EXTRA_ENGINES:-}"   # empty = lean image; add-ons install from /ui
SHA="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  SHA="${SHA}-dirty"; echo "warning: working tree has uncommitted changes" >&2
fi
SUFFIX=""; ALIAS="latest"
if [ -n "${FULL:-}" ]; then
  SUFFIX="-full"; ALIAS="full"; EXTRA_ENGINES="${EXTRA_ENGINES:-core chatterbox indextts cosyvoice f5 piper breezyvoice stableaudio qwen3asr whisper onnxasr}"
fi
TAGS=("$SHA$SUFFIX")
[ -n "${VERSION:-}" ] && TAGS+=("$VERSION$SUFFIX")
[ -z "${NO_LATEST:-}" ] && TAGS+=("$ALIAS")

TAG_ARGS=()
for t in "${TAGS[@]}"; do TAG_ARGS+=(-t "$IMAGE:$t"); done

echo "Building $IMAGE with tags: ${TAGS[*]}"
docker build . "${TAG_ARGS[@]}" \
  --build-arg "EXTRA_ENGINES=$EXTRA_ENGINES" \
  --build-arg "VERSION=${VERSION:-$SHA}" \
  --build-arg "REVISION=$(git rev-parse HEAD)"

[ -n "${NO_PUSH:-}" ] && { echo "Built (not pushed)."; exit 0; }
for t in "${TAGS[@]}"; do
  echo "Pushing $IMAGE:$t"
  docker push "$IMAGE:$t"
done
echo "Published: ${TAGS[*]/#/$IMAGE:}"
