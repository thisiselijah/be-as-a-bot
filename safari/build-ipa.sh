#!/usr/bin/env bash
# Build an unsigned IPA of the iOS app (with the Safari extension inside).
#
#   cd extension && npm ci && npm run build:safari   # the Xcode project embeds dist-safari/
#   safari/build-ipa.sh [output.ipa]                 # default: safari/build/TixExtension-unsigned.ipa
#   VERSION=0.1.2 BUILD_NUMBER=42 safari/build-ipa.sh   # override the project's version / build number
#
# Unsigned: iOS won't install it as is. Sideloading tools (AltStore, Sideloadly)
# re-sign it with your Apple ID when installing.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
build="$here/build"
out="${1:-$build/TixExtension-unsigned.ipa}"
mkdir -p "$(dirname "$out")"
out="$(cd "$(dirname "$out")" && pwd)/$(basename "$out")"  # absolute: zip runs in $build

if [ ! -f "$here/../extension/dist-safari/manifest.json" ]; then
  echo "extension/dist-safari is missing: run 'npm run build:safari' in extension/ first" >&2
  exit 1
fi

# App and extension must share the version (App Store / install checks): the command-line
# settings apply to every target.
version_args=()
[ -n "${VERSION:-}" ] && version_args+=("MARKETING_VERSION=${VERSION#v}")  # v0.1.2 -> 0.1.2
[ -n "${BUILD_NUMBER:-}" ] && version_args+=("CURRENT_PROJECT_VERSION=$BUILD_NUMBER")

rm -rf "$build/TixExtension.xcarchive" "$build/Payload"
mkdir -p "$build"
xcodebuild archive \
  -project "$here/TixExtension/TixExtension.xcodeproj" \
  -scheme "TixExtension (iOS)" \
  -configuration Release \
  -destination "generic/platform=iOS" \
  -archivePath "$build/TixExtension.xcarchive" \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" \
  ${version_args[@]+"${version_args[@]}"} \
  -quiet

# An IPA is a zip with the .app under Payload/.
mkdir -p "$build/Payload"
cp -R "$build/TixExtension.xcarchive/Products/Applications/TixExtension.app" "$build/Payload/"
rm -f "$out"
(cd "$build" && zip -qry "$out" Payload)
rm -rf "$build/Payload"
echo "$out"
