#!/usr/bin/env bash
# Build an unsigned IPA of the iOS app (with the Safari extension inside).
#
#   cd extension && npm ci && npm run build:safari   # the Xcode project embeds dist-safari/
#   safari/build-ipa.sh [output.ipa]                 # default: safari/build/TixExtension-unsigned.ipa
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

rm -rf "$build/TixExtension.xcarchive" "$build/Payload"
mkdir -p "$build"
xcodebuild archive \
  -project "$here/TixExtension/TixExtension.xcodeproj" \
  -scheme "TixExtension (iOS)" \
  -configuration Release \
  -destination "generic/platform=iOS" \
  -archivePath "$build/TixExtension.xcarchive" \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" \
  -quiet

# An IPA is a zip with the .app under Payload/.
mkdir -p "$build/Payload"
cp -R "$build/TixExtension.xcarchive/Products/Applications/TixExtension.app" "$build/Payload/"
rm -f "$out"
(cd "$build" && zip -qry "$out" Payload)
rm -rf "$build/Payload"
echo "$out"
