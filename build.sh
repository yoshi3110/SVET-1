#!/bin/sh
# Builds portable release folders and zip files into dist/.
set -e
cd "$(dirname "$0")"
VERSION=$(grep 'const appVersion' main.go | sed 's/.*"\(.*\)".*/\1/')
rm -rf dist && mkdir -p dist
for target in windows/amd64 linux/amd64 linux/arm64 darwin/amd64 darwin/arm64; do
  os=${target%/*}; arch=${target#*/}
  name="SVET-1-$VERSION-$os-$arch"
  out="dist/$name/SVET-1"
  mkdir -p "$out/model"
  exe=SVET-1; [ "$os" = windows ] && exe=SVET-1.exe
  echo "building $name"
  CGO_ENABLED=0 GOOS=$os GOARCH=$arch go build -trimpath -ldflags "-s -w" -o "$out/$exe" .
  cp -r web licenses LICENSE THIRD_PARTY_NOTICES.md README.md README.ja.md "$out/"
  cp model/README.md "$out/model/"
  (cd "dist/$name" && zip -qr "../$name.zip" SVET-1)
done
ls -la dist/*.zip
