#!/usr/bin/env bash
set -euo pipefail

patch_dir=$(cd -- "$(dirname -- "$0")" && pwd)
source_dir=$(mktemp -d)
trap 'rm -rf -- "$source_dir"' EXIT

checkout() {
  local repo=$1 revision=$2
  git clone --quiet "https://github.com/vladfi1/$repo.git" "$source_dir/$repo"
  git -C "$source_dir/$repo" checkout --quiet --detach "$revision"
  git -C "$source_dir/$repo" apply "$patch_dir/$repo-3.20.patch"
}

checkout peppi f0f868861f22b419350328f93aaf1879de8cd145
checkout peppi-py 44c005eb9dde98a6986484ab82ff7fa0936777d6
RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-nightly} python -m pip install "$source_dir/peppi-py"
