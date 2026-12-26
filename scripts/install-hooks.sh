#!/bin/sh
set -eu
if git config --get core.hooksPath >/dev/null; then
  echo "Custom core.hooksPath detected. Integrate scripts/commit-msg manually." >&2
  exit 1
fi
hook=$(git rev-parse --git-path hooks/commit-msg)
if [ -e "$hook" ] || [ -L "$hook" ]; then
  if cmp -s scripts/commit-msg "$hook" && [ -x "$hook" ]; then exit 0; fi
  echo "Existing $hook left unchanged." >&2
  exit 1
fi
mkdir -p "$(dirname "$hook")"
install -m 755 scripts/commit-msg "$hook"
