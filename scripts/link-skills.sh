#!/usr/bin/env bash
set -euo pipefail

# Symlink every skill under skills/<name> into local agent skill directories:
#   - ~/.agents/skills (Antigravity, Codex, and Agent Skills-compatible clients)
#   - ~/.claude/skills (Claude Code)
#
# Usage:
#   ./scripts/link-skills.sh [--dry-run] [--force]

DRY_RUN=0
FORCE=0

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [--force]"
      echo "Symlinks skills/* into ~/.agents/skills and ~/.claude/skills."
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$arg'. Use --help for usage." >&2
      exit 2
      ;;
  esac
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DESTS=("$HOME/.agents/skills" "$HOME/.claude/skills")

mapfile -t SKILL_MDS < <(find "$REPO/skills" -mindepth 2 -maxdepth 2 -name SKILL.md | sort)
if [ "${#SKILL_MDS[@]}" -eq 0 ]; then
  echo "Error: no skills found under $REPO/skills/*/SKILL.md" >&2
  exit 1
fi

for DEST in "${DESTS[@]}"; do
  if [ -L "$DEST" ]; then
    resolved="$(readlink -f "$DEST")"
    case "$resolved" in
      "$REPO"|"$REPO"/*)
        echo "Error: $DEST is a symlink pointing inside this repo ($resolved)." >&2
        exit 1
        ;;
    esac
  fi

  if [ "$DRY_RUN" -eq 0 ]; then
    mkdir -p "$DEST"
  fi

  for skill_md in "${SKILL_MDS[@]}"; do
    src="$(dirname "$skill_md")"
    name="$(basename "$src")"
    target="$DEST/$name"

    if [ -e "$target" ] && [ ! -L "$target" ]; then
      if [ "$FORCE" -eq 1 ]; then
        if [ "$DRY_RUN" -eq 1 ]; then
          echo "[dry-run] would remove existing non-symlink $target"
        else
          rm -rf "$target"
        fi
      else
        echo "Skipping $target (exists and is not a symlink; pass --force to replace)." >&2
        continue
      fi
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
      echo "[dry-run] ln -sfn $src $target"
    else
      ln -sfn "$src" "$target"
      echo "Linked $name -> $src ($DEST)"
    fi
  done
done
