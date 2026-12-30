#!/usr/bin/env bash
# Shared logic for the clean versioning scheme (see VERSIONS.md at the repo root).
# Sourced by both .github/workflows/validate-version.yml (on pull_request, fast feedback,
# no side effects) and .github/workflows/release-version.yml (on push to main or
# feature/clean-versioning, actually tags + releases). Kept in one file so the two
# workflows can never drift apart on what counts as a valid version bump -- that drift
# is exactly the kind of "conflicting layers" bug this scheme exists to avoid.
set -euo pipefail

TAG_PREFIX="app-v"

# Reads VERSION, validates it is a plain semver string. Echoes it on success.
read_version() {
  local version
  version="$(tr -d '[:space:]' < VERSION)"
  if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "VERSION file ('$version') is not a plain MAJOR.MINOR.PATCH semver string." >&2
    return 1
  fi
  echo "$version"
}

# Extracts the "### <version> ..." section from VERSIONS.md (up to the next "### "
# heading or EOF). Echoes it on success; fails if no matching section exists.
#
# Uses plain string prefix matching (index()), not a regex, so that the dots in a
# version number like "1.0.0" are never interpreted as regex wildcards.
extract_versions_md_section() {
  local version="$1"
  local header="### $version"
  local section
  section="$(awk -v hdr="$header" '
    index($0, hdr) == 1 && (length($0) == length(hdr) || substr($0, length(hdr)+1, 1) == " ") {
      found=1; print; next
    }
    found && /^### / { exit }
    found { print }
  ' VERSIONS.md)"
  if [ -z "$section" ]; then
    echo "No '$header' section found in VERSIONS.md. Add one before bumping VERSION -- every release must be documented there." >&2
    return 1
  fi
  echo "$section"
}

# Echoes the highest already-tagged version (without the prefix) that is reachable from
# $1 (a ref, e.g. "origin/main"), or nothing if none exist yet. If $1 is omitted, falls
# back to every tag in the repo regardless of branch (old, unscoped behavior).
#
# Why scope by ref at all: a long-lived branch that cuts its own releases (e.g. the
# v3.2->v3.6-rca backfill chain on feature/clean-versioning) legitimately tags versions
# before those commits ever reach main. A later PR whose *head* is that same branch and
# whose *base* is main must not be compared against tags the base branch has never seen
# -- that tag was never "the latest release" from the base's point of view, so it's not
# a backward/duplicate bump for this PR to be flagged against. Comparing only against
# tags reachable from the PR's own base ref (not the single global maximum) fixes that
# false collision without weakening the check for the common case (a PR targeting the
# branch that already carries every prior release, where "reachable from base" and
# "every tag" are the same set).
#
# Requires tags and the base ref's history to be fetched (actions/checkout with
# fetch-depth: 0, plus the base ref itself available locally, e.g. via `git fetch origin
# <base>`).
latest_tagged_version() {
  local base_ref="${1:-}"
  local merged_flag=()
  if [ -n "$base_ref" ]; then
    merged_flag=(--merged "$base_ref")
  fi
  git tag --list "${TAG_PREFIX}*" "${merged_flag[@]}" \
    | sed "s/^${TAG_PREFIX}//" \
    | sort -t. -k1,1n -k2,2n -k3,3n \
    | tail -n1
}

# Exits 0 if $1 > $2 as semver, 1 otherwise. Empty $2 means "no prior release" (always true).
version_is_greater() {
  local new="$1" old="$2"
  if [ -z "$old" ]; then
    return 0
  fi
  local highest
  highest="$(printf '%s\n%s\n' "$new" "$old" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n1)"
  [ "$highest" = "$new" ] && [ "$new" != "$old" ]
}

tag_for() {
  echo "${TAG_PREFIX}$1"
}
