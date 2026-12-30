#!/usr/bin/env bash
# Shared logic for the clean versioning scheme (see VERSIONS.md at the repo root).
# Sourced by both .github/workflows/validate-version.yml (on pull_request targeting
# feature/clean-versioning, fast feedback, no side effects) and
# .github/workflows/release-version.yml (on push to feature/clean-versioning, actually
# tags + releases). Kept in one file so the two workflows can never drift apart on what
# counts as a valid version bump -- that drift is exactly the kind of "conflicting layers"
# bug this scheme exists to avoid.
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

# Echoes the highest already-tagged version (without the prefix), or nothing if none
# exist yet. Requires tags to be fetched (actions/checkout with fetch-depth: 0).
latest_tagged_version() {
  git tag --list "${TAG_PREFIX}*" \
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
