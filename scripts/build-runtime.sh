#!/usr/bin/env bash
# Builds the vLLM engine runtime into build/runtime from the commit that
# engine.lock pins. The runtime is never committed nor embedded in the library:
# a release attaches it (pinned URL, size and SHA-256), a development node reads
# build/runtime from the mounted source (src/launch.rs, find_runtime).
#
#   scripts/build-runtime.sh [--source <engine checkout>]
#
# Layout the plugin expects (src/launch.rs, is_runtime):
#   build/runtime/bin/server     the engine's OpenAI-compatible server
#   build/runtime/lib/           shared libraries the server needs, if any
#   build/runtime/RUNTIME.json   {"version", "engine_commit", "platform"}
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck disable=SC1091
source "$root/engine.lock"
source_dir="$root/build/runtime-src"
while (($# > 0)); do
  case "$1" in
    --source) source_dir="$(cd "$2" && pwd -P)"; shift 2 ;;
    *) printf 'build-runtime: unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done

if [[ "$source_dir" == "$root/build/runtime-src" ]]; then
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --filter=blob:none "$ENGINE_REPOSITORY" "$source_dir"
  fi
  git -C "$source_dir" fetch --quiet origin "$ENGINE_BRANCH"
  git -C "$source_dir" checkout --quiet --detach "$ENGINE_COMMIT"
fi

out="$root/build/runtime"
staging="$root/build/runtime.new"
rm -rf "$staging"
mkdir -p "$staging/bin" "$staging/lib"

# --- engine-specific: the official vLLM release in a standalone Python -----
# uv installs a relocatable CPython inside the runtime, so the node image
# needs no Python. VLLM_WHEEL_VARIANT picks the wheel index (default the
# PyPI CUDA wheel; ROCm: "rocm" with VLLM_EXTRA_INDEX set to its index).
command -v uv >/dev/null || { printf 'build-runtime: uv is required (https://docs.astral.sh/uv)\n' >&2; exit 3; }
version="${ENGINE_VERSION:?engine.lock must set ENGINE_VERSION}"
UV_PYTHON_INSTALL_DIR="$staging/python" uv python install --quiet "${VLLM_PYTHON:-3.12}"
python_bin="$(UV_PYTHON_INSTALL_DIR="$staging/python" uv python find --python-preference only-managed "${VLLM_PYTHON:-3.12}")"
# No venv: its interpreter link is an absolute path, and the runtime is read
# from another path inside the node's container. The standalone CPython is
# relocatable, so vLLM goes straight into its site-packages.
uv pip install --quiet --python "$python_bin" --break-system-packages \
  ${VLLM_EXTRA_INDEX:+--extra-index-url "$VLLM_EXTRA_INDEX"} "vllm==$version"
# uv's minor-version folder is an absolute symlink; name the real one.
python_bin="$(readlink -f "$python_bin")"
rm -f "$staging"/python/cpython-*-gnu 2>/dev/null || true
python_rel="${python_bin#"$staging"/}"
# The fork's changes over the release: its Python files, laid over the wheel.
site="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
git -C "$source_dir" fetch --quiet origin "refs/tags/$ENGINE_BASE_TAG:refs/tags/$ENGINE_BASE_TAG" 2>/dev/null || true
changed="$(git -C "$source_dir" diff --name-only --diff-filter=AM "$ENGINE_BASE_TAG" "$ENGINE_COMMIT" -- vllm)"
for file in $changed; do
  [[ "$file" == *.py ]] || { printf 'build-runtime: the fork changes %s, which is not Python\n' "$file" >&2; exit 3; }
  install -D -m 0644 <(git -C "$source_dir" show "$ENGINE_COMMIT:$file") "$site/$file"
done
printf 'build-runtime: %s fork file(s) over vllm %s\n' "$(printf '%s\n' $changed | grep -c .)" "$version"
cat > "$staging/bin/stage" <<SH
#!/bin/sh
# An earlier stage of a model split across machines (the fork's stream pipeline).
here="\$(cd "\$(dirname "\$0")/.." && pwd -P)"
exec "\$here/$python_rel" -m vllm.v1.executor.pipeline_stage "\$@"
SH
chmod +x "$staging/bin/stage"
cat > "$staging/bin/server" <<SH
#!/bin/sh
# vLLM's OpenAI-compatible server from this runtime.
here="\$(cd "\$(dirname "\$0")/.." && pwd -P)"
exec "\$here/$python_rel" -m vllm.entrypoints.openai.api_server "\$@"
SH
chmod +x "$staging/bin/server"
commit="$ENGINE_COMMIT"
# ---------------------------------------------------------------------------

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) platform=linux-x86_64 ;;
  Linux-aarch64) platform=linux-aarch64 ;;
  Darwin-arm64) platform=macos-aarch64 ;;
  *) platform="$(uname -s)-$(uname -m)" ;;
esac
printf '{"version": "%s", "engine_commit": "%s", "platform": "%s"}\n' \
  "${ENGINE_VERSION}" "$commit" "$platform" > "$staging/RUNTIME.json"
rm -rf "$out"
mv "$staging" "$out"
printf 'build-runtime: %s at %s\n' "$out" "${commit:0:12}"
