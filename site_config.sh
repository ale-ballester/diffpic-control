#!/bin/bash
# Site settings for the job scripts. Sourced, not run.
#
# Loads KEY=VALUE lines from site.env at the repository root (untracked; template:
# site.env.example). A variable already set in the environment wins over the file.
#
# Every job script starts with
#   if [ -z "${SLURM_JOB_ID:-}" ]; then
#       source "$(dirname "$0")/../site_config.sh"; submit_self "$0" "$@"
#   fi
# (job scripts live in src/), so `bash src/job_x.sh [flags]` submits itself with the
# account (and mail address) from site.env, and inside the job (or inside an salloc
# allocation) the body runs directly.
# #SBATCH lines cannot read variables, which is why the account is passed this way.

SITE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "$SITE_ROOT/site.env" ]; then
    while IFS='=' read -r key value || [ -n "$key" ]; do
        key="${key//[[:space:]]/}"
        [[ -z "$key" || "$key" == \#* ]] && continue
        value="${value%%#*}"                                   # trailing comment
        value="$(printf '%s' "$value" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        value="${value#[\"\']}"; value="${value%[\"\']}"       # surrounding quotes
        [ -z "${!key+x}" ] && export "$key=$value"
    done < "$SITE_ROOT/site.env"
fi

# submit_self SCRIPT [ARGS...]: submit SCRIPT with the site account; never returns.
submit_self() {
    local script
    script="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
    shift
    if [ -z "${SLURM_ACCOUNT:-}" ]; then
        echo "error: SLURM_ACCOUNT is not set. Copy site.env.example to site.env at the" \
             "repository root ($SITE_ROOT) and fill it in." >&2
        exit 1
    fi
    local opts=(--account="$SLURM_ACCOUNT")
    [ -n "${SLURM_MAIL_USER:-}" ] && opts+=(--mail-user="$SLURM_MAIL_USER")
    # results/ (runs and logs) is relative to the submit directory: always the repository root.
    cd "$SITE_ROOT" || exit 1
    mkdir -p results/logs
    exec sbatch "${opts[@]}" "$script" "$@"
}
