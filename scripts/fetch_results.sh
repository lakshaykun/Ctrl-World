#!/usr/bin/env bash
source "$(dirname "$0")/btp_common.sh"
case ${1:-} in
    --run) [[ $# == 2 ]] || exit 2; valid_name "$2"; path=$runs/$2/artifacts ;;
    --logs) [[ $# == 2 ]] || exit 2; valid_name "$2"; path=$runs/$2 ;;
    *) [[ $# == 1 ]] || exit 2; path=$1 ;;
esac
# Restrict to a named non-hidden file or subtree inside the project.
[[ $path =~ ^[a-zA-Z0-9_][a-zA-Z0-9._+-]*(/[a-zA-Z0-9_][a-zA-Z0-9._+-]*)*$ ]] || exit 2
case /${path,,}/ in
    *secret*|*credential*|*creds*|*password*|*/auth.json/*|*.pem/*|*.key/*|*/id_*/*|*/venv/*|*/env/*) exit 2 ;;
esac
safe_path remote-results
mkdir -p remote-results
kind=$(remote 'safe_path "$1"; if [[ -d $1 ]]; then echo dir; elif [[ -f $1 ]]; then echo file; else exit 1; fi' "$path")
case $kind in dir) path+=/ ;; file) ;; *) exit 1 ;; esac
dest=$(mktemp -d remote-results/fetch-XXXXXXXX)
echo "Download directory: $dest (incomplete until rsync succeeds)"
filters=()
if [[ $1 == --logs ]]; then
    filters=(--include=output.log --include=exit-code --include=run.json --include=effective.json --include=inputs.json --include=execution.json --include=artifacts.json --include=finished-utc --exclude='*')
fi
rsync -e "$transport" -rt --no-links --exclude='.*' --exclude='*.pem' --exclude='*.key' \
    --exclude='*secret*' --exclude='*credential*' --exclude='auth.json' --exclude='*.creds' \
    "${filters[@]}" "$host:$project/$path" "$dest/"
