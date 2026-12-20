#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/btp.conf
valid_config='^[a-zA-Z0-9_/-][a-zA-Z0-9_./-]*$'
for value in "$project" "$conda_init" "$conda_env"; do
    [[ $value =~ $valid_config && $value == /* && $value != *..* ]] || exit 2
done
[[ $namespace =~ ^[a-zA-Z0-9_-]+$ && $host =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || exit 2
runs=logs/$namespace
transport='ssh -o BatchMode=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ConnectTimeout=12'
remote() {
    local command
    printf -v command '%q ' bash -c "set -euo pipefail
cd '$project'
[[ \$PWD == \$(pwd -P) ]] || exit 1
source '$conda_init'
conda activate '$conda_env'
namespace='$namespace'
runs='$runs'
conda_init='$conda_init'
conda_env='$conda_env'
export PATH=/usr/lib/wsl/lib:\$PATH PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
umask 077
$(declare -f safe_path)
$1" btp "${@:2}"
    $transport "$host" "$command"
}
safe_path() {
    [[ ! -L $1 && $(realpath -m -- "$1") == "$PWD/$1" ]] || {
        echo "Refusing unsafe path" >&2; exit 1;
    }
}
valid_name() {
    [[ $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || {
        echo "Invalid run name" >&2; exit 2;
    }
}
# Remove terminal controls from untrusted output without masking SSH failures.
display() {
    LC_ALL=C tr -d '\000-\010\013-\037\177'
}
