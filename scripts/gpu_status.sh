#!/usr/bin/env bash
source "$(dirname "$0")/btp_common.sh"
remote 'timeout -k 3 15 nvidia-smi'
