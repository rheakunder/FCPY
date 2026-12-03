#!/usr/bin/env bash

PACKAGE_ROOT=$(realpath $(dirname $0)/../)
MAKEFILE=$PACKAGE_ROOT/Makefile

awk 'BEGIN {FS = ":.*##"; printf "Usage: make \033[36m<target>\033[0m\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-10s\033[0m %s\n", $1, $2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($0, 5) } ' "$MAKEFILE"
