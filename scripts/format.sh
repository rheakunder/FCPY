#!/usr/bin/env bash

PACKAGE_ROOT=$(realpath $(dirname $0)/../)
SRC_FOLDER=$PACKAGE_ROOT/src
TESTS_FOLDER=$PACKAGE_ROOT/tests

ARGS=("$@")

if [ ${#ARGS[@]} -eq 0 ]; then
	poetry run ruff format "$SRC_FOLDER" "$TESTS_FOLDER"
else
	poetry run ruff format "${ARGS[@]}"
fi
