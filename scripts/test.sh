#!/usr/bin/env bash

PACKAGE_ROOT=$(realpath $(dirname $0)/../)
TESTS_FOLDER=$PACKAGE_ROOT/tests

ARGS=("$@")

if [ ${#ARGS[@]} -eq 0 ]; then
	poetry run pytest -rav "$TESTS_FOLDER"
else
	poetry run pytest -rav "${ARGS[@]}"
fi
