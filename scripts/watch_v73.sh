#!/usr/bin/env bash
# Preserve the four-bot command in the existing README.
exec bash "$(dirname "$0")/play_doubles.sh" "${@:1:3}" --p1.type=ai "${@:4}"
