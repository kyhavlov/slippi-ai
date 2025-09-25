#!/bin/bash

rsync -zarv "${1:-training-host}:~/git/slippi-ai/dashboard/melee_data/" match_data
