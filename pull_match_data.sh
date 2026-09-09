#!/bin/bash

rsync -zarv "${1:-training-host}:/mnt/nvme-data/slippi-ai/dashboard/melee_data/" match_data
