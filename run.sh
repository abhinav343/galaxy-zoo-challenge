#!/usr/bin/env bash
# run.sh <run>: push a run built by build.py (waiting for a free GPU slot), wait for it to end, print its log
r=$1; k=$KAGGLE_USERNAME/galaxy-zoo-$r
while :; do
  o=$(kaggle -W kernels push -p "k_$r" -t 17000 2>&1)
  case "$o" in
    *"successfully pushed"*) echo "$(date +%H:%M) pushed"; break;;
    *"session count"*) sleep 60;;
    *) echo "$o"; exit 1;;
  esac
done
sleep 30
while :; do
  s=$(kaggle -W kernels status "$k" 2>&1 | grep status)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 45
done
echo "$(date +%H:%M) $s"
kaggle -W kernels logs "$k" 2>&1 | grep -o '"data":".*' | cut -c9-330 | tail -60
