#!/usr/bin/env bash
for f in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us /sys/fs/cgroup/cpu.stat; do
  echo "$f:"; cat "$f" 2>/dev/null | head -5
done
echo "nproc: $(nproc)"
echo "loadavg: $(cat /proc/loadavg)"
echo "parts: $(ls /root/autodl-tmp/zh-common-sense-corpus/data/processed/full | wc -l)"
