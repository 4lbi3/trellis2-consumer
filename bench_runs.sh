#!/usr/bin/env bash
# Runs benchmark generations, logging system memory and GPU sensors every 2 s.
# Usage: bench_runs.sh LABEL IMAGE "EXTRA_ARGS" PIPELINE [PIPELINE...]
# Output: outputs/bench_<etichetta>_<pipeline>.{log,json,mem,glb}
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$TRELLIS_ROCM_ROOT"
label=$1 image=$2 extra=$3; shift 3
H=$(ls -d /sys/class/drm/card0/device/hwmon/hwmon* | head -1)
D=/sys/class/drm/card0/device
T0=$(date '+%Y-%m-%d %H:%M:%S')
for p in "$@"; do
  out="outputs/bench_${label}_${p}"
  (
    while true; do
      echo "$(date +%s) $(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print a/1048576, (t-f)/1048576}' /proc/meminfo)" \
           "$(( $(cat $D/mem_info_gtt_used) / 1048576 )) $(( $(cat $H/freq1_input) / 1000000 ))" \
           "$(( $(cat $H/power1_average) / 1000000 )) $(( $(cat $H/temp1_input) / 1000 )) $(cat $D/gpu_busy_percent)"
      sleep 2
    done
  ) > "$out.mem" &
  W=$!
  /usr/bin/time -v python generate.py "$image" "$out.glb" --pipeline "$p" \
      --texture-size 2048 --decimation 500000 --report "$out.json" $extra > "$out.log" 2>&1
  rc=$?
  kill $W
  echo "=== $label $p exit=$rc"
  grep -E '^\[stage\] [a-z_]+:|Traceback|Error:|out of memory|Elapsed \(wall|Maximum resident' "$out.log" \
    | sed "s/'peak_reserved_gib'[^,]*, //; s/, 'ok': True}//" | cut -c1-200
  awk 'NR==1{m=$2;b=$2} $2<m{m=$2} $3>s{s=$3} $4>g{g=$4} $8>50{n++; c+=$5; w+=$6; if($7>t)t=$7}
       END{printf "MemAvailable start %.1f, min %.1f GiB | max swap %.1f GiB | max GTT %d MiB | under load: mean sclk %d MHz, mean power %.1f W, max temp %d C\n", b, m, s, g, (n?c/n:0), (n?w/n:0), t}' "$out.mem"
done
echo "resets: $(journalctl -k --since "$T0" --no-pager | grep -c 'reset begin') | oom: $(journalctl -k --since "$T0" --no-pager | grep -ci 'out of memory: killed')"
