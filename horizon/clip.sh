set -e
source horizon/env.sh
pids=()
for i in 0 1 2 3;do
    python -um horizon.clipped "$i" >>horizon/logs/clip$i.log 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
