source horizon/env.sh
r=$1
pids=()
for i in 0 1 2 3; do
 python -um horizon.engine "$i" "$r" >>horizon/logs/c$r.$i.log 2>&1 &
 pids+=($!)
done
code=0
for p in "${pids[@]}"; do wait "$p" || code=1;done
exit "$code"
