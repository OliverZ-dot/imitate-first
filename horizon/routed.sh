source horizon/env.sh
python -um horizon.routing fit
pids=()
for i in 0 1 2 3;do
 python -um horizon.routing "$i" >>horizon/logs/router$i.log 2>&1 &
 pids+=($!)
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
