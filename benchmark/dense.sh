source benchmark/env.sh
export PYTHONPATH="$PWD/benchmark/vendor:$PYTHONPATH"
pids=()
for i in 0 1 2 3;do
 python -um benchmark.dense "$i" >benchmark/logs/dense$i.log 2>&1 &
 pids+=($!)
done
r=0
for i in "${pids[@]}";do wait $i || r=1;done
if ((r));then exit 1;fi
python -m benchmark.dense check
dst=benchmark/cache/full
if test ! -e "$dst/prior/DONE";then
  python -uc 'import hdf5plugin; from pfi.prior import main; main()' --emb "$dst/emb.npy" --data confirm/cache/pusht/official.h5 --kmax 75 --out "$dst/prior" --device cuda:0 >benchmark/logs/full_prior.log 2>&1
fi
