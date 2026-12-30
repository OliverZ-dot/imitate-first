"""Sharded execution of the public pi_0 embedding and SFA code on the full PushT corpus."""

from benchmark.run import R, torch, np, make, JEPA
from benchmark.world import source
import h5py, hdf5plugin, sys, os, fcntl, time

sys.path.insert(0, str(R / "vendor"))
from pfi.embed import encode_block
from pfi.sfa import SlowBasis, load_frames

D = R / "cache/full"
D.mkdir(parents=True, exist_ok=True)
path = D / "emb.npy"


@torch.no_grad()
def work(slot):
    e = "pusht"
    file = source(e)
    dev = f"cuda:{slot}"
    torch.cuda.set_device(dev)
    net = make(e, dev)
    model = JEPA(net.encoder, net.predictor, net.action_encoder, net.projector, net.pred_proj).eval()
    with h5py.File(file, "r", rdcc_nbytes=128 * 2**20) as f:
        pix = f["pixels"]
        n = len(pix)
        with (D / "open.lock").open("a") as fp:
            fcntl.flock(fp, fcntl.LOCK_EX)
            if not path.exists():
                np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=(n, 192))
        buf = np.load(path, mmap_mode="r+")
        assert buf.shape == (n, 192)
        tic = time.monotonic()
        for k in range(0, n, 12800):
            end = min(k + 12800, n)
            flag = D / f"{k}.done"
            if flag.exists():
                continue
            with flag.with_suffix(".lock").open("a") as fp:
                try:
                    fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if flag.exists():
                    continue
                for i in range(k, end, 2048):
                    b = min(i + 2048, end)
                    x = torch.from_numpy(pix[i:b])
                    y = encode_block(model, x, 224, 512, dev, True).numpy()
                    if not np.isfinite(y).all():
                        raise ValueError((i, b))
                    buf[i:b] = y
                buf.flush()
                flag.write_text(str(end))
                print(k, end, round(time.monotonic() - tic, 1), flush=True)
    if slot == "0":
        z, ep, t = load_frames(model, str(file), device=dev, cache=str(D / "sfa.npz"))
        p = SlowBasis(z, ep, t, 5).projector()
        torch.save(p, D / "p.pt")
        print("SFA", len(ep), p.shape, flush=True)


def check():
    buf = np.load(path, mmap_mode="r")
    assert all(
        (D / f"{k}.done").read_text() == str(min(k + 12800, len(buf)))
        for k in range(0, len(buf), 12800)
    )
    for z in np.array_split(buf, 100):
        assert np.all(np.isfinite(z)) and np.all(z.std(1) > 0)
    print(len(buf), "all encoded")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        work(sys.argv[1])
