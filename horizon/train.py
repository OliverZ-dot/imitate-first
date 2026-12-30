"""Call upstream PFI training with the strictly loaded local architecture and checkpoint."""

from horizon.layout import *
import hdf5plugin
from horizon.engine import model, init
from pfi import finetune as ft, prior


def train(r, kind, slot):
    dev = init(slot)
    base = D / kind / str(r)
    if (base / "DONE").exists():
        return
    if (base / "log.jsonl").exists():
        import time

        (base / "log.jsonl").rename(base / f"partial-{int(time.time())}.jsonl")
    folder = D / "data" / f"{'segments' if kind == 'predictor' else 'trajectories'}{r}"
    args = [
        "--emb",
        O / "emb.npy",
        "--data",
        DATA,
        "--emb2",
        folder / "emb.npy",
        "--data2",
        folder / "meta.h5",
        "--stride2",
        "5",
        "--out",
        base,
        "--device",
        dev,
    ]
    if kind == "predictor":
        args += [
            "--init",
            "quentinll/lewm-pusht",
            "--mix2",
            "0.25",
            "--lr",
            "2e-4",
            "--epochs",
            "2",
            "--emb_half",
            "1",
        ]
        ft.resolve_config = lambda _: json.loads(
            (R.parent / "stable_worldmodel/hf_pusht/config.json").read_text()
        )
        ft.load_model = lambda name, device: model(device, 0)
        module = ft
    else:
        assert kind == "prior" and r >= 4
        args += ["--kmin", "5", "--kmax", "75", "--mix2", "0.5", "--kmax2", "200"]
        module = prior
    sys.argv = [module.__name__] + list(map(str, args))
    print(" ".join(sys.argv), flush=True)
    module.main()


if __name__ == "__main__":
    train(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
