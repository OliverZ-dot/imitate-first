"""Keep the original 30Hz command sequences in the predeclared 500-episode windows."""

from horizon.layout import *
from resolve.long_data import LOCAL, pq, pa


def main():
    d = load(B / "feedback/data.npz")
    meta = pq.read_table(LOCAL / "meta/episodes/chunk-000/file-000.parquet")
    cols = ["episode_index", "observation.state", "action", "observation.velocity", "timestamp"]
    log = pa.concat_tables(
        [
            pq.read_table(p, columns=cols)
            for p in sorted((LOCAL / "data/chunk-000").glob("*.parquet"))
        ]
    )
    starts = d["frame"].flatten() + np.repeat(np.asarray(meta["dataset_from_index"]), 32)
    frames = starts[:, None] + np.arange(0, 61)
    assert (np.asarray(log["episode_index"])[frames] == np.arange(len(frames))[:, None] // 32).all()
    ts = np.asarray(log["timestamp"])[frames]
    assert np.max(abs(np.diff(ts, axis=1) - 1 / 30)) < 1.0e-4
    dense = {}
    for k, name in zip("uxv", cols[2:3] + cols[1:2] + cols[3:4]):
        x = log[name].combine_chunks().values.to_numpy().reshape(-1, 14)
        dense[k] = x[frames]
        assert np.isfinite(dense[k]).all()
        np.testing.assert_array_equal(
            dense[k][:, 5:-1:6] if k == "u" else dense[k][:, ::6], d[k][:, 10:]
        )
    save(C / "servo.npz", **dense)
    print(len(ts), ts.shape, np.unique(d["family"][d["split"][1] == 2]))
    for kk in "uxv":
        x = dense[kk]
        print(kk, np.round(x.std((0, 1)), 3), np.round(np.diff(x, axis=1).std((0, 1)), 4))
    print("u-x", np.round(np.abs(dense["x"] - dense["u"]).mean((0, 1)), 3))


if __name__ == "__main__":
    main()
