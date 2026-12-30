"""Scoring utilities. No simulator labels enter world model training or plan selection."""
import numpy as np


def sq(x):
    return (x*x).sum(axis=-1)


def fit(x, y, alpha=.01):
    x = x.reshape(-1,x.shape[-1]).astype(np.float64)
    y = y.reshape(-1,y.shape[-1]).astype(np.float64)
    mx, my = x.mean(0), y.mean(0)
    xc = x-mx
    w = np.linalg.solve(xc.T@xc + alpha*np.eye(xc.shape[1]),xc.T@(y-my))
    return lambda z: (z-mx)@w + my


def r2(y, pred):
    y = np.asarray(y, dtype=np.float64).reshape(-1,y.shape[-1])
    pred = pred.reshape(y.shape)
    return float(1 - np.mean(sq(y-pred)) / np.mean(sq(y-y.mean(0))))


def pair_errors(truth, pred):
    """Return per-pair, per-horizon quantities. Denominators are pooled before division."""
    truth, pred = np.asarray(truth,dtype=np.float64), np.asarray(pred,dtype=np.float64)
    delta = (truth[:,0]-truth[:,1])/2.
    est = (pred[:,0]-pred[:,1])/2.
    inner = (delta*est).sum(-1)
    return dict(signal=sq(delta), odd=sq(est-delta),
                common=sq((truth-pred).mean(1)), total=sq(truth-pred).mean(1),
                alignment=inner, direction=(inner>0).astype(float)+.5*(inner==0))


def choose(forecast, goal, weight=4.):
    # Last increment approximates velocity in units of displacement per observation.
    return (sq(forecast[..., -1,:] - goal) +
            weight*sq(forecast[..., -1,:] - forecast[..., -2,:])).argmin(-1)


def assess(plans, costs):
    """Plans (pairs, signs); physical costs (pairs, signs, candidates)."""
    realized = np.take_along_axis(costs,plans[...,None],-1)[...,0]
    swapped = np.take_along_axis(costs,plans[:,::-1,None],-1)[...,0]
    return dict(cost=realized.mean(1), swap=swapped.mean(1),
                oracle=costs.min(-1).mean(1), blind=costs.mean(1).min(-1),
                zero=costs[...,0].mean(1), random=costs.mean((1,2)),
                changed=(plans[:,0]!=plans[:,1]).astype(float))


def summarize(a):
    def score(t):
        return float(1 - a["odd"][:, t].sum()/a["signal"][:, t].sum())
    b, o = a["blind"].mean(),a["oracle"].mean()
    if b-o <= 1e-12:
        raise ValueError("No decision benefit is available for this plan bank")
    d = {k:float(a[k].mean()) for k in ["cost","swap","oracle","blind","zero","random",
                                       "changed","distance","speed","natural_mse"]}
    d.update(gain=float((b-d["cost"])/(b-o)), swap_gap=float((d["swap"]-d["cost"])/(b-o)),
             pose_only_gain=float((b-a["pose_only"].mean())/(b-o)),
             s1=score(0),s4=score(3),s8=score(7), direction4=float(a["direction"][:,3].mean()),
             mse4=float(a["total"][:,3].mean()), common4=float(a["common"][:,3].mean()),
             odd4=float(a["odd"][:,3].mean()))
    return d
